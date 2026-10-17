"""
Curvature-aware k-MST clustering for nonlinear data

K-sensitivity analysis over the complete first experimental battery (35 datasets).

This script preserves the clustering pipeline of the first experiment and varies only k.
It generates:
  1) a TXT execution log;
  2) one CSV containing all per-dataset/per-k results;
  3) three diagnostic figures per dataset (Euclidean MST, k-MST, and comparison).

Output folders are created relative to this script:
  img/<script_name_without_py>/
  files/<script_name_without_py>/

Authors of experiment:
    Rodrigo P. Mendes
    Gustavo H. Chavari
    Alexandre L. M. Levada
"""

import csv
import re
import sys
import time
import traceback
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy
import scipy.sparse
import sklearn.datasets as skdata
import sklearn.neighbors as sknn
from sklearn import preprocessing
from sklearn.decomposition import PCA
from sklearn.metrics.cluster import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    fowlkes_mallows_score,
    v_measure_score,
)
from sklearn.metrics.cluster import calinski_harabasz_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
warnings.simplefilter(action="ignore")

# Same broad k interval already used in the exploratory version of this script.
K_MIN = 2
K_MAX = 99

# Fixed seed used by the original subsampling protocol.
SAMPLING_RANDOM_STATE = 42

# The internal PCA is computed once per dataset and reused for every k so that
# the k-sensitivity analysis changes only k rather than repeatedly changing a
# potentially randomized PCA realization.
PCA_RANDOM_STATE = 42

SAVE_DPI = 300

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_STEM = SCRIPT_PATH.stem
BASE_DIR = SCRIPT_PATH.parent
IMG_DIR = BASE_DIR / "img" / SCRIPT_STEM
FILES_DIR = BASE_DIR / "files" / SCRIPT_STEM
IMG_DIR.mkdir(parents=True, exist_ok=True)
FILES_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = FILES_DIR / f"{SCRIPT_STEM}_execution_log.txt"
CSV_PATH = FILES_DIR / f"{SCRIPT_STEM}_results.csv"


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
class Tee:
    """Write the same stream to the terminal and to the execution log."""

    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


# -----------------------------------------------------------------------------
# Core k-MST functions (kept consistent with the first experimental code)
# -----------------------------------------------------------------------------
def compute_global_euclidean_mst_backbone(dados):
    """Compute once the global Euclidean MST used to guarantee connectivity."""
    n = dados.shape[0]

    complete_graph = sknn.kneighbors_graph(
        dados, n_neighbors=n - 1, mode="distance"
    )
    W_K = complete_graph.toarray()
    K_n = nx.from_numpy_array(W_K)
    W_mst = nx.minimum_spanning_tree(K_n)

    mst_edges = [
        (u, v, d["weight"])
        for (u, v, d) in W_mst.edges(data=True)
    ]
    return W_mst, mst_edges


def build_KNN_Graph(dados, k, mst_edges):
    """Build the k-NN graph and add the precomputed Euclidean MST backbone."""
    knn_graph = sknn.kneighbors_graph(dados, n_neighbors=k, mode="distance")
    W = knn_graph.toarray()
    G = nx.from_numpy_array(W)

    # Same connectivity strategy used by the first experimental battery.
    G.add_weighted_edges_from(mst_edges)

    if not nx.is_connected(G):
        raise RuntimeError("The MST-augmented kNN graph must be connected.")

    return G


def prepare_curvature_representation(dados):
    """
    Prepare the representation used only for curvature estimation.

    In the original code, PCA to 25 components is applied inside every call to
    Curvature_Estimation when m > 50. Here it is computed once per dataset and
    reused for all k values so that only k varies in the sensitivity analysis.
    """
    m = dados.shape[1]
    if m > 50:
        return PCA(
            n_components=25,
            random_state=PCA_RANDOM_STATE,
        ).fit_transform(dados)
    return dados


def Curvature_Estimation(dados, k):
    """Compute the determinant-based local score for all samples."""
    n = dados.shape[0]
    m = dados.shape[1]

    I = np.zeros((m, m))
    Squared = np.zeros((m, m))
    ncol = (m * (m - 1)) // 2
    Cross = np.zeros((m, ncol))
    II = np.zeros((m, m))
    S = np.zeros((m, m))
    curvatures = np.zeros(n)

    nbrs = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean",
        algorithm="auto",
    ).fit(dados)
    _, indices = nbrs.kneighbors(dados)
    indices = indices[:, 1:]

    for i in range(n):
        amostras = dados[indices[i]]
        ni = len(indices)  # preserved from the original implementation

        if ni > 1:
            I = np.cov(amostras.T)
            I = I + 0.0001 * np.eye(I.shape[0])
        else:
            I = np.eye(m)

        v, w = np.linalg.eig(I)
        ordem = v.argsort()
        Wpca = w[:, ordem[::-1]]

        for j in range(0, m):
            Squared[:, j] = Wpca[:, j] ** 2

        col = 0
        for j in range(0, m):
            for l in range(j, m):
                if j != l:
                    Cross[:, col] = Wpca[:, j] * Wpca[:, l]
                    col += 1

        Wpca = np.column_stack((np.ones(m), Wpca))
        Wpca = np.hstack((Wpca, Squared))
        Wpca = np.hstack((Wpca, Cross))

        H = Wpca[:, (m + 1):]
        II = np.dot(H, H.T)
        S = -np.dot(II, I)
        curvatures[i] = np.linalg.det(S)

    return curvatures


def normalize(arr):
    """Normalize array to [0, 1], preserving the original min-max rule."""
    return (arr - np.min(arr)) / (np.max(arr) - np.min(arr))


def mst_clustering_divisive_WCSS_via_CH(T, dados, rotulos):
    """Greedy tree cutting by CH maximization (equivalent WCSS minimization)."""
    n = len(rotulos)
    c = len(np.unique(rotulos))
    K = c - 1
    T_ = T.copy()

    for _ in range(K):
        arestas = []
        medidas = []

        for (u, v) in list(T_.edges()):
            arestas.append((u, v))
            labels = np.zeros(n)

            T_.remove_edge(u, v)
            clusters = nx.connected_components(T_)

            code = 0
            for component in clusters:
                indices = np.array(list(component))
                labels[indices] = code
                code += 1

            ch = calinski_harabasz_score(dados, labels)
            medidas.append(ch)
            T_.add_edge(u, v)

        best = np.array(medidas).argmax()
        edge_star = arestas[best]
        T_.remove_edge(*edge_star)

    return T_


def label_samples(T, rotulos):
    """Assign one cluster label to each connected component of the forest."""
    n = len(rotulos)
    labels = np.zeros(n)

    for code, component in enumerate(nx.connected_components(T)):
        indices = np.array(list(component))
        labels[indices] = code

    return labels


def compute_external_metrics(target, labels):
    return {
        "ARI": adjusted_rand_score(target, labels),
        "AMI": adjusted_mutual_info_score(target, labels),
        "FM": fowlkes_mallows_score(target, labels),
        "VM": v_measure_score(target, labels),
    }


# -----------------------------------------------------------------------------
# Datasets: exact first experimental battery (35 datasets)
# -----------------------------------------------------------------------------
DATASETS = [
    # {"name": "iris", "source": "builtin"},
    {"name": "wine", "source": "builtin"},
    {"name": "digits", "source": "builtin"},
    {"name": "mfeat-karhunen", "source": "openml", "version": 1},
    {"name": "energy-efficiency", "source": "openml", "version": 1},
    {"name": "spectrometer", "source": "openml", "version": 1},
    {"name": "car-evaluation", "source": "openml", "version": 1},
    {"name": "thyroid-new", "source": "openml", "version": 1},
    {"name": "arrhythmia", "source": "openml", "version": 1},
    {"name": "Touch2", "source": "openml", "version": 1},
    {"name": "seeds", "source": "openml", "version": 1},
    {"name": "Satellite", "source": "openml", "version": 1},
    {"name": "Lung", "source": "openml", "version": 1},
    {"name": "led24", "source": "openml", "version": 1},
    {"name": "led7", "source": "openml", "version": 1},
    {"name": "vowel", "source": "openml", "version": 1},
    {"name": "soybean", "source": "openml", "version": 1},
    {"name": "user-knowledge", "source": "openml", "version": 1},
    {"name": "hayes-roth", "source": "openml", "version": 1},
    {"name": "steel-plates-fault", "source": "openml", "version": 3},
    {"name": "MLL", "source": "openml", "version": 1},
    {"name": "vote", "source": "openml", "version": 1},
    {"name": "zoo", "source": "openml", "version": 1},
    {"name": "GLI", "source": "openml", "version": 1},
    {"name": "SRBCT", "source": "openml", "version": 1},
    {"name": "AP_Uterus_Kidney", "source": "openml", "version": 1},
    {"name": "AP_Ovary_Kidney", "source": "openml", "version": 1},
    {"name": "AP_Omentum_Kidney", "source": "openml", "version": 1},
    {"name": "AP_Ovary_Lung", "source": "openml", "version": 1},
    {"name": "AP_Prostate_Ovary", "source": "openml", "version": 1},
    {"name": "AP_Colon_Prostate", "source": "openml", "version": 1},
    {"name": "satimage", "source": "openml", "version": 1},
    {"name": "pendigits", "source": "openml", "version": 1},
    {"name": "letter", "source": "openml", "version": 1},
    {"name": "page-blocks", "source": "openml", "version": 1},
]


def load_dataset(spec):
    name = spec["name"]

    if spec["source"] == "builtin":
        if name == "iris":
            X = skdata.load_iris()
        elif name == "wine":
            X = skdata.load_wine()
        elif name == "digits":
            X = skdata.load_digits()
        else:
            raise ValueError(f"Unknown built-in dataset: {name}")
    else:
        X = skdata.fetch_openml(name=name, version=spec.get("version", 1))

    dados = X["data"]
    target = X["target"]

    # Same fixed subsampling protocol as the first experimental battery.
    if name == "satimage":
        dados, _, target, _ = train_test_split(
            dados,
            target,
            train_size=0.50,
            random_state=SAMPLING_RANDOM_STATE,
        )
    elif name == "pendigits":
        dados, _, target, _ = train_test_split(
            dados,
            target,
            train_size=0.50,
            random_state=SAMPLING_RANDOM_STATE,
        )
    elif name == "letter":
        dados, _, target, _ = train_test_split(
            dados,
            target,
            train_size=0.25,
            random_state=SAMPLING_RANDOM_STATE,
        )

    return dados, target


def preprocess_dataset(dados, target):
    """Apply the preprocessing used by the first experimental battery once."""
    if scipy.sparse.issparse(dados):
        dados = dados.toarray()
        dados = np.asarray(dados)
    elif not isinstance(dados, np.ndarray):
        dados = dados.copy()
        cat_cols = dados.select_dtypes(["category"]).columns
        dados[cat_cols] = dados[cat_cols].apply(lambda x: x.cat.codes)
        dados = dados.to_numpy()

    target = LabelEncoder().fit_transform(target)
    dados = np.nan_to_num(dados)
    dados = preprocessing.scale(dados)

    return dados, target


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
METRIC_COLORS = {
    "ARI": "#0072B2",
    "AMI": "#E69F00",
    "FM": "#009E73",
    "VM": "#D55E00",
}


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))


def add_reference_k_markers(ax, k_values, metric_series, k_log2, k_sqrt):
    marker_specs = [
        (k_log2, "o", f"k = round(log2(n)) = {k_log2}"),
        (k_sqrt, "^", f"k = round(sqrt(n)) = {k_sqrt}"),
    ]

    for k_ref, marker, label in marker_specs:
        if k_ref not in k_values:
            continue

        idx = k_values.index(k_ref)
        for metric_name, values in metric_series:
            ax.scatter(
                k_ref,
                values[idx],
                marker=marker,
                s=75,
                color=METRIC_COLORS[metric_name],
                edgecolor="black",
                linewidth=0.7,
                zorder=5,
            )

        ax.scatter(
            [],
            [],
            marker=marker,
            s=75,
            facecolor="white",
            edgecolor="black",
            linewidth=0.7,
            label=label,
        )


def format_metric_axis(ax, k_values, title):
    ax.set_xlabel("k")
    ax.set_ylabel("Metric value")
    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.5)

    if not k_values:
        return

    ax.set_xlim(min(k_values) - 0.5, max(k_values) + 0.5)

    # Keep diagnostic plots readable even when k = 2,...,99.
    step = max(1, len(k_values) // 20)
    ticks = k_values[::step]
    if k_values[-1] not in ticks:
        ticks = ticks + [k_values[-1]]
    ax.set_xticks(ticks)


def save_metric_plot(dataset_name, k_values, metric_series, title_suffix,
                     file_suffix, k_log2, k_sqrt):
    fig, ax = plt.subplots(figsize=(14, 6))

    for metric_name, values in metric_series:
        ax.plot(
            k_values,
            values,
            label=metric_name,
            color=METRIC_COLORS[metric_name],
            linewidth=2,
        )

    add_reference_k_markers(ax, k_values, metric_series, k_log2, k_sqrt)
    format_metric_axis(ax, k_values, f"{dataset_name} - {title_suffix}")
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()

    out = IMG_DIR / f"{safe_name(dataset_name)}_{file_suffix}.png"
    fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def save_comparison_plot(dataset_name, k_values, euclidean_series,
                         curvature_series, k_log2, k_sqrt):
    fig, ax = plt.subplots(figsize=(14, 7))

    for (metric_name, e_values), (metric_name_c, c_values) in zip(
        euclidean_series, curvature_series
    ):
        if metric_name != metric_name_c:
            raise ValueError("Euclidean and curvature metric series do not match.")

        color = METRIC_COLORS[metric_name]
        ax.plot(
            k_values,
            e_values,
            color=color,
            linewidth=5,
            linestyle="--",
            alpha=0.25,
            label=f"Euclidean {metric_name}",
            zorder=1,
        )
        ax.plot(
            k_values,
            c_values,
            color=color,
            linewidth=2.2,
            label=f"k-MST {metric_name}",
            zorder=3,
        )

    # Add reference markers to both sets of curves.
    combined_series = []
    for e, c in zip(euclidean_series, curvature_series):
        combined_series.append(e)
        combined_series.append(c)
    add_reference_k_markers(ax, k_values, combined_series, k_log2, k_sqrt)

    format_metric_axis(
        ax,
        k_values,
        f"{dataset_name} - Euclidean MST versus curvature-aware k-MST",
    )
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()

    out = IMG_DIR / f"{safe_name(dataset_name)}_comparison.png"
    fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# -----------------------------------------------------------------------------
# Experiment
# -----------------------------------------------------------------------------
CSV_FIELDS = [
    "dataset",
    "dataset_index",
    "n",
    "m_original",
    "m_curvature",
    "c",
    "k",
    "k_log2",
    "k_sqrt",
    "euclidean_ari",
    "euclidean_ami",
    "euclidean_fm",
    "euclidean_vm",
    "kmst_ari",
    "kmst_ami",
    "kmst_fm",
    "kmst_vm",
    "delta_ari",
    "delta_ami",
    "delta_fm",
    "delta_vm",
    "elapsed_seconds",
    "status",
    "error",
]


def run_dataset(spec, dataset_index, csv_writer, csv_file):
    dataset_name = spec["name"]
    print("\n" + "=" * 90)
    print(f"DATASET {dataset_index:02d}/{len(DATASETS)}: {dataset_name}")
    print("=" * 90)

    dados_raw, target_raw = load_dataset(spec)
    dados, target = preprocess_dataset(dados_raw, target_raw)

    n = dados.shape[0]
    m_original = dados.shape[1]
    c = len(np.unique(target))
    k_log2 = round(np.log2(n))
    k_sqrt = round(np.sqrt(n))

    # k must satisfy k + 1 <= n in NearestNeighbors.
    k_upper = min(K_MAX, n - 1)
    if k_upper < K_MIN:
        raise ValueError(
            f"Dataset {dataset_name} has n={n}, which does not allow k >= {K_MIN}."
        )
    k_values = list(range(K_MIN, k_upper + 1))

    print(f"N = {n}")
    print(f"M = {m_original}")
    print(f"C = {c}")
    print(f"k_log2 = {k_log2}")
    print(f"k_sqrt = {k_sqrt}")
    print(f"k range = {k_values[0]}..{k_values[-1]} ({len(k_values)} values)")

    # Fixed curvature working representation for this complete k sweep.
    curvature_dados = prepare_curvature_representation(dados)
    m_curvature = curvature_dados.shape[1]
    print(f"Curvature working dimension = {m_curvature}")

    print("Computing global Euclidean MST connectivity backbone once...")
    backbone_start = time.time()
    T_euclidean, mst_edges = compute_global_euclidean_mst_backbone(dados)
    print(f"Backbone computed in {time.time() - backbone_start:.4f} s")

    # The Euclidean MST baseline is fixed for the dataset; compute its partition once.
    euclidean_start = time.time()
    euclidean_forest = mst_clustering_divisive_WCSS_via_CH(
        T_euclidean, dados, target
    )
    euclidean_labels = label_samples(euclidean_forest, target)
    euclidean_metrics = compute_external_metrics(target, euclidean_labels)
    print(
        "Euclidean MST baseline: "
        f"ARI={euclidean_metrics['ARI']:.6f}, "
        f"AMI={euclidean_metrics['AMI']:.6f}, "
        f"FM={euclidean_metrics['FM']:.6f}, "
        f"VM={euclidean_metrics['VM']:.6f} "
        f"({time.time() - euclidean_start:.4f} s)"
    )

    successful_k = []
    e_ari, e_ami, e_fm, e_vm = [], [], [], []
    c_ari, c_ami, c_fm, c_vm = [], [], [], []

    for k in k_values:
        k_start = time.time()
        print(f"\n[{dataset_name}] K = {k}")

        try:
            curvatures = Curvature_Estimation(curvature_dados, k)
            K_norm = normalize(curvatures)

            G = build_KNN_Graph(dados, k, mst_edges)

            for u, v, d in G.edges(data=True):
                d["weight"] *= (K_norm[u] + K_norm[v])

            T_min = nx.minimum_spanning_tree(G)
            curvature_forest = mst_clustering_divisive_WCSS_via_CH(
                T_min, dados, target
            )
            curvature_labels = label_samples(curvature_forest, target)
            curvature_metrics = compute_external_metrics(target, curvature_labels)

            elapsed = time.time() - k_start

            successful_k.append(k)
            e_ari.append(euclidean_metrics["ARI"])
            e_ami.append(euclidean_metrics["AMI"])
            e_fm.append(euclidean_metrics["FM"])
            e_vm.append(euclidean_metrics["VM"])
            c_ari.append(curvature_metrics["ARI"])
            c_ami.append(curvature_metrics["AMI"])
            c_fm.append(curvature_metrics["FM"])
            c_vm.append(curvature_metrics["VM"])

            print(
                "k-MST: "
                f"ARI={curvature_metrics['ARI']:.6f}, "
                f"AMI={curvature_metrics['AMI']:.6f}, "
                f"FM={curvature_metrics['FM']:.6f}, "
                f"VM={curvature_metrics['VM']:.6f}"
            )
            print(
                "Delta (k-MST - Euclidean): "
                f"ARI={curvature_metrics['ARI'] - euclidean_metrics['ARI']:+.6f}, "
                f"AMI={curvature_metrics['AMI'] - euclidean_metrics['AMI']:+.6f}, "
                f"FM={curvature_metrics['FM'] - euclidean_metrics['FM']:+.6f}, "
                f"VM={curvature_metrics['VM'] - euclidean_metrics['VM']:+.6f}"
            )
            print(f"Elapsed for k={k}: {elapsed:.4f} s")

            row = {
                "dataset": dataset_name,
                "dataset_index": dataset_index,
                "n": n,
                "m_original": m_original,
                "m_curvature": m_curvature,
                "c": c,
                "k": k,
                "k_log2": k_log2,
                "k_sqrt": k_sqrt,
                "euclidean_ari": euclidean_metrics["ARI"],
                "euclidean_ami": euclidean_metrics["AMI"],
                "euclidean_fm": euclidean_metrics["FM"],
                "euclidean_vm": euclidean_metrics["VM"],
                "kmst_ari": curvature_metrics["ARI"],
                "kmst_ami": curvature_metrics["AMI"],
                "kmst_fm": curvature_metrics["FM"],
                "kmst_vm": curvature_metrics["VM"],
                "delta_ari": curvature_metrics["ARI"] - euclidean_metrics["ARI"],
                "delta_ami": curvature_metrics["AMI"] - euclidean_metrics["AMI"],
                "delta_fm": curvature_metrics["FM"] - euclidean_metrics["FM"],
                "delta_vm": curvature_metrics["VM"] - euclidean_metrics["VM"],
                "elapsed_seconds": elapsed,
                "status": "ok",
                "error": "",
            }
            csv_writer.writerow(row)
            csv_file.flush()

        except Exception as exc:
            elapsed = time.time() - k_start
            error_message = f"{type(exc).__name__}: {exc}"
            print(f"ERROR at k={k}: {error_message}")
            traceback.print_exc()

            row = {
                "dataset": dataset_name,
                "dataset_index": dataset_index,
                "n": n,
                "m_original": m_original,
                "m_curvature": m_curvature,
                "c": c,
                "k": k,
                "k_log2": k_log2,
                "k_sqrt": k_sqrt,
                "elapsed_seconds": elapsed,
                "status": "error",
                "error": error_message,
            }
            csv_writer.writerow(row)
            csv_file.flush()

    if successful_k:
        euclidean_series = [
            ("ARI", e_ari),
            ("AMI", e_ami),
            ("FM", e_fm),
            ("VM", e_vm),
        ]
        curvature_series = [
            ("ARI", c_ari),
            ("AMI", c_ami),
            ("FM", c_fm),
            ("VM", c_vm),
        ]

        p1 = save_metric_plot(
            dataset_name,
            successful_k,
            euclidean_series,
            "Euclidean MST-based clustering",
            "euclidean",
            k_log2,
            k_sqrt,
        )
        p2 = save_metric_plot(
            dataset_name,
            successful_k,
            curvature_series,
            "Curvature-aware k-MST clustering",
            "kmst",
            k_log2,
            k_sqrt,
        )
        p3 = save_comparison_plot(
            dataset_name,
            successful_k,
            euclidean_series,
            curvature_series,
            k_log2,
            k_sqrt,
        )

        print("\nFigures saved:")
        print(f"  {p1}")
        print(f"  {p2}")
        print(f"  {p3}")
    else:
        print(f"No successful k values for {dataset_name}; no figures generated.")



def main():
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with open(LOG_PATH, "w", encoding="utf-8") as log_file:
        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)

        try:
            print("k-MST k-sensitivity experiment")
            print(f"Script: {SCRIPT_PATH.name}")
            print(f"Images: {IMG_DIR}")
            print(f"Files:  {FILES_DIR}")
            print(f"Log:    {LOG_PATH}")
            print(f"CSV:    {CSV_PATH}")
            print(f"Datasets: {len(DATASETS)}")
            print(f"Requested k interval: {K_MIN}..{K_MAX}")
            print()

            experiment_start = time.time()

            with open(CSV_PATH, "w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
                writer.writeheader()
                csv_file.flush()

                for dataset_index, spec in enumerate(DATASETS, start=1):
                    try:
                        run_dataset(spec, dataset_index, writer, csv_file)
                    except Exception as exc:
                        dataset_name = spec["name"]
                        error_message = f"{type(exc).__name__}: {exc}"
                        print("\n" + "!" * 90)
                        print(f"DATASET-LEVEL ERROR: {dataset_name}")
                        print(error_message)
                        traceback.print_exc()
                        print("Continuing with the next dataset.")
                        print("!" * 90)

                        writer.writerow({
                            "dataset": dataset_name,
                            "dataset_index": dataset_index,
                            "status": "dataset_error",
                            "error": error_message,
                        })
                        csv_file.flush()

            total_elapsed = time.time() - experiment_start
            print("\n" + "=" * 90)
            print("EXPERIMENT FINISHED")
            print(f"Total elapsed time: {total_elapsed:.2f} s")
            print(f"Results CSV: {CSV_PATH}")
            print(f"Execution log: {LOG_PATH}")
            print(f"Figures directory: {IMG_DIR}")
            print("=" * 90)

        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()
