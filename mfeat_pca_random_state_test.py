"""
Targeted diagnostic for the mfeat-karhunen discrepancy.

The original k-MST code applies PCA(n_components=25) inside curvature
estimation when m > 50, without fixing random_state. This script keeps the
entire pipeline fixed and varies only the PCA random_state.

Primary test:
  - mfeat-karhunen, OpenML version 1
  - k = round(log2(n))
  - 30 controlled PCA seeds, including seed 42
  - PCA uses svd_solver='auto' (the original default behavior)
  - the actual solver selected by scikit-learn is logged

If the installed scikit-learn version chooses a deterministic solver for
svd_solver='auto', the script also runs an explicit randomized-PCA diagnostic.

Outputs:
  results/mfeat_pca_random_state_test_results.csv
  results/mfeat_pca_random_state_test_execution_log.txt
"""

import csv
import platform
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import sklearn
import sklearn.datasets as skdata
import sklearn.neighbors as sknn
from sklearn import preprocessing
from sklearn.decomposition import PCA
from sklearn.metrics.cluster import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    fowlkes_mallows_score,
    v_measure_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

DATASET_NAME = "mfeat-karhunen"
DATASET_VERSION = 1
PCA_COMPONENTS = 25

# 30 controlled seeds. Seed 42 is included because it was used in the
# controlled k-sensitivity experiment.
PCA_SEEDS = [42] + list(range(29))

# Values currently under investigation in the manuscript.
TARGET_ARI_TABLE_II = 0.6088
TARGET_ARI_TABLE_VI = 0.6641

# Recent sklearn versions may choose a deterministic solver for 'auto'.
# In that case, run a second diagnostic forcing randomized PCA.
RUN_RANDOMIZED_DIAGNOSTIC_IF_NEEDED = True

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULTS_DIR / "mfeat_pca_random_state_test_results.csv"
LOG_PATH = RESULTS_DIR / "mfeat_pca_random_state_test_execution_log.txt"


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------

class Tee:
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
# Original k-MST core
# -----------------------------------------------------------------------------

def build_KNN_Graph(dados, k):
    """Build k-NN graph and add the global Euclidean MST backbone."""
    n = dados.shape[0]

    complete_graph = sknn.kneighbors_graph(
        dados, n_neighbors=n - 1, mode="distance"
    )
    W_K = complete_graph.toarray()
    K_n = nx.from_numpy_array(W_K)
    W_mst = nx.minimum_spanning_tree(K_n)

    mst_edges = [
        (u, v, d["weight"])
        for u, v, d in W_mst.edges(data=True)
    ]

    knn_graph = sknn.kneighbors_graph(
        dados, n_neighbors=k, mode="distance"
    )
    W = knn_graph.toarray()
    G = nx.from_numpy_array(W)
    G.add_weighted_edges_from(mst_edges)

    if not nx.is_connected(G):
        raise RuntimeError("The MST-augmented k-NN graph is not connected.")

    return G


def curvature_estimation_from_representation(dados, k):
    """
    Compute the determinant-based local descriptor after PCA.

    The implementation below preserves the original first-experiment logic.
    PCA itself is moved outside only so its random_state can be controlled.
    """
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

        # Preserved from the original implementation.
        ni = len(indices)

        if ni > 1:
            I = np.cov(amostras.T)
            I = I + 0.0001 * np.eye(I.shape[0])
        else:
            I = np.eye(m)

        v, w = np.linalg.eig(I)
        ordem = v.argsort()
        Wpca = w[:, ordem[::-1]]

        for j in range(m):
            Squared[:, j] = Wpca[:, j] ** 2

        col = 0
        for j in range(m):
            for l in range(j, m):
                if j != l:
                    Cross[:, col] = Wpca[:, j] * Wpca[:, l]
                    col += 1

        Wpca = np.column_stack((np.ones(m), Wpca))
        Wpca = np.hstack((Wpca, Squared))
        Wpca = np.hstack((Wpca, Cross))

        H = Wpca[:, (m + 1):]
        II = np.dot(H, H.T)

        # Keep the original implementation used for the historical results.
        S = -np.dot(II, I)
        curvatures[i] = np.linalg.det(S)

    return curvatures


def normalize(arr):
    """
    Original min-max normalization.

    Important: do NOT use np.isclose here. The determinant-based curvature
    values can be extremely small in magnitude, so np.isclose with its default
    absolute tolerance (1e-8) can incorrectly classify distinct min/max values
    as equal.
    """
    arr_min = np.min(arr)
    arr_max = np.max(arr)
    span = arr_max - arr_min

    # Only reject a truly degenerate array, preserving the original behavior.
    if span == 0.0:
        raise RuntimeError(
            "Cannot normalize curvatures because the range is exactly zero. "
            f"min={arr_min:.18e}, max={arr_max:.18e}"
        )

    return (arr - arr_min) / span


def mst_clustering_divisive_WCSS_via_CH(T, dados, rotulos):
    """Greedy tree cutting by CH maximization, matching the original code."""
    n = len(rotulos)
    c = len(np.unique(rotulos))
    number_of_cuts = c - 1
    T_ = T.copy()

    for _ in range(number_of_cuts):
        arestas = []
        medidas = []

        for u, v in list(T_.edges()):
            arestas.append((u, v))
            labels = np.zeros(n)

            T_.remove_edge(u, v)

            code = 0
            for component in nx.connected_components(T_):
                idx = np.array(list(component))
                labels[idx] = code
                code += 1

            ch = calinski_harabasz_score(dados, labels)
            medidas.append(ch)

            T_.add_edge(u, v)

        best = np.asarray(medidas).argmax()
        T_.remove_edge(*arestas[best])

    return T_


def label_samples(T, rotulos):
    n = len(rotulos)
    labels = np.zeros(n)

    code = 0
    for component in nx.connected_components(T):
        idx = np.array(list(component))
        labels[idx] = code
        code += 1

    return labels


def external_metrics(target, labels):
    return {
        "ari": adjusted_rand_score(target, labels),
        "ami": adjusted_mutual_info_score(target, labels),
        "fm": fowlkes_mallows_score(target, labels),
        "vm": v_measure_score(target, labels),
    }


# -----------------------------------------------------------------------------
# One controlled realization
# -----------------------------------------------------------------------------

def run_one_pca_seed(
    dados,
    target,
    G_base,
    k,
    pca_seed,
    requested_solver,
    run_index,
):
    start = time.time()

    # This is the only controlled source of variation.
    pca = PCA(
        n_components=PCA_COMPONENTS,
        svd_solver=requested_solver,
        random_state=pca_seed,
    )
    curvature_representation = pca.fit_transform(dados)

    # Diagnostic only: which solver did sklearn actually select?
    actual_solver = getattr(pca, "_fit_svd_solver", "unknown")

    curvatures = curvature_estimation_from_representation(
        curvature_representation, k
    )
    K_norm = normalize(curvatures)

    # Same graph topology and Euclidean edge lengths for every PCA realization.
    G = G_base.copy()
    for u, v, d in G.edges(data=True):
        d["weight"] *= (K_norm[u] + K_norm[v])

    T_min = nx.minimum_spanning_tree(G)
    clustered_tree = mst_clustering_divisive_WCSS_via_CH(
        T_min, dados, target
    )
    labels = label_samples(clustered_tree, target)
    scores = external_metrics(target, labels)

    return {
        "run_index": run_index,
        "requested_solver": requested_solver,
        "actual_solver": actual_solver,
        "pca_random_state": pca_seed,
        "k": k,
        "ari": scores["ari"],
        "ami": scores["ami"],
        "fm": scores["fm"],
        "vm": scores["vm"],
        "curvature_min": float(np.min(curvatures)),
        "curvature_max": float(np.max(curvatures)),
        "curvature_mean": float(np.mean(curvatures)),
        "elapsed_seconds": time.time() - start,
    }


# -----------------------------------------------------------------------------
# Output helpers
# -----------------------------------------------------------------------------

CSV_FIELDS = [
    "run_index",
    "requested_solver",
    "actual_solver",
    "pca_random_state",
    "k",
    "ari",
    "ami",
    "fm",
    "vm",
    "curvature_min",
    "curvature_max",
    "curvature_mean",
    "elapsed_seconds",
]


def append_csv_row(result):
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writerow(result)


def print_run_result(result):
    print(
        f"requested={result['requested_solver']} | "
        f"actual={result['actual_solver']} | "
        f"seed={result['pca_random_state']} | "
        f"ARI={result['ari']:.6f} | "
        f"AMI={result['ami']:.6f} | "
        f"FM={result['fm']:.6f} | "
        f"VM={result['vm']:.6f} | "
        f"time={result['elapsed_seconds']:.2f}s"
    )


def summarize(results, title):
    if not results:
        return

    print()
    print("=" * 80)
    print(title)
    print("=" * 80)

    for metric in ["ari", "ami", "fm", "vm"]:
        values = np.array([r[metric] for r in results], dtype=float)
        print(
            f"{metric.upper():>3}: "
            f"mean={values.mean():.6f} | "
            f"std={values.std(ddof=1):.6f} | "
            f"min={values.min():.6f} | "
            f"max={values.max():.6f} | "
            f"unique={len(np.unique(np.round(values, 12)))}"
        )

    aris = np.array([r["ari"] for r in results], dtype=float)

    idx_ii = int(np.argmin(np.abs(aris - TARGET_ARI_TABLE_II)))
    idx_vi = int(np.argmin(np.abs(aris - TARGET_ARI_TABLE_VI)))

    r_ii = results[idx_ii]
    r_vi = results[idx_vi]

    print()
    print(f"Target Table II ARI = {TARGET_ARI_TABLE_II:.4f}")
    print(
        f"  closest seed={r_ii['pca_random_state']} | "
        f"ARI={r_ii['ari']:.6f} | "
        f"abs.diff={abs(r_ii['ari'] - TARGET_ARI_TABLE_II):.6f}"
    )

    print(f"Target Table VI ARI = {TARGET_ARI_TABLE_VI:.4f}")
    print(
        f"  closest seed={r_vi['pca_random_state']} | "
        f"ARI={r_vi['ari']:.6f} | "
        f"abs.diff={abs(r_vi['ari'] - TARGET_ARI_TABLE_VI):.6f}"
    )

    print()
    print(
        f"ARI range contains {TARGET_ARI_TABLE_II:.4f}: "
        f"{aris.min() <= TARGET_ARI_TABLE_II <= aris.max()}"
    )
    print(
        f"ARI range contains {TARGET_ARI_TABLE_VI:.4f}: "
        f"{aris.min() <= TARGET_ARI_TABLE_VI <= aris.max()}"
    )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    print("=" * 80)
    print("mfeat-karhunen PCA RANDOM-STATE DIAGNOSTIC")
    print("=" * 80)

    print("\nEnvironment")
    print("-" * 80)
    print("Python:", sys.version.replace("\n", " "))
    print("Platform:", platform.platform())
    print("NumPy:", np.__version__)
    print("scikit-learn:", sklearn.__version__)
    print("NetworkX:", nx.__version__)

    print("\nLoading OpenML dataset...")
    X = skdata.fetch_openml(
        name=DATASET_NAME,
        version=DATASET_VERSION,
    )

    dados = X["data"]
    target = X["target"]

    if hasattr(dados, "toarray"):
        try:
            dados = dados.toarray()
        except Exception:
            pass

    if hasattr(dados, "to_numpy"):
        dados = dados.to_numpy()

    dados = np.asarray(dados)
    dados = np.nan_to_num(dados)
    target = LabelEncoder().fit_transform(target)

    # Same standardization used in the experiment.
    dados = preprocessing.scale(dados)

    n, m = dados.shape
    c = len(np.unique(target))
    k = round(np.log2(n))

    print("\nDataset")
    print("-" * 80)
    print(f"Name: {DATASET_NAME}")
    print(f"N = {n}")
    print(f"M = {m}")
    print(f"C = {c}")
    print(f"k = round(log2(n)) = {k}")
    print(f"PCA components = {PCA_COMPONENTS}")

    if m <= 50:
        raise RuntimeError("Unexpected dimensionality: PCA would not be used.")

    print("\nBuilding fixed MST-augmented k-NN graph...")
    start_graph = time.time()
    G_base = build_KNN_Graph(dados, k)
    print(f"Fixed graph completed in {time.time() - start_graph:.2f}s")

    # Start a fresh CSV.
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()

    # -------------------------------------------------------------------------
    # Primary test: original PCA solver selection
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PRIMARY TEST: PCA(svd_solver='auto')")
    print("=" * 80)

    auto_results = []

    for i, seed in enumerate(PCA_SEEDS, start=1):
        print(f"\n[AUTO {i:02d}/{len(PCA_SEEDS)}] seed={seed}")

        result = run_one_pca_seed(
            dados=dados,
            target=target,
            G_base=G_base,
            k=k,
            pca_seed=seed,
            requested_solver="auto",
            run_index=i,
        )

        auto_results.append(result)
        append_csv_row(result)
        print_run_result(result)

    summarize(auto_results, "SUMMARY — svd_solver='auto'")

    auto_solvers = sorted(set(str(r["actual_solver"]) for r in auto_results))
    auto_aris = np.array([r["ari"] for r in auto_results], dtype=float)
    auto_varies = len(np.unique(np.round(auto_aris, 12))) > 1

    print("\nActual solver(s):", auto_solvers)
    print("ARI varies across PCA seeds:", auto_varies)

    # -------------------------------------------------------------------------
    # Compatibility diagnostic for newer sklearn versions
    # -------------------------------------------------------------------------
    randomized_results = []

    need_randomized_test = (
        RUN_RANDOMIZED_DIAGNOSTIC_IF_NEEDED
        and (not auto_varies or "randomized" not in auto_solvers)
    )

    if need_randomized_test:
        print("\n" + "=" * 80)
        print("ADDITIONAL DIAGNOSTIC: PCA(svd_solver='randomized')")
        print("=" * 80)
        print(
            "The current sklearn 'auto' policy did not expose randomized-PCA "
            "variation. Explicit randomized PCA is therefore tested to diagnose "
            "the mechanism that can occur under another sklearn version/policy."
        )

        for i, seed in enumerate(PCA_SEEDS, start=1):
            print(f"\n[RANDOMIZED {i:02d}/{len(PCA_SEEDS)}] seed={seed}")

            result = run_one_pca_seed(
                dados=dados,
                target=target,
                G_base=G_base,
                k=k,
                pca_seed=seed,
                requested_solver="randomized",
                run_index=i,
            )

            randomized_results.append(result)
            append_csv_row(result)
            print_run_result(result)

        summarize(
            randomized_results,
            "SUMMARY — svd_solver='randomized'",
        )

    # -------------------------------------------------------------------------
    # Final diagnostic
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("DIAGNOSTIC CONCLUSION")
    print("=" * 80)

    if auto_varies:
        print(
            "The k-MST result changes when only PCA random_state changes under "
            "the original PCA solver configuration (svd_solver='auto')."
        )
        print(
            "This directly supports uncontrolled PCA randomness as a source of "
            "the mfeat-karhunen run-to-run discrepancy."
        )

    elif randomized_results:
        randomized_aris = np.array(
            [r["ari"] for r in randomized_results], dtype=float
        )
        randomized_varies = (
            len(np.unique(np.round(randomized_aris, 12))) > 1
        )

        if randomized_varies:
            print(
                "The current sklearn 'auto' solver is deterministic for this "
                "configuration, but randomized PCA changes the k-MST result."
            )
            print(
                "This confirms the mechanism, but the historical explanation "
                "should also consider the sklearn version used for the original "
                "tables."
            )
        else:
            print(
                "No meaningful PCA-seed effect was observed. Do not attribute "
                "the table discrepancy to PCA random_state without further work."
            )
    else:
        print(
            "No PCA-seed variation was observed. Further investigation is needed."
        )

    print("\nFiles written:")
    print(" CSV:", CSV_PATH)
    print(" LOG:", LOG_PATH)


if __name__ == "__main__":
    with LOG_PATH.open("w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        sys.stdout = Tee(original_stdout, log_file)

        try:
            main()
        finally:
            sys.stdout = original_stdout

    print("\nExecution finished.")
    print("Results:")
    print(" ", CSV_PATH)
    print(" ", LOG_PATH)
