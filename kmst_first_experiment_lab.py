"""

Curvature-aware k-MST clustering for nonlinear data

First set of experiments

Author: Alexandre L. M. Levada

"""
import time
import warnings
import matplotlib as mpl
import numpy as np
import scipy
import umap
import networkx as nx
import matplotlib.pyplot as plt
import sklearn.neighbors as sknn
import sklearn.datasets as skdata
import sklearn.utils.graph as sksp
import statistics as stats
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.tree import DecisionTreeClassifier as DTC
from sklearn.naive_bayes import GaussianNB as GNB
from sklearn.ensemble import RandomForestClassifier as RFC
from sklearn.neural_network import MLPClassifier as MLP
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
from sklearn.gaussian_process import GaussianProcessClassifier as GPC
import xgboost as xgb
from sklearn import preprocessing
from sklearn import metrics
from numpy import inf
from scipy import optimize
from scipy.signal import medfilt
from networkx.convert_matrix import from_numpy_array
from sklearn.model_selection import train_test_split
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.cluster import calinski_harabasz_score
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.metrics.cluster import adjusted_mutual_info_score
from sklearn.metrics.cluster import fowlkes_mallows_score
from sklearn.metrics.cluster import v_measure_score
from sklearn.covariance import LedoitWolf

from mecuco import Mean_Curvatures

# To avoid unnecessary warning messages
warnings.simplefilter(action='ignore')

def build_KNN_Graph_explicit(dados, k):
    n = dados.shape[0]

    # Global Euclidean graph used to obtain a spanning backbone
    complete_graph = sknn.kneighbors_graph(dados, n_neighbors=n - 1, mode="distance")

    # Explicit union symmetrization
    complete_graph = complete_graph.maximum(complete_graph.T)

    complete_nx = nx.from_scipy_sparse_array(complete_graph, create_using=nx.Graph)

    euclidean_mst = nx.minimum_spanning_tree(complete_nx, weight="weight")

    # Local kNN graph
    knn_graph = sknn.kneighbors_graph(dados, n_neighbors=k, mode="distance")

    # Explicit union symmetrization
    knn_graph = knn_graph.maximum(knn_graph.T)

    G = nx.from_scipy_sparse_array(knn_graph, create_using=nx.Graph)

    # Add the global MST as a connectivity backbone
    G.add_edges_from(euclidean_mst.edges(data=True))

    if not nx.is_connected(G):
        raise RuntimeError("The augmented kNN graph is unexpectedly disconnected.")

    return G

# Build the KNN graph
def build_KNN_Graph(dados, k):
    n = dados.shape[0]
    # Build a graph
    CompleteGraph = sknn.kneighbors_graph(dados, n_neighbors=n-1, mode='distance')
    # Adjacency matrix
    W_K = CompleteGraph.toarray()
    # NetworkX format
    K_n = nx.from_numpy_array(W_K)
    # MST
    W_mst = nx.minimum_spanning_tree(K_n)
    mst = [(u, v, d) for (u, v, d) in W_mst.edges(data=True)]
    mst_edges = []
    for edge in mst:
        edge_tuple = (edge[0], edge[1], edge[2]['weight'])
        mst_edges.append(edge_tuple)
    # Create the k-NNG
    knnGraph = sknn.kneighbors_graph(dados, n_neighbors=k, mode='distance')
    # Adjacency matrix
    W = knnGraph.toarray()
    # NetworkX format
    G = nx.from_numpy_array(W)
    # To assure the k-NNG is connected we add te MST edges
    G.add_weighted_edges_from(mst_edges)
    # Convert to adjacency matrix
    
    # Defensive verification: the MST augmentation must guarantee connectivity
    if not nx.is_connected(G):
        raise RuntimeError("The MST-augmented kNN graph must be connected.")
    
    return G

# Build the KNN graph
def build_KNN_Graph_first_version(dados, k):
    n = dados.shape[0]
    # Build a graph
    CompleteGraph = sknn.kneighbors_graph(dados, n_neighbors=n-1, mode='distance')
    # Adjacency matrix
    W_K = CompleteGraph.toarray()
    # NetworkX format
    K_n = nx.from_numpy_array(W_K)
    # MST
    W_mst = nx.minimum_spanning_tree(K_n)
    mst = [(u, v, d) for (u, v, d) in W_mst.edges(data=True)]
    mst_edges = []
    for edge in mst:
        edge_tuple = (edge[0], edge[1], edge[2]['weight'])
        mst_edges.append(edge_tuple)
    # Create the k-NNG
    knnGraph = sknn.kneighbors_graph(dados, n_neighbors=k, mode='distance')
    # Adjacency matrix
    W = knnGraph.toarray()
    # NetworkX format
    G = nx.from_numpy_array(W)
    # To assure the k-NNG is connected we add te MST edges
    G.add_weighted_edges_from(mst_edges)
    # Convert to adjacency matrix
    return G

# Computes the curvatures of all samples in the training set
def Curvature_Estimation(dados, k):
    n = dados.shape[0]
    m = dados.shape[1]
    if m > 50:
        m = 25
        dados = PCA(n_components=m).fit_transform(dados)
    # First and second fundamental forms
    I = np.zeros((m, m))
    Squared = np.zeros((m, m))
    ncol = (m*(m-1))//2
    Cross = np.zeros((m, ncol))
    # Second fundamental form
    II = np.zeros((m, m))
    S = np.zeros((m, m))
    curvatures = np.zeros(n)
    # Compute the nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=k+1, metric='euclidean', algorithm='auto').fit(dados)
    distances, indices = nbrs.kneighbors(dados)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # Computes the means and covariance matrices for each patch
    for i in range(n):       
        ######## First form
        amostras = dados[indices[i]]
        #ni = len(indices)
        ni = len(indices[i]) # Correção -> indices é a matriz de vizinhos de todos os pontos
        if ni > 1:
            # Local first form 
            I = np.cov(amostras.T)
            I = I + 0.0001*np.eye(I.shape[0])
            # covariance = LedoitWolf().fit(amostras)
            # I = covariance.covariance_
        else:
            I = np.eye(m)
        # Compute the eigenvectors
        v, w = np.linalg.eig(I)
        # Sort the eigenvalues
        ordem = v.argsort()
        # Select the eigenvectors in decreasing order (in columns)
        Wpca = w[:, ordem[::-1]]
        # Second form
        for j in range(0, m):
            Squared[:, j] = Wpca[:, j]**2
        col = 0
        for j in range(0, m):
            for l in range(j, m):
                if j != l:
                    Cross[:, col] = Wpca[:, j]*Wpca[:, l]
                    col += 1
        Wpca = np.column_stack((np.ones(m), Wpca))
        Wpca = np.hstack((Wpca, Squared))
        Wpca = np.hstack((Wpca, Cross))        
        # Discard the first m columns of H
        H = Wpca[:, (m+1):]        
        # Second form
        II = np.dot(H, H.T)
        S = -np.dot(II, I)
        #curvatures[i] = np.linalg.det(S)    # Gaussian curvature
        #curvatures[i] = np.trace(S)        # Mean curvature
        
        # Use log-magnitude of the determinant to avoid numerical collapse.
        # The raw determinant can be extremely small in high-dimensional settings.
        # Taking log(abs(det(S))) spreads values that would otherwise be near zero.
        det_S = np.linalg.det(S)
        curvatures[i] = np.log(np.abs(det_S) + 1e-300)
        
        #norma de Frobenius:
        #curvatures[i] = np.linalg.norm(S, ord='fro')
    return curvatures

# Normalize array to interval [0, 1]
def normalize(arr):
    norm_arr = (arr - np.min(arr)) / (np.max(arr) - np.min(arr))
    return norm_arr


# MST based clustering: divisive approach (Calinski-Harabasz)
def mst_clustering_divisive_CH(T, dados, rotulos):
    #Number of samples
    n = len(rotulos)
    # Number of classes
    c = len(np.unique(rotulos))
    # Number of edges to be removed
    K = c - 1
    # Number of edges in the MST
    n_edges = len(T.edges())
    # Main loop
    T_ = T.copy()
    for i in range(K):
        arestas = []
        medidas = []
        # Find edge whose removal maximizes WCSS
        for (u, v) in T_.edges():
            arestas.append((u, v))
            labels = np.zeros(n)
            T_.remove_edge(u, v)
            clusters = nx.connected_components(T_)
            code = 0
            arvores = []
            for c in clusters:  # c is a set
                indices = np.array(list(c))                
                labels[indices] = code
                code += 1
            ch = calinski_harabasz_score(dados, labels)
            medidas.append(ch)             
            T_.add_edge(u, v)
        best = np.array(medidas).argmax()
        edge_star = arestas[best]
        T_.remove_edge(*edge_star)
    return T_


# Label samples
def label_samples(T, rotulos):
    # Obtain the connected components from the tree
    n = len(rotulos)
    clusters = nx.connected_components(T)
    labels = np.zeros(n)
    code = 0
    for c in clusters:  # c is a set
        indices = np.array(list(c))
        labels[indices] = code
        code += 1
    return labels


# Plot the KNN graph
def plot_graph(G, target, layout='spring', pos=0):
	color_map = []
	for i in range(n):
		if target[i] == -1:
			color_map.append('black')
		elif target[i] == 0:
			color_map.append('blue')
		elif target[i] == 1:
			color_map.append('red')
		elif target[i] == 2:
			color_map.append('green')
		elif target[i] == 3:
			color_map.append('purple')
		elif target[i] == 4:
			color_map.append('orange')
		elif target[i] == 5:
			color_map.append('magenta')
		elif target[i] == 6:
			color_map.append('darkkhaki')
		elif target[i] == 7:
			color_map.append('brown')
		elif target[i] == 8:
			color_map.append('salmon')
		elif target[i] == 9:
			color_map.append('cyan')
		elif target[i] == 10:
			color_map.append('darkcyan')
	plt.figure(1)
	if np.isscalar(pos):
		if layout == 'spring':
			if n <= 400:
				pos = nx.spring_layout(G, iterations=1000)
			else:
				pos = nx.spring_layout(G, iterations=100)
		else:
			pos = nx.kamada_kawai_layout(G)
	if n < 1000:
		nx.draw_networkx(G, pos, node_size=25, node_color=color_map, with_labels=False, width=0.25, alpha=0.4)
	else:
		nx.draw_networkx(G, pos, node_size=12, node_color=color_map, with_labels=False, width=0.25, alpha=0.3)
	plt.show()
	return pos

def normalize_safe(arr, eps=1e-12):
    """
    Safely normalize an array to the interval [0, 1].

    This function avoids division by zero when all values are equal or nearly equal.
    In that degenerate case, it returns an array of ones so that the curvature
    factor does not collapse all edge weights to zero.

    Args:
        arr (np.ndarray): Input array.
        eps (float): Small tolerance to detect near-constant arrays.

    Returns:
        np.ndarray: Normalized array in [0, 1].
    """
    arr = np.asarray(arr, dtype=float)

    if not np.all(np.isfinite(arr)):
        raise ValueError("Input array contains NaN or Inf values.")

    min_val = np.min(arr)
    max_val = np.max(arr)
    denom = max_val - min_val

    if denom < eps:
        # All curvature values are equal or nearly equal.
        # Returning ones preserves the original Euclidean distances
        # under the current multiplicative weighting scheme.
        return np.ones_like(arr)
        #return np.zeros_like(arr)

    return (arr - min_val) / denom


import matplotlib.pyplot as plt
import numpy as np

def plot_reweighting_histograms(weights_before, weights_after, modulation_factors, gamma=3.0, bins=50):
    """
    Plot diagnostic histograms for curvature-aware edge reweighting.

    The first plot compares the distribution of edge weights before and after
    curvature reweighting.

    The second plot shows the distribution of the multiplicative modulation
    factors applied to the original Euclidean edge weights.
    """

    weights_before = np.asarray(weights_before, dtype=float)
    weights_after = np.asarray(weights_after, dtype=float)
    modulation_factors = np.asarray(modulation_factors, dtype=float)

    # Remove invalid values
    valid_weights = (
        np.isfinite(weights_before) &
        np.isfinite(weights_after) &
        (weights_before > 0) &
        (weights_after > 0)
    )

    wb = weights_before[valid_weights]
    wa = weights_after[valid_weights]

    valid_factors = np.isfinite(modulation_factors)
    mf = modulation_factors[valid_factors]

    # ---------------------------------------------------------
    # Histogram 1: edge weights before and after reweighting
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 5))

    plt.hist(
        wb,
        bins=bins,
        alpha=0.55,
        label='Before reweighting',
        color='steelblue',
        density=True
    )

    plt.hist(
        wa,
        bins=bins,
        alpha=0.55,
        label='After reweighting',
        color='darkorange',
        density=True
    )

    plt.xlabel('Edge weight')
    plt.ylabel('Density')
    plt.title('Edge weights before and after curvature reweighting')
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # Histogram 2: same comparison using log scale
    # Useful when edge weights are highly skewed
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 5))

    plt.hist(
        wb,
        bins=bins,
        alpha=0.55,
        label='Before reweighting',
        color='steelblue',
        density=True
    )

    plt.hist(
        wa,
        bins=bins,
        alpha=0.55,
        label='After reweighting',
        color='darkorange',
        density=True
    )

    plt.xscale('log')
    plt.xlabel('Edge weight - log scale')
    plt.ylabel('Density')
    plt.title('Edge weights before and after reweighting - log scale')
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # Histogram 3: multiplicative modulation factors
    # Expected range: [1, gamma]
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 5))

    plt.hist(
        mf,
        bins=bins,
        alpha=0.75,
        color='seagreen',
        density=True
    )

    plt.axvline(1.0, linestyle='--', color='black', label='No curvature effect')
    plt.axvline(gamma, linestyle='--', color='red', label=f'Max penalty = {gamma}x')

    plt.xlabel('Multiplicative factor')
    plt.ylabel('Density')
    plt.title('Curvature modulation factor distribution')
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()
    
def diagnose_raw_curvature(curvatures, eps=1e-12):
    curvatures = np.asarray(curvatures, dtype=float)
    abs_curvatures = np.abs(curvatures)

    print("\nRaw curvature statistics:")
    print(f"  finite: {np.all(np.isfinite(curvatures))}")
    print(f"  Mean: {np.mean(curvatures):.16e}")
    print(f"  Median: {np.median(curvatures):.16e}")
    print(f"  Std: {np.std(curvatures):.16e}")
    print(f"  Min: {np.min(curvatures):.16e}")
    print(f"  Max: {np.max(curvatures):.16e}")
    print(f"  Zeros: {np.sum(curvatures == 0)} / {len(curvatures)}")
    print(f"  Near zeros: {np.sum(np.isclose(curvatures, 0, atol=eps))} / {len(curvatures)}")
    print(f"  Negative: {np.sum(curvatures < 0)}")
    print(f"  Positive: {np.sum(curvatures > 0)}")
    print(f"  Unique values: {len(np.unique(curvatures))}")

    print("\nAbsolute raw curvature statistics:")
    print(f"  Mean: {np.mean(abs_curvatures):.16e}")
    print(f"  Median: {np.median(abs_curvatures):.16e}")
    print(f"  Std: {np.std(abs_curvatures):.16e}")
    print(f"  Min: {np.min(abs_curvatures):.16e}")
    print(f"  Max: {np.max(abs_curvatures):.16e}")
    print(f"  Range: {(np.max(abs_curvatures) - np.min(abs_curvatures)):.16e}")
    print(f"  Range < eps? {(np.max(abs_curvatures) - np.min(abs_curvatures)) < eps}")
    
import numpy as np
import pandas as pd

def diagnose_curvature_boundary_alignment(G, K, target):
    """
    Diagnostic only: checks whether curvature factors are actually larger
    on between-class edges than on within-class edges.
    """

    target = np.asarray(target)

    rows = []
    for u, v, d in G.edges(data=True):
        same_class = target[u] == target[v]
        #curvature_factor = K[u] + K[v]
        curvature_factor = abs(K[u] - K[v])

        rows.append({
            "u": u,
            "v": v,
            "weight": d["weight"],
            "K_u": K[u],
            "K_v": K[v],
            "curvature_factor": curvature_factor,
            "same_class": same_class
        })

    df = pd.DataFrame(rows)

    print("\nCurvature factor by edge type:")
    print(
        df.groupby("same_class")["curvature_factor"]
        .describe(percentiles=[0.25, 0.5, 0.75, 0.9])
    )

    intra = df[df["same_class"] == True]["curvature_factor"]
    inter = df[df["same_class"] == False]["curvature_factor"]

    print("\nSummary:")
    print(f"  Intra-class edges: {len(intra)}")
    print(f"  Inter-class edges: {len(inter)}")
    print(f"  Mean intra curvature factor: {intra.mean():.6f}")
    print(f"  Mean inter curvature factor: {inter.mean():.6f}")
    print(f"  Median intra curvature factor: {intra.median():.6f}")
    print(f"  Median inter curvature factor: {inter.median():.6f}")

    if inter.mean() > intra.mean():
        print("\nInterpretation: curvature tends to be higher on between-class edges.")
    else:
        print("\nInterpretation: curvature is not higher on between-class edges; it may be penalizing intra-cluster structure.")

    return df

def diagnose_mst_edges(T, K, target, name="MST"):
    target = np.asarray(target)

    intra = 0
    inter = 0
    curv_intra = []
    curv_inter = []

    for u, v in T.edges():
        #curvature_factor = K[u] + K[v]
        curvature_factor = abs(K[u] - K[v])

        if target[u] == target[v]:
            intra += 1
            curv_intra.append(curvature_factor)
        else:
            inter += 1
            curv_inter.append(curvature_factor)

    print(f"\n{name} edge composition:")
    print(f"  Intra-class edges: {intra}")
    print(f"  Inter-class edges: {inter}")
    print(f"  Inter-class proportion: {inter / (intra + inter):.2%}")

    if len(curv_intra) > 0:
        print(f"  Mean intra curvature factor: {np.mean(curv_intra):.6f}")
    if len(curv_inter) > 0:
        print(f"  Mean inter curvature factor: {np.mean(curv_inter):.6f}")

def diagnose_edge_weights_by_class(G, target, name="Graph"):
    target = np.asarray(target)

    intra_weights = []
    inter_weights = []

    for u, v, d in G.edges(data=True):
        if target[u] == target[v]:
            intra_weights.append(d["weight"])
        else:
            inter_weights.append(d["weight"])

    intra_weights = np.asarray(intra_weights)
    inter_weights = np.asarray(inter_weights)

    print(f"\n{name} edge weights by class:")
    print(f"  Intra edges: {len(intra_weights)}")
    print(f"  Inter edges: {len(inter_weights)}")

    if len(intra_weights) > 0:
        print(f"  Intra mean weight: {np.mean(intra_weights):.6f}")
        print(f"  Intra median weight: {np.median(intra_weights):.6f}")

    if len(inter_weights) > 0:
        print(f"  Inter mean weight: {np.mean(inter_weights):.6f}")
        print(f"  Inter median weight: {np.median(inter_weights):.6f}")

    if len(intra_weights) > 0 and len(inter_weights) > 0:
        print(f"  Inter/Intra mean ratio: {np.mean(inter_weights) / np.mean(intra_weights):.6f}")
        print(f"  Inter/Intra median ratio: {np.median(inter_weights) / np.median(intra_weights):.6f}")

def mst_clustering_divisive_CH_with_removed_edges(T, dados, rotulos):
    n = len(rotulos)
    c = len(np.unique(rotulos))
    K = c - 1

    T_ = T.copy()
    removed_edges = []

    for i in range(K):
        arestas = []
        medidas = []

        for (u, v) in T_.edges():
            arestas.append((u, v))

            labels = np.zeros(n)
            T_.remove_edge(u, v)

            clusters = nx.connected_components(T_)
            code = 0
            for comp in clusters:
                indices = np.array(list(comp))
                labels[indices] = code
                code += 1

            ch = calinski_harabasz_score(dados, labels)
            medidas.append(ch)

            T_.add_edge(u, v)

        best = np.array(medidas).argmax()
        edge_star = arestas[best]

        T_.remove_edge(*edge_star)
        removed_edges.append(edge_star)

    return T_, removed_edges

def diagnose_removed_edges(removed_edges, K, target, name="Removed edges"):
    target = np.asarray(target)

    intra = 0
    inter = 0
    factors = []

    for u, v in removed_edges:
        factor = abs(K[u] - K[v])
        factors.append(factor)

        if target[u] == target[v]:
            intra += 1
        else:
            inter += 1

    print(f"\n{name}:")
    print(f"  Removed intra-class edges: {intra}")
    print(f"  Removed inter-class edges: {inter}")
    print(f"  Removed inter-class proportion: {inter / len(removed_edges):.2%}")
    print(f"  Mean removed curvature factor: {np.mean(factors):.6f}")                
    
def diagnose_final_clusters(labels, target, name="Clustering"):
    labels = np.asarray(labels)
    target = np.asarray(target)

    print(f"\n{name} final cluster diagnosis:")

    unique_clusters = np.unique(labels)
    for cluster_id in unique_clusters:
        idx = np.where(labels == cluster_id)[0]
        cluster_targets = target[idx]

        values, counts = np.unique(cluster_targets, return_counts=True)
        majority_count = np.max(counts)
        purity = majority_count / len(idx)

        print(
            f"  Cluster {int(cluster_id)}: "
            f"size={len(idx)}, "
            f"classes={len(values)}, "
            f"purity={purity:.3f}, "
            f"majority_class={values[np.argmax(counts)]}"
        )
        
        
##############################################
############# Data loading
##############################################
#X = skdata.load_iris()
#X = skdata.load_wine()
X = skdata.load_digits()
#X = skdata.fetch_openml(name='mfeat-karhunen', version=1)
#X = skdata.fetch_openml(name='energy-efficiency', version=1) 
#X = skdata.fetch_openml(name='spectrometer', version=1)
#X = skdata.fetch_openml(name='car-evaluation', version=1)
#X = skdata.fetch_openml(name='thyroid-new', version=1)  
#X = skdata.fetch_openml(name='arrhythmia', version=1)   
#X = skdata.fetch_openml(name='Touch2', version=1)   
#X = skdata.fetch_openml(name='seeds', version=1)
#X = skdata.fetch_openml(name='Satellite', version=1)
#X = skdata.fetch_openml(name='Lung', version=1)
#X = skdata.fetch_openml(name='led24', version=1)
#X = skdata.fetch_openml(name='led7', version=1)
#X = skdata.fetch_openml(name='vowel', version=1)
#X = skdata.fetch_openml(name='soybean', version=1)
#X = skdata.fetch_openml(name='user-knowledge', version=1)
#X = skdata.fetch_openml(name='hayes-roth', version=1)  
#X = skdata.fetch_openml(name='steel-plates-fault', version=3)
#X = skdata.fetch_openml(name='MLL', version=1)
#X = skdata.fetch_openml(name='vote', version=1)     
#X = skdata.fetch_openml(name='zoo', version=1)  
#X = skdata.fetch_openml(name='GLI', version=1)
#X = skdata.fetch_openml(name='SRBCT', version=1)
#X = skdata.fetch_openml(name='AP_Uterus_Kidney', version=1)
#X = skdata.fetch_openml(name='AP_Ovary_Kidney', version=1)
#X = skdata.fetch_openml(name='AP_Omentum_Kidney', version=1)
#X = skdata.fetch_openml(name='AP_Ovary_Lung', version=1)
#X = skdata.fetch_openml(name='AP_Prostate_Ovary', version=1)
#X = skdata.fetch_openml(name='AP_Colon_Prostate', version=1)
#X = skdata.fetch_openml(name='satimage', version=1)
#X = skdata.fetch_openml(name='pendigits', version=1)
#X = skdata.fetch_openml(name='letter', version=1)
#X = skdata.fetch_openml(name='page-blocks', version=1)

dados = X['data']
target = X['target']  

if 'details' in X.keys():
	if X['details']['name'] == 'satimage':
 		dados, _, target, _ = train_test_split(dados, target, train_size=0.5, random_state=42) 		
	elif X['details']['name'] == 'pendigits':
 		dados, _, target, _ = train_test_split(dados, target, train_size=0.5, random_state=42)
	elif X['details']['name'] == 'letter':
 		dados, _, target, _ = train_test_split(dados, target, train_size=0.25, random_state=42) 		

n = dados.shape[0]
m = dados.shape[1]
c = len(np.unique(target))
#k = round(np.log2(n))

#separete k in two, for the graph and for the curvature
#controls the sparsity/locality of the kNN graph
k_graph = max(2, round(np.log2(n)))
k_graph = min(k_graph, n - 1)

#controls the stability of the local curvature estimate
#for high dimensions
if m > 50:
    local_dim = min(25, m, n - 3)
else:
    local_dim = min(m, n - 3)
k_curvature = max(k_graph, local_dim + 2)
k_curvature = min(k_curvature, n - 1)


print('N = ', n)
print('M = ', m)
print('C = ', c)
#print('K = ', k)
print('k_graph = ', k_graph)
print('k_curvature = ', k_curvature)
print()


# Sparse matrix (for some high dimensional datasets)
if type(dados) == scipy.sparse._csr.csr_matrix:
    dados = dados.todense()
    dados = np.asarray(dados)
else:
	# Treat categorical features
	if not isinstance(dados, np.ndarray):
		cat_cols = dados.select_dtypes(['category']).columns
		dados[cat_cols] = dados[cat_cols].apply(lambda x: x.cat.codes)
		dados = dados.to_numpy()
le = LabelEncoder()
le.fit(target)
target = le.transform(target)

# Remove nan's
dados = np.nan_to_num(dados)

# Data standardization (to deal with variables having different units/scales)
dados = preprocessing.scale(dados)
# Computes the local curvatures
curvatures = Curvature_Estimation(dados, k_curvature)
# curvatures = Mean_Curvatures(
#     dados,
#     k=k_curvature,
#     mode="auto",
#     n_jobs=-1
# )



diagnose_raw_curvature(curvatures)



#commented for testing normalize_safe
# # Normalize the curvatures
# K = normalize(curvatures)

# Gaussian curvature sign interpretation:
#
# K > 0  -> elliptic / sphere-like region, where the principal curvatures
#           have the same sign.
# K = 0  -> flat, cylindrical, or locally degenerate region.
# K < 0  -> hyperbolic / saddle-like region, where the principal curvatures
#           have opposite signs.
#
# The sign of Gaussian curvature describes the local geometric type,
# whereas the magnitude |K| describes how strongly curved the region is.
#
# Examples:
# K = -100  -> negative curvature with large magnitude
# K = -0.01 -> negative curvature with small magnitude
# K =  0.01 -> positive curvature with small magnitude
# K =  100  -> positive curvature with large magnitude
#
# Since the proposed edge reweighting aims to penalize highly curved regions
# regardless of whether the local curvature is positive or negative, we use
# the curvature magnitude before normalization.
#K = normalize_safe(np.abs(curvatures))
K = normalize_safe(curvatures)

# Build the KNN graph
kNN = build_KNN_Graph(dados, k_graph)
# Save a copy of the original k-NN graph
G = kNN.copy()

# Diagnostic before reweighting
diagnose_edge_weights_by_class(kNN, target, name="Before reweighting")

# Diagnostic: curvature factor alignment before reweighting
df_edges = diagnose_curvature_boundary_alignment(G, K, target)

# Compute the regular Euclidean MST
T_mst = nx.minimum_spanning_tree(G)

# Create the k-graph
# Weight the edges with the sum of the curvatures of the end vertices
#for u, v, d in G.edges(data=True):
#	d['weight'] *= (K[u] + K[v])

# Curvature-aware edge reweighting
#
# The original Euclidean edge weight is preserved as the base distance.
# The curvature term is used as a multiplicative modulation factor, rather
# than as a replacement for the Euclidean distance.
#
# Let d_ij be the Euclidean distance between samples i and j, and let K_i
# and K_j be the normalized curvature magnitudes associated with the two
# endpoints. The curvature-aware edge weight is defined as:
#
#     w_ij = d_ij * (1 + alpha * (K_i + K_j))
#
# The additive constant 1 ensures that the Euclidean distance is never
# collapsed to zero when the curvature term is zero. Therefore, even edges
# connecting locally flat or low-curvature points preserve their original
# Euclidean contribution.
#
# The parameter alpha controls the strength of the curvature modulation:
#
#     alpha = 0   -> purely Euclidean weighting
#     alpha = 1   -> default curvature-aware weighting
#     alpha > 1   -> stronger curvature penalization
#     0 < alpha < 1 -> weaker curvature penalization
#
# Since K is normalized to [0, 1], using alpha = 1 gives a bounded and
# interpretable weighting factor in the interval [1, 3], because
# K_i + K_j ranges from 0 to 2.
#
# This formulation improves numerical stability and prevents zero-weight
# edges caused only by curvature normalization, while still penalizing
# edges incident to highly curved regions.

#cálculo linear, quase sem efeito -> alterado para exponencial
# alpha = 1.0
# for u, v, d in G.edges(data=True):
#     curvature_factor = K[u] + K[v]
#     d['weight'] *= (1.0 + alpha * curvature_factor)

# # # #talvez introduzir alpha com base na proporção das curvaturas, assim
# # # #
# # # # Pega todas as distâncias originais
# # # distancias_originais = [d['weight'] for u, v, d in G.edges(data=True)]
# # # media_dist = np.mean(distancias_originais)

# # # # Calcula a média da soma das curvaturas
# # # curv_sums = [K[u] + K[v] for u, v, d in G.edges(data=True)]
# # # media_curv = np.mean(curv_sums)

# # # # Alpha é calibrado para que a curvatura tenha impacto proporcional à distância
# # # if media_curv > 0:
# # #     alpha = media_dist / media_curv
# # # else:
# # #     alpha = 1.0
########################


#diag results
weights_before = []
weights_after = []
modulation_factors = []
curvature_factors = []

#alta curvatura, penaliza 
gamma = 2.0  # maximum curvature penalty: at most gamma the Euclidean distance

#expnential
#alpha = np.log(gamma) / 2.0 # avoid uncontroled penalties
alpha = np.log(gamma) # avoid uncontroled penalties

#linear
#alpha = (gamma - 1.0) / 2.0

for u, v, d in G.edges(data=True):
    original_weight = d['weight']
    #curvature_factor = K[u] + K[v]
    
    #edge based
    #penalizando diferença de curvatura entre os dois vértices da aresta
    curvature_factor = abs(K[u] - K[v])
    
    # Exponential
    modulation_factor = np.exp(alpha * curvature_factor)
    
    # Linear
    #modulation_factor = 1.0 + alpha * curvature_factor
    
    d['weight'] = original_weight * modulation_factor
    
    #for diagnosis
    weights_before.append(original_weight)
    weights_after.append(d['weight'])
    curvature_factors.append(curvature_factor)
    modulation_factors.append(modulation_factor)

weights_before = np.array(weights_before)
weights_after = np.array(weights_after)
curvature_factors = np.array(curvature_factors)
modulation_factors = np.array(modulation_factors)
# Curvature diagnostics
print("Curvature statistics:")
print(f"  Mean: {np.mean(K):.6f}")
print(f"  Median: {np.median(K):.6f}")
print(f"  Std: {np.std(K):.6f}")
print(f"  Min: {np.min(K):.6e}, Max: {np.max(K):.6e}")
print(f"  Proportion < 1e-3: {np.mean(K < 1e-3):.2%}")
print(f"  Proportion < 1e-6: {np.mean(K < 1e-6):.2%}")

# Curvature factor diagnostics
print("\nCurvature factor:")
print(f"  Mean: {np.mean(curvature_factors):.6f}")
print(f"  Median: {np.median(curvature_factors):.6f}")
print(f"  Std: {np.std(curvature_factors):.6f}")
print(f"  Min: {np.min(curvature_factors):.6e}, Max: {np.max(curvature_factors):.6e}")

# Exponential modulation diagnostics
print("\nExponential modulation factor:")
print(f"  Expected range: [1.000000, {gamma:.6f}]")
print(f"  Mean: {np.mean(modulation_factors):.6f}")
print(f"  Median: {np.median(modulation_factors):.6f}")
print(f"  Std: {np.std(modulation_factors):.6f}")
print(f"  Min: {np.min(modulation_factors):.6e}, Max: {np.max(modulation_factors):.6e}")
print(f"  Proportion near 1: {np.mean(np.isclose(modulation_factors, 1.0)):.2%}")

# Edge weight diagnostics
print("\nEdge weights before reweighting:")
print(f"  Mean: {np.mean(weights_before):.6f}")
print(f"  Median: {np.median(weights_before):.6f}")
print(f"  Min: {np.min(weights_before):.6e}, Max: {np.max(weights_before):.6e}")
print(f"  Proportion < 1e-6: {np.mean(weights_before < 1e-6):.2%}")

print("\nEdge weights after reweighting:")
print(f"  Mean: {np.mean(weights_after):.6f}")
print(f"  Median: {np.median(weights_after):.6f}")
print(f"  Min: {np.min(weights_after):.6e}, Max: {np.max(weights_after):.6e}")
print(f"  Proportion < 1e-6: {np.mean(weights_after < 1e-6):.2%}")

# Ratio diagnostics
valid = weights_before > 1e-12
ratios = weights_after[valid] / weights_before[valid]

print("\nWeight amplification ratio:")
print(f"  Mean: {np.mean(ratios):.6f}")
print(f"  Median: {np.median(ratios):.6f}")
print(f"  Min: {np.min(ratios):.6e}, Max: {np.max(ratios):.6e}")

plot_reweighting_histograms(
    weights_before=weights_before,
    weights_after=weights_after,
    modulation_factors=modulation_factors,
    gamma=gamma,
    bins=50
)

# Diagnostic after reweighting
diagnose_edge_weights_by_class(G, target, name="After reweighting")

# Compute the MST (minimum curvature tree)
T_min = nx.minimum_spanning_tree(G)


#
# diagnosis

# MST diagnostics
diagnose_mst_edges(T_mst, K, target, name="Euclidean MST")
diagnose_mst_edges(T_min, K, target, name="Curvature-weighted MST")

def edge_set(T):
    return {tuple(sorted((u, v))) for u, v in T.edges()}

edges_before = edge_set(T_mst)
edges_after = edge_set(T_min)

common_edges = edges_before.intersection(edges_after)
changed_edges = edges_before.symmetric_difference(edges_after)

print("\nMST structure comparison:")
print(f"  Edges in Euclidean MST: {len(edges_before)}")
print(f"  Edges in curvature MST: {len(edges_after)}")
print(f"  Common edges: {len(common_edges)}")
print(f"  Different edges: {len(changed_edges)}")
print(f"  Percentage changed: {100 * (1 - len(common_edges) / len(edges_before)):.2f}%")
#
#

# MST-based clustering
t = mst_clustering_divisive_CH(T_mst, dados, target)
labels = label_samples(t, target)

print('Euclidean distance MST-based indices')
print('---------------------------------------')
print('Adjusted Rand index: %f' %adjusted_rand_score(target, labels))
print('Adjusted mutual info score: %f' %adjusted_mutual_info_score(target, labels))
print('Fowlkes Mallows index: %f' %fowlkes_mallows_score(target, labels))
print('V-measure: %f' %v_measure_score(target, labels))
print()

# k-MST
t = mst_clustering_divisive_CH(T_min, dados, target)
labels = label_samples(t, target)

print('Minimum Information Tree based indices')
print('---------------------------------------')
print('Adjusted Rand index: %f' %adjusted_rand_score(target, labels))
print('Adjusted mutual info score: %f' %adjusted_mutual_info_score(target, labels))
print('Fowlkes Mallows index: %f' %fowlkes_mallows_score(target, labels))
print('V-measure: %f' %v_measure_score(target, labels))
print()

# ---------------------------------------------------------
# MST-based clustering with removed-edge diagnosis
# ---------------------------------------------------------

# Euclidean MST clustering
t_euclidean, removed_euclidean = mst_clustering_divisive_CH_with_removed_edges(
    T_mst,
    dados,
    target
)
labels_euclidean = label_samples(t_euclidean, target)

# Curvature-weighted MST clustering
t_curvature, removed_curvature = mst_clustering_divisive_CH_with_removed_edges(
    T_min,
    dados,
    target
)
labels_curvature = label_samples(t_curvature, target)

diagnose_final_clusters(labels_euclidean, target, name="Euclidean MST")
diagnose_final_clusters(labels_curvature, target, name="Curvature-weighted MST")


# Diagnose which edges were removed during the CH-based divisive cut
diagnose_removed_edges(
    removed_euclidean,
    K,
    target,
    name="Euclidean MST removed edges"
)

diagnose_removed_edges(
    removed_curvature,
    K,
    target,
    name="Curvature-weighted MST removed edges"
)

# Compare final clusterings
print("\nFinal clustering comparison:")
print(f"  Same final labels? {np.array_equal(labels_euclidean, labels_curvature)}")
print(
    f"  ARI between Euclidean and curvature clusterings: "
    f"{adjusted_rand_score(labels_euclidean, labels_curvature):.6f}"
)

# Euclidean MST metrics
print()
print('Euclidean distance MST-based indices')
print('---------------------------------------')
print('Adjusted Rand index: %f' % adjusted_rand_score(target, labels_euclidean))
print('Adjusted mutual info score: %f' % adjusted_mutual_info_score(target, labels_euclidean))
print('Fowlkes Mallows index: %f' % fowlkes_mallows_score(target, labels_euclidean))
print('V-measure: %f' % v_measure_score(target, labels_euclidean))
print()

# Curvature-weighted MST metrics
print('Minimum Information Tree based indices')
print('---------------------------------------')
print('Adjusted Rand index: %f' % adjusted_rand_score(target, labels_curvature))
print('Adjusted mutual info score: %f' % adjusted_mutual_info_score(target, labels_curvature))
print('Fowlkes Mallows index: %f' % fowlkes_mallows_score(target, labels_curvature))
print('V-measure: %f' % v_measure_score(target, labels_curvature))
print()

# Plot tree
#plot_graph(T_mst, target, layout='kawai')