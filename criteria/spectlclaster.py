import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns

def spectral_split(W_t, seats, mode='fiedler', merge_to_2=True):
    """
    k=1 or 2 spectral clustering with group splitting.
    mode: 'fiedler'(k=1,2群), 'low2'(k=2,最大4群→2群マージ可)
    """
    D = np.diag(np.sum(W_t,1)); L = D - W_t
    evals, evecs = np.linalg.eigh(L)  # Sorted
    
    if mode == 'fiedler':
        k = 1
    elif mode == 'low2':
        k = 2
    else:
        raise ValueError("mode: 'fiedler' or 'low2'")
    
    embedding = evecs[:,1:1+k].real  # Low-order
    
    # Cluster
    n_clusters = min(2*k, 5)  # Conservative
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    clusters = kmeans.fit_predict(embedding)
    
    if merge_to_2:
        # High/Low by cluster center distance or primary component
        clusters = (embedding[:,0] > np.median(embedding[:,0])).astype(int)
    
    return clusters, embedding, evals[1:1+k], k

# 使用例 (GAT出力から)
seats = np.array([[0,0],[1,0],[0,1],[1,1],[.5,.5]])
W_t = np.random.rand(5,5)*0.5; W_t = (W_t + W_t.T)/2  # Replace with GAT

# k=1: 高低2群
clusters1, emb1, evals1, k1 = spectral_split(W_t, seats, mode='fiedler')
print('k=1 (Fiedler):', clusters1, 'High:', np.where(clusters1==1)[0])

# k=2: 詳細分割
clusters2, emb2, evals2, k2 = spectral_split(W_t, seats, mode='low2')
print('k=2 (Low2):', clusters2, 'High:', np.where(clusters2==1)[0])

# 可視化 (コピー実行)
"""
plt.figure(figsize=(12,4))
for i, (clusters, title) in enumerate([(clusters1,'k=1 High/Low'), (clusters2,'k=2 Detailed')]):
    plt.subplot(1,2,i+1)
    colors = plt.cm.RdYlBu(np.array(clusters))
    plt.scatter(seats[:,0],seats[:,1],c=colors,s=200)
    for j in range(5): plt.annotate(j,seats[j])
    plt.title(title); plt.grid(True)
plt.tight_layout(); plt.savefig('k1_k2_compare.png'); plt.show()
"""


def analyze_eigenvalues_csv(csv_path='eigenvalues.csv', n_clusters=3, out_prefix='eigen'):
    """Load eigenvalues CSV, cluster timesteps, and produce visualizations.

    Outputs saved with `out_prefix`:
      - {out_prefix}_pca.png : PCA scatter of eigenvalue vectors colored by cluster
      - {out_prefix}_timeline.png : cluster assignment over time
      - {out_prefix}_transitions.png : directed graph of cluster transitions
      - {out_prefix}_labels.csv : timestep,cluster
    """
    # Load CSV (assumes header)
    data = np.loadtxt(csv_path, delimiter=',', skiprows=1)
    # data shape: (T, m) where m = number of eigenvalues saved

    T, m = data.shape

    # Cluster in eigenvalue space
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
    labels = kmeans.fit_predict(data)

    # Save labels
    labels_out = np.column_stack((np.arange(1, T+1), labels))
    np.savetxt(f'{out_prefix}_labels.csv', labels_out, delimiter=',', header='t,cluster', comments='', fmt='%d')

    # PCA for visualization
    pca = PCA(n_components=2)
    proj = pca.fit_transform(data)

    plt.figure(figsize=(6,5))
    palette = sns.color_palette('tab10', n_colors=n_clusters)
    for k in range(n_clusters):
        idx = labels == k
        plt.scatter(proj[idx,0], proj[idx,1], s=20, color=palette[k], label=f'cluster {k}')
    plt.legend(); plt.title('Eigenvalues PCA colored by cluster')
    plt.xlabel('PC1'); plt.ylabel('PC2')
    plt.tight_layout(); plt.savefig(f'{out_prefix}_pca.png'); plt.close()

    # Timeline of cluster assignments
    plt.figure(figsize=(10,2))
    plt.scatter(np.arange(1, T+1), labels, c=[palette[l] for l in labels], s=10)
    plt.yticks(range(n_clusters)); plt.ylim(-0.5, n_clusters-0.5)
    plt.xlabel('timestep'); plt.ylabel('cluster'); plt.title('Cluster assignment over time')
    plt.tight_layout(); plt.savefig(f'{out_prefix}_timeline.png'); plt.close()

    # Transition graph between clusters
    trans = np.zeros((n_clusters, n_clusters), dtype=int)
    for i in range(T-1):
        trans[labels[i], labels[i+1]] += 1

    G = nx.DiGraph()
    for i in range(n_clusters):
        G.add_node(i)
    for i in range(n_clusters):
        for j in range(n_clusters):
            if trans[i,j] > 0:
                G.add_edge(i, j, weight=trans[i,j])

    plt.figure(figsize=(6,6))
    pos = nx.circular_layout(G)
    widths = [G[u][v]['weight'] for u,v in G.edges()]
    nx.draw_networkx_nodes(G, pos, node_size=800, node_color=palette)
    nx.draw_networkx_labels(G, pos)
    nx.draw_networkx_edges(G, pos, arrowstyle='->', arrowsize=15, width=[max(0.5, w/2) for w in widths])
    edge_labels = {(u,v): G[u][v]['weight'] for u,v in G.edges()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
    plt.title('Cluster transition graph (counts)')
    plt.axis('off'); plt.tight_layout(); plt.savefig(f'{out_prefix}_transitions.png'); plt.close()

    return {'labels': labels, 'proj': proj, 'transitions': trans}


if __name__ == '__main__':
    try:
        res = analyze_eigenvalues_csv(csv_path='eigenvalues.csv', n_clusters=3, out_prefix='eigen')
        print('Saved visualizations and labels to prefix `eigen_`')
    except Exception as e:
        print('analyze_eigenvalues_csv error:', e)
