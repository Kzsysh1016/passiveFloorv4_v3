# analyze_viz_sim.py
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
from itertools import combinations
from scipy.stats import entropy
import networkx as nx

def load_npz(path):
    d = np.load(path)
    pred = d["pred_history"]        # shape (T, N, N)
    node_scores = d["node_score_history"]  # shape (T, N)
    ts = d["ts_history"]            # shape (T,)
    node_order = d.get("node_order", None)
    return pred, node_scores, ts, node_order

def plot_avg_adj(pred, outdir):
    """Plot mean adjacency matrix over time."""
    meanA = pred.mean(axis=0)
    plt.figure(figsize=(5,5))
    im = plt.imshow(meanA, origin='lower', cmap='viridis', vmin=0, vmax=meanA.max())
    plt.title("Mean pred_adj over time")
    plt.xlabel("j")
    plt.ylabel("i")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    p = os.path.join(outdir, "mean_adj.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"Saved {p}")

def edge_time_matrix(pred, outdir, triangular=True):
    """
    Convert (T,N,N) -> (T, E) where E = N*(N-1)/2 (upper triangular edges).
    Plot as heatmap (edge index on y, time on x).
    Returns edges indices list [(i,j), ...]
    """
    T,N,_ = pred.shape
    iu = np.triu_indices(N, k=1)
    E = len(iu[0])
    A_edges = pred[:, iu[0], iu[1]]  # (T,E)
    # plot heatmap transposed: edges x time
    plt.figure(figsize=(10, max(2, E/10)))
    im = plt.imshow(A_edges.T, aspect='auto', origin='lower', cmap='viridis')
    plt.title("Edge-time heatmap (edges on y, time on x)")
    plt.xlabel("time (frame)")
    plt.ylabel("edge index (i<j)")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    p = os.path.join(outdir, "edge_time_heatmap.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"Saved {p}")
    edges = list(zip(iu[0], iu[1]))
    return A_edges, edges

def plot_node_scores(node_scores, ts, outdir):
    T,N = node_scores.shape
    plt.figure(figsize=(10,4))
    for i in range(N):
        plt.plot(node_scores[:, i], label=f"node{i}", linewidth=1)
    plt.title("Node scores over time")
    plt.xlabel("frame")
    plt.ylabel("node_score (sum of adj row)")
    plt.legend(fontsize='small', ncol=2)
    p = os.path.join(outdir, "node_scores_timeseries.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"Saved {p}")

def plot_topk_edges(A_edges, edges, k, outdir):
    """
    A_edges: (T,E) edge time series
    edges: list of (i,j)
    """
    mean_strength = A_edges.mean(axis=0)  # (E,)
    idx = np.argsort(mean_strength)[::-1]
    topk = idx[:k]
    plt.figure(figsize=(10, 2.5*k))
    for rank, eidx in enumerate(topk):
        plt.subplot(k, 1, rank+1)
        plt.plot(A_edges[:, eidx])
        i,j = edges[eidx]
        plt.title(f"Edge ({i},{j}) mean={mean_strength[eidx]:.3f}")
        plt.ylim(0, max(1.0, A_edges[:, eidx].max()*1.1))
    plt.tight_layout()
    p = os.path.join(outdir, f"top{ k }_edges_timeseries.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"Saved {p}")

def compute_entropy_time(node_scores, outdir):
    """
    For each time frame, normalize node_scores to probabilities and compute entropy.
    """
    T,N = node_scores.shape
    ent = np.zeros(T)
    for t in range(T):
        s = node_scores[t]
        # ensure non-negative
        s = np.clip(s, 0, None)
        if s.sum() <= 0:
            ent[t] = 0.0
        else:
            p = s / (s.sum() + 1e-12)
            ent[t] = entropy(p, base=2)  # bits
    plt.figure(figsize=(8,3))
    plt.plot(ent)
    plt.title("Entropy of node score distribution over time")
    plt.xlabel("frame")
    plt.ylabel("Entropy (bits)")
    p = os.path.join(outdir, "node_entropy.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"Saved {p}")
    return ent

def cluster_count_over_time(pred, threshold=0.1):
    """
    For each frame, threshold adjacency and compute number of connected components (excluding isolated nodes).
    Returns array length T.
    """
    T,N,_ = pred.shape
    comps = np.zeros(T, dtype=int)
    for t in range(T):
        A = pred[t]
        G = nx.Graph()
        G.add_nodes_from(range(N))
        for i in range(N):
            for j in range(i+1, N):
                if A[i,j] > threshold:
                    G.add_edge(i,j)
        # count connected components that have at least 2 nodes (actual groups)
        comps[t] = sum(1 for comp in nx.connected_components(G) if len(comp)>=2)
    return comps

def plot_cluster_count(comps, outdir):
    plt.figure(figsize=(8,3))
    plt.plot(comps)
    plt.title("Connected-group count over time (thresholded adjacency)")
    plt.xlabel("frame")
    plt.ylabel("num groups (size>=2)")
    p = os.path.join(outdir, "cluster_count.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"Saved {p}")
    
def plot_node_scores(node_scores, ts, outdir):
    T, N = node_scores.shape
    
    # N個のノードに対してサブプロットを作成
    fig, axes = plt.subplots(N, 1, figsize=(10, 2*N), sharex=True)
    
    # Nが1の場合、axesをリストに変換
    if N == 1:
        axes = [axes]
    
    for i in range(N):
        axes[i].plot(node_scores[:, i], linewidth=1, color=f'C{i}')
        axes[i].set_ylabel(f"Node {i}\nscore", fontsize=10)
        axes[i].grid(True, alpha=0.3)
        axes[i].set_xlim(0, T-1)
    
    # 最後のサブプロットにのみx軸ラベルを表示
    axes[-1].set_xlabel("Frame", fontsize=10)
    
    # タイトルは全体の上部に
    fig.suptitle("Node scores over time (per node)", fontsize=12, y=0.995)
    
    plt.tight_layout()
    p = os.path.join(outdir, "node_scores_timeseries.png")
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {p}")


def main(path, outdir, topk=5):
    os.makedirs(outdir, exist_ok=True)
    pred, node_scores, ts, node_order = load_npz(path)
    T,N,_ = pred.shape
    print(f"Loaded pred history shape: {pred.shape}, node_scores: {node_scores.shape}, frames: {len(ts)}")

    plot_avg_adj(pred, outdir)
    A_edges, edges = edge_time_matrix(pred, outdir)
    plot_node_scores(node_scores, ts, outdir)
    plot_topk_edges(A_edges, edges, min(topk, A_edges.shape[1]), outdir)
    ent = compute_entropy_time(node_scores, outdir)
    comps = cluster_count_over_time(pred, threshold=0.05)
    plot_cluster_count(comps, outdir)

    # save a CSV of entropy + cluster count
    import csv
    fout = os.path.join(outdir, "summary_metrics.csv")
    with open(fout, "w", newline="") as csvf:
        writer = csv.writer(csvf)
        writer.writerow(["frame", "timestamp", "entropy_bits", "cluster_count"])
        for i in range(len(ts)):
            writer.writerow([i, float(ts[i]) if i < len(ts) else "", float(ent[i]) if i < len(ent) else "", int(comps[i]) if i < len(comps) else ""])
    print(f"Saved metrics CSV: {fout}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("npz_path", help="path to viz_sim.npz")
    parser.add_argument("--outdir", default="viz_analysis", help="output directory for plots")
    parser.add_argument("--topk", type=int, default=5, help="top-K edges to plot")
    args = parser.parse_args()
    main(args.npz_path, args.outdir, topk=args.topk)

