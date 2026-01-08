import numpy as np
from scipy.linalg import eigh

def graph_spectral_analysis(W_all, force_degree_diag=None):  # W_all: (T, N, N)
    """Dirichlet energy & Laplacian eigenvalues over time.

    If `force_degree_diag` is provided (a scalar), the degree matrix D is set
    to a diagonal matrix with that scalar on the diagonal (useful for the
    complete-graph-with-degree-4 case).
    """
    T = W_all.shape[0]
    N = W_all.shape[1]
    results = []
    for t in range(T):
        W_t = (W_all[t] + W_all[t].T) / 2  # Symmetrize if needed
        if force_degree_diag is None:
            D = np.diag(np.sum(W_t, axis=1))
        else:
            D = np.diag(np.full(N, force_degree_diag))
        L = D - W_t

        eigenvalues, _ = eigh(L)  # Sorted eigenvalues

        z_raw = np.sum(W_t, axis=1)
        ranks = np.argsort(np.argsort(z_raw))
        z_norm = ranks / (N - 1.0)

        dirichlet_energy = z_norm @ L @ z_norm

        results.append({
            't': t,
            'eigenvalues': eigenvalues,
            'dirichlet_energy': dirichlet_energy,
            'z_norm': z_norm
        })
    return results


def analyze_pred_adj(npz_path='results\\results_hype2_hanka.npz', interval=None, force_degree_diag=4):
    """Load `pred_adj` from `npz_path` and analyze either a single interval
    or the entire time series.

    - If `interval` is None, analyze all timesteps in `pred_adj` and return a
      list of results (one per timestep).
    - If `interval` is an int (1-based), analyze that single timestep.

    `force_degree_diag` when set (e.g. 4) forces the degree matrix diagonal
    entries to that value as requested (complete graph with diagonal=4).
    """
    data = np.load(npz_path, allow_pickle=True)
    if 'pred_adj' not in data:
        raise KeyError(f"'pred_adj' not found in {npz_path}")
    pred_adj = data['pred_adj']  # expected shape (T, N, N)

    if pred_adj.ndim != 3:
        raise ValueError("pred_adj must be a 3D array with shape (T, N, N)")

    if interval is None:
        # Symmetrize every timestep and analyze full series
        W_all = (pred_adj + pred_adj.transpose(0, 2, 1)) / 2.0
        results = graph_spectral_analysis(W_all, force_degree_diag=force_degree_diag)
        return results
    else:
        # single 1-based interval
        idx = int(interval) - 1
        if idx < 0 or idx >= pred_adj.shape[0]:
            raise IndexError("interval out of range for pred_adj")
        adj = pred_adj[idx]
        adj = (adj + adj.T) / 2
        W_all = np.expand_dims(adj, axis=0)
        results = graph_spectral_analysis(W_all, force_degree_diag=force_degree_diag)
        return results

# Usage example
N, T = 5, 100
results = analyze_pred_adj()

# Export
eigenvalues_all = np.array([r['eigenvalues'] for r in results])
dirichlet_all = np.array([r['dirichlet_energy'] for r in results])
np.savetxt('eigenvalues.csv', eigenvalues_all, delimiter=',', header='lambda0,lambda1,lambda2,lambda3,lambda4')
np.savetxt('dirichlet_energy.csv', dirichlet_all, delimiter=',', header='Dirichlet_t')
