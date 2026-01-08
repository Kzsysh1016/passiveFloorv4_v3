import numpy as np

def rank_avg(z_raw, normalize=True):
    """Excel RANK.AVG: average rank for ties, 0-based, optional [0,1] normalize."""
    N = len(z_raw)
    sorted_idx = np.argsort(z_raw)
    ranks = np.empty(N)
    prev_val, rank_val, count_ties = None, -1, 0
    for i in range(N):
        if z_raw[sorted_idx[i]] != prev_val:
            rank_val += count_ties + 1
            count_ties = 0
        count_ties += 1
        ranks[sorted_idx[i]] = rank_val + (count_ties - 1) / 2
        prev_val = z_raw[sorted_idx[i]]
    if normalize:
        ranks /= (N - 1.0)
    return ranks

def plane_gradient(scores_raw, use_rank=True, seats=None):
    """Plane fit scores ≈ a*x + b*y + c, return grad(a,b), params, final_scores.

    `seats` is optional; if not provided, nodes are placed evenly on the unit
    circle (N points) so the function no longer depends on external seats.
    """
    N = len(scores_raw)
    if seats is None or seats.shape[0] != N:
        theta = np.linspace(0, 2 * np.pi, N, endpoint=False)
        seats = np.column_stack((np.cos(theta), np.sin(theta)))
    final_scores = rank_avg(scores_raw) if use_rank else scores_raw
    X = np.c_[seats, np.ones(N)]  # Design matrix
    params, *_ = np.linalg.lstsq(X, final_scores, rcond=None)
    return params[:2], params, final_scores  # gradient, [a,b,c], scores_used

def analyze_pred_adj_plane(npz_path='results\\results_hype2_hanka.npz', interval=None, use_rank=True, output_csv=None):
    """Load `pred_adj` and apply `plane_gradient` per timestep.

    - `seats` dependency removed; positions are generated internally when needed.
    - If `interval` is None, analyze all timesteps and return a list of
      dicts with keys `t`, `grad`, `params`, `scores`.
    - If `interval` is an int (1-based), analyze that single timestep.
    """
    data = np.load(npz_path, allow_pickle=True)
    if 'pred_adj' not in data:
        raise KeyError(f"'pred_adj' not found in {npz_path}")
    pred_adj = data['pred_adj']
    if pred_adj.ndim != 3:
        raise ValueError("pred_adj must be a 3D array with shape (T, N, N)")

    T, N, _ = pred_adj.shape

    results = []
    if interval is None:
        for t in range(T):
            adj = (pred_adj[t] + pred_adj[t].T) / 2.0
            z_raw = np.sum(adj, axis=1)
            grad, params, scores = plane_gradient(z_raw, use_rank=use_rank)
            results.append({'t': t+1, 'grad': grad, 'params': params, 'scores': scores})
    else:
        idx = int(interval) - 1
        if idx < 0 or idx >= T:
            raise IndexError("interval out of range for pred_adj")
        adj = (pred_adj[idx] + pred_adj[idx].T) / 2.0
        z_raw = np.sum(adj, axis=1)
        grad, params, scores = plane_gradient(z_raw, use_rank=use_rank)
        results.append({'t': idx+1, 'grad': grad, 'params': params, 'scores': scores})

    # Optionally save summary CSV: columns t,a,b,c
    if output_csv is not None:
        rows = []
        for r in results:
            a, b = float(r['params'][0]), float(r['params'][1])
            c = float(r['params'][2]) if len(r['params']) > 2 else 0.0
            rows.append([r['t'], a, b, c])
        hdr = 't,a,b,c'
        np.savetxt(output_csv, np.array(rows), delimiter=',', header=hdr, comments='')

    return results



if __name__ == '__main__':
    # Example usage: load seats and analyze all timesteps
    #seats = np.array([[0.,0.], [1.,0.], [0.,1.], [1.,1.], [.5,.5]])
    try:
        res = analyze_pred_adj_plane(npz_path='results\\results_hype2_hanka.npz', interval=None, use_rank=True, output_csv='plane_fit_params.csv')
        for r in res[:5]:
            print(f"t={r['t']}, grad=({r['grad'][0]:.3f}, {r['grad'][1]:.3f}), params={r['params']}")
    except Exception as e:
        print('analyze_pred_adj_plane error:', e)
