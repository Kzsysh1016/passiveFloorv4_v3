import numpy as np
import torch

def compute_comprehensive_participation_score(
    pred_adj: np.ndarray,
    participation_targets: torch.Tensor = None,
    alpha: float = 0.6,
    beta: float = 0.3,
    gamma: float = 0.1,
) -> dict:
    """
    総合的な参与度スコア計算（window単位）
    
    pred_adjの絶対量と偏差を統合した単一スコアを出力
    
    Args:
        pred_adj: (T, P, P) 予測隣接行列（絶対量）
        participation_targets: (T, P) or (B, P) 参与度ターゲット（オプション）
        alpha: 累積参与度の重み（推奨 0.6）
        beta: ピーク性（偏差）の重み（推奨 0.3）
        gamma: マージン（競争性）の重み（推奨 0.1）
    
    Returns:
        dict with:
            - comprehensive_per_time: (T,) 各時点でのスカラ総合スコア
            - comprehensive_mean: スカラ（セッション全体の総合スコア）
            - components_per_node: (P,) ノード別の内訳
            - per_node_per_time: (T, P) 時系列での詳細
            - breakdown_dict: 各コンポーネントの詳細
    """
    T, P, _ = pred_adj.shape
    
    # =====================================================
    # 1. 絶対参与度（pred_adjの行和 + 列和）
    # =====================================================
    # In-degree: pred_adj.sum(axis=1) -> (T, P)
    # Out-degree: pred_adj.sum(axis=2) -> (T, P)
    absolute = pred_adj.sum(axis=1) + pred_adj.sum(axis=2)  # (T, P)
    
    # =====================================================
    # 2. ノード別の平均絶対参与度
    # =====================================================
    absolute_per_node = absolute.mean(axis=0)  # (P,)
    absolute_per_node_norm = (absolute_per_node - absolute_per_node.min()) / (
        absolute_per_node.max() - absolute_per_node.min() + 1e-8
    )
    
    # =====================================================
    # 3. 時点ごとの絶対参与度（正規化）
    # =====================================================
    absolute_per_time_norm = np.zeros((T, P))
    for t in range(T):
        row_max = absolute[t].max()
        if row_max > 0:
            absolute_per_time_norm[t] = absolute[t] / row_max
        else:
            absolute_per_time_norm[t] = 0.0
    
    # =====================================================
    # 4. 偏差ベースのピーク性スコア
    # =====================================================
    if participation_targets is not None:
        part_np = (participation_targets.cpu().numpy() 
                   if isinstance(participation_targets, torch.Tensor) 
                   else np.asarray(participation_targets))
        
        # Z-scoreの計算
        mu = part_np.mean(axis=0, keepdims=True)
        sigma = part_np.std(axis=0, keepdims=True) + 1e-8
        z_scores = (part_np - mu) / sigma
        
        # ピーク性 = 正の z-score の平均（時間軸で集約）
        peak_per_node = np.maximum(z_scores, 0.0).mean(axis=0)  # (P,)
        
        # 時点ごとのピーク性
        peak_per_time = np.maximum(z_scores, 0.0)  # (T, P)
    else:
        # participation_targets がない場合は pred_adj の時間変動から推定
        pred_std_per_node = pred_adj.std(axis=0).mean(axis=1)  # (P,)
        peak_per_node = (pred_std_per_node - pred_std_per_node.min()) / (
            pred_std_per_node.max() - pred_std_per_node.min() + 1e-8
        )
        
        # 時点ごと：各時点での各ノードの相対的な突出度
        peak_per_time = np.zeros((T, P))
        for t in range(T):
            node_vals = absolute[t]
            mean_val = node_vals.mean()
            std_val = node_vals.std() + 1e-8
            z_local = (node_vals - mean_val) / std_val
            peak_per_time[t] = np.maximum(z_local, 0.0)
    
    # 正規化
    peak_per_node_norm = (peak_per_node - peak_per_node.min()) / (
        peak_per_node.max() - peak_per_node.min() + 1e-8
    )
    
    # =====================================================
    # 5. マージンスコア（競争性）
    # =====================================================
    margin_per_time = np.zeros(T)
    for t in range(T):
        scores_t = absolute[t]
        if len(scores_t) >= 2:
            top_1 = np.max(scores_t)
            top_2 = np.partition(scores_t, -2)[-2]
            margin_per_time[t] = top_1 - top_2
        else:
            margin_per_time[t] = 0.0
    
    # ノードごとのマージン寄与度
    # （高いマージンが出ている時点でのそのノードの相対順位）
    margin_contribution = np.zeros(P)
    for p in range(P):
        ranks = np.argsort(-absolute, axis=1)
        is_top = (ranks == 0) | (ranks == 1)
        is_top_p = is_top[:, p]
        
        margin_contribution[p] = (
            margin_per_time[is_top_p].mean() 
            if is_top_p.any() else 0.0
        )
    
    margin_norm = (margin_contribution - margin_contribution.min()) / (
        margin_contribution.max() - margin_contribution.min() + 1e-8
    )
    
    # =====================================================
    # 6. ノード別総合スコア（3つの要素の加重平均）
    # =====================================================
    weight_sum = alpha + beta + gamma
    
    components_per_node = (
        alpha * absolute_per_node_norm +
        beta * peak_per_node_norm +
        gamma * margin_norm
    ) / weight_sum
    
    # =====================================================
    # 7. 時点ごとの総合スコア（スカラ）
    # =====================================================
    # 各時点での全ノードの総合スコアを平均
    comprehensive_per_time_per_node = np.zeros((T, P))
    for t in range(T):
        comprehensive_per_time_per_node[t] = (
            alpha * absolute_per_time_norm[t] +
            beta * peak_per_time[t] +
            gamma * margin_norm  # ノード特性は時間不変
        ) / weight_sum
    
    # 各時点でのスカラ総合スコア（全ノードの平均）
    comprehensive_per_time = comprehensive_per_time_per_node.mean(axis=1)  # (T,)
    
    # セッション全体の総合スコア
    comprehensive_mean = comprehensive_per_time.mean()
    
    # =====================================================
    # 8. 結果をまとめて返す
    # =====================================================
    return {
        # メインの出力
        'comprehensive_per_time': comprehensive_per_time,           # (T,) スカラ時系列
        'comprehensive_mean': comprehensive_mean,                   # float
        'components_per_node': components_per_node,                 # (P,) ノード別内訳
        'per_node_per_time': comprehensive_per_time_per_node,       # (T, P) 詳細時系列
        
        # 内訳（デバッグ用）
        'breakdown_dict': {
            'absolute': absolute_per_node_norm,
            'peak': peak_per_node_norm,
            'margin': margin_norm,
            'absolute_per_time': absolute_per_time_norm,
            'peak_per_time': peak_per_time,
            'margin_per_time': margin_per_time,
        },
        
        # 生データ
        'z_scores': z_scores if participation_targets is not None else None,
        'absolute_raw': absolute,
    }