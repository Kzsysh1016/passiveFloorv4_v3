import numpy as np

# Pseudo labels の分布を確認（training data から）
# 例: training 時の最初のバッチの pseudo_labels を保存していれば

# または inference の pred_adj から逆算
d = np.load('results/results_hype2_hanka.npz')
#d_ = np.load('results/pseudo_labels_debug.npz')
pred_adj = d['pred_adj']  # (T, P, P)
print(pred_adj)
"""
#pseudo_labels = d_['pseudo_adj']  # (P, P)

print(f"pred_adj shape: {pred_adj.shape}")
#print(f"pseudo_labels shape: {pseudo_labels.shape}")

print("Per-node statistics:")
for p in range(4):
    out_degree = pred_adj[:, p, :].sum(axis=1)    # outgoing per frame
    in_degree = pred_adj[:, :, p].sum(axis=1)     # incoming per frame
    print(f"Node {p}:")
    print(f"  outgoing: mean={out_degree.mean():.4f}, std={out_degree.std():.4f}, min={out_degree.min():.4f}, max={out_degree.max():.4f}")
    print(f"  incoming: mean={in_degree.mean():.4f}, std={in_degree.std():.4f}, min={in_degree.min():.4f}, max={in_degree.max():.4f}")
    print(f"  total participation: mean={(out_degree+in_degree).mean():.4f}")

# 相互作用マトリックスの平均
print("\nMean attention matrix (across time):")
mean_adj = pred_adj.mean(axis=0)
print(mean_adj)
print("\nRow sums (outgoing per node):", mean_adj.sum(axis=1))
print("Col sums (incoming per node):", mean_adj.sum(axis=0))

print("\nPseudo labels matrix:")
#print(pseudo_labels)
#pred_adjとの相関
print("\nCorrelation between mean predicted adj and pseudo labels:")
mean_adj_flat = mean_adj.flatten()
#pseudo_labels_flat = pseudo_labels.flatten()
#correlation = np.corrcoef(mean_adj_flat, pseudo_labels_flat)[0, 1]
#print(f"Correlation: {correlation:.4f}")


#時間ごとのpred_adjの変化 をプロット(ノードごとで、subuplotsで)
#total participationで、一つの図面でプロット　折れ線で（x時系列, y参加度合い）で一つのグラフに４つの折れ線
import matplotlib.pyplot as plt
T, P, _ = pred_adj.shape
participation_scores = np.zeros((T, P))
for t in range(T):
    for p in range(P):
        participation_scores[t, p] = pred_adj[t, p, :].sum() + pred_adj[t, :, p].sum()
plt.figure(figsize=(10, 6))
for p in range(P):
    plt.plot(range(T), participation_scores[:, p], label=f'Node {p}')
plt.xlabel('Time Frame')
plt.ylabel('Participation Score')
plt.title('Node Participation Scores Over Time')
plt.legend()
plt.grid()
plt.savefig('participation_over_time_hype2.png', dpi=300)
plt.close()


#pred_adjのtごとの平均値をcsvで保存（t,4)
import pandas as pd
mean_participation_df = pd.DataFrame(participation_scores, columns=[f'Node_{p}' for p in range(P)])
mean_participation_df.to_csv('mean_participation_scores_hype2.csv', index_label='Time_Frame')
print("Mean participation scores saved to mean_participation_scores_hype2.csv")

P = 5

# participation_scores が (595,5) で入っている前提
participation_scores = participation_scores.reshape(-1, P)  # 念のため

n_frames, P = participation_scores.shape
target_segments = 59
segment_len = n_frames / target_segments  # ≒9.916...

means = []
for i in range(target_segments):
    start = int(round(i * segment_len))
    end   = int(round((i + 1) * segment_len))
    seg = participation_scores[start:end]
    if len(seg) == 0:              # 安全策
        seg = participation_scores[-1:, :]
    means.append(seg.mean(axis=0))

mean_participation_59 = np.vstack(means)  # (59,5)

mean_participation_59_df = pd.DataFrame(
    mean_participation_59,
    columns=[f'Node_{p}' for p in range(P)]
)
mean_participation_59_df.to_csv(
    'mean_participation_scores_59seg_hype2.csv',
    index_label='Segment'
)

print("Mean participation scores saved to mean_participation_scores_59seg_hype2.csv",
      mean_participation_59.shape)

"""