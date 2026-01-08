#!/usr/bin/env python3
"""
Visualize predicted adjacency matrices (pred_adj) from inference results
"""

import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
from scipy import stats


def compute_participation_from_adj(pred_adj):
    """
    Compute participation scores with global normalization
    """
    # Sum of incoming + outgoing attention
    participation = pred_adj.sum(axis=1) + pred_adj.sum(axis=2)
    # Per-window normalization: 各ウィンドウの max で割る
    participation_norm = np.zeros_like(participation)
    for t in range(participation.shape[0]):
        max_t = participation[t].max()
        if max_t > 0:
            participation_norm[t] = participation[t] / max_t
        else:
            participation_norm[t] = 0.0

    print(f"Participation range after per-window normalization: [{participation_norm.min():.3f}, {participation_norm.max():.3f}]")
    return participation_norm


def plot_simple_bar_chart(participation_scores, output_dir):
    """
    全ノードを一つのグラフに表示（標準誤差付き、ソート・色分けなし）
    """
    num_nodes = participation_scores.shape[1]
    mean_scores = participation_scores.mean(axis=0)
    
    # Standard Error of Mean (SEM)
    sem_scores = stats.sem(participation_scores, axis=0)
    
    # プロット
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x_positions = np.arange(num_nodes)
    
    # 単一色の棒グラフ
    bars = ax.bar(x_positions, mean_scores, yerr=sem_scores, 
                  color='steelblue', capsize=10, width=0.6, 
                  ecolor='black', error_kw={'linewidth': 2})
    
    # x軸ラベル
    ax.set_xticks(x_positions)
    ax.set_xticklabels([f'Speaker {i+1}' for i in range(num_nodes)], 
                       fontsize=12, fontweight='bold')
    
    # y軸設定
    ax.set_ylabel('Mean Participation Index', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(mean_scores) + max(sem_scores) + 0.15)
    
    # グリッド
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # タイトル
    #ax.set_title('Participation Index by Node', 
                #fontsize=16, fontweight='bold', pad=15)
    
    # 数値表示（棒の上に）
    for i, (mean, sem) in enumerate(zip(mean_scores, sem_scores)):
        ax.text(i, mean + sem + 0.03, f'{mean:.3f}', 
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, '3_participation_simple_bar.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"Simple bar chart saved to {output_path}")
    plt.close()



def plot_subplot_heatmaps(participation_scores, output_dir):
    """
    各ノードごとに個別のサブプロットでヒートマップを作成
    """
    num_nodes = participation_scores.shape[1]
    num_frames = participation_scores.shape[0]
    
    fig, axes = plt.subplots(num_nodes, 1, figsize=(16, 3 * num_nodes), 
                            sharex=True, sharey=False)
    
    for node_id in range(num_nodes):
        ax = axes[node_id]
        
        # 各ノードの時系列を1行のヒートマップとして表示
        node_data = participation_scores[:, node_id].reshape(1, -1)
        
        im = ax.imshow(node_data, aspect='auto', cmap='viridis', 
                      interpolation='nearest', vmin=0, vmax=1,
                      extent=[0, num_frames, -0.5, 0.5])
        
        ax.set_ylabel(f'Speaker {node_id +1}', fontsize=14, fontweight='bold', 
                     rotation=0, labelpad=40, va='center')
        ax.set_yticks([])
        ax.set_xlim(0, num_frames)
        
        # Frame ticks
        ax.tick_params(axis='x', labelsize=11)
        
        # カラーバー
        cbar = plt.colorbar(im, ax=ax, orientation='vertical', 
                           pad=0.01, aspect=10)
        cbar.set_label('Participation Score', fontsize=11, rotation=270, 
                      labelpad=20)
        cbar.ax.tick_params(labelsize=10)
    
    axes[-1].set_xlabel('Frame', fontsize=14, fontweight='bold')
    #fig.suptitle('Participation Index Heatmap (Floor Formation)', 
                 #fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, '2_participation_heatmap_subplots.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"Heatmap saved to {output_path}")
    plt.close()

def plot_top_participant_time_series(participation_scores, output_dir, node_base = 1):
    
    top_nodes = np.argmax(participation_scores, axis=1) + node_base
    
    plt.figure(figsize=(14, 4))
    plt.step(np.arange(len(top_nodes)), top_nodes, where ='post', linewidth=1, linestyle=':', label='Top Participant')
    plt.scatter(np.arange(len(top_nodes)), top_nodes, s=15,)
    plt.yticks(range(node_base, node_base + participation_scores.shape[1]),
               [f'Speaker {i}' for i in range(node_base, node_base + participation_scores.shape[1])],
               fontsize =12)
    plt.xlabel('Window Index(Time)', fontsize=14)
    plt.ylabel('Top Participating Speaker', fontsize=14)
    plt.grid(axis ='y', alpha=0.5, linestyle='--')
    plt.tight_layout()
    outpath = os.path.join(output_dir, '5_top_participant_time_series.png')
    plt.savefig(outpath, dpi=160)
    print(f"Top participant time series saved to {outpath}")
    
    speaker_list = top_nodes.tolist()
    csv_path = os.path.join(output_dir, '5_top_participant_time_series.csv')
    with open(csv_path, 'w') as f:
        f.write('WindowIndex,WorstParticipantSpeaker\n')
        for idx, speaker in enumerate(speaker_list):
            f.write(f'{idx},{speaker}\n')
    save_path = os.path.join(output_dir, '5_top_participant_time_series.csv')
    print(f"top participant time series saved to {save_path}")
    plt.close()
    
    
def plot_worst_participant_time_series(participation_scores, output_dir, node_base = 1):
    worst_nodes = np.argmin(participation_scores, axis=1) + node_base
    
    plt.figure(figsize=(14, 4))
    plt.step(np.arange(len(worst_nodes)), worst_nodes, where ='post', linewidth=1, linestyle=':', label='Worst Participant')
    plt.scatter(np.arange(len(worst_nodes)), worst_nodes, s=15,)
    plt.yticks(range(node_base, node_base + participation_scores.shape[1]),
               [f'Speaker {i}' for i in range(node_base, node_base + participation_scores.shape[1])],
               fontsize =12)
    plt.xlabel('Window Index(Time)', fontsize=14)
    plt.ylabel('Worst Participating Speaker', fontsize=14)
    plt.grid(axis ='y', alpha=0.5, linestyle='--')
    plt.tight_layout()
    outpath = os.path.join(output_dir, '6_worst_participant_time_series.png')
    plt.savefig(outpath, dpi=160)
    print(f"Worst participant time series saved to {outpath}")
    
    # 具体的なsperker番号を格納したリストをcsvに保存するコードを書く timestamp付きで
    speaker_list = worst_nodes.tolist()
    csv_path = os.path.join(output_dir, '6_worst_participant_time_series.csv')
    with open(csv_path, 'w') as f:
        f.write('WindowIndex,WorstParticipantSpeaker\n')
        for idx, speaker in enumerate(speaker_list):
            f.write(f'{idx},{speaker}\n')
    save_path = os.path.join(output_dir, '6_worst_participant_time_series.csv')
    print(f"Worst participant time series saved to {save_path}")
    plt.close()
    
      
    
    
def plot_compute_std_participation_scores(participation_scores, output_dir='results/'):
    #[participantion_score][i]で標準偏差を計算するコードを書く
    stds =[]
    for i in range(participation_scores.shape[0]):
        #次の段に進んでその値を格納する
        std = np.std(participation_scores[i])
        stds.append(std)

    plt.figure(figsize=(10, 6))
    plt.plot(range(len(stds)), stds, color='blue', linewidth=2)
    plt.xlabel('Window Index', fontsize=12)
    plt.ylabel('Standard Deviation of Participation Scores', fontsize=12)
    #plt.title('Standard Deviation of Participation Scores Over Time', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    output_path = os.path.join(output_dir, '5_std_participation_scores.png')
    plt.savefig(output_path, dpi=300)
    print("Standard deviation plot saved to: 5_std_participation_scores.png")
    plt.close()
    
def main():
    parser = argparse.ArgumentParser(
        description='Visualize predicted adjacency matrices'
    )
    parser.add_argument('--results', type=str, required=True, 
                       help='Path to results.npz containing pred_adj')
    parser.add_argument('--output_dir', type=str, default='results/', 
                       help='Output directory for visualizations')
    args = parser.parse_args()
    
    # Load results
    data = np.load(args.results)
    pred_adj = data['pred_adj']  # (num_windows, num_nodes, num_nodes)

    #print(f"Loaded pred_adj: {pred_adj.shape}")
    
    # Compute participation scores from adjacency matrices
    participation_scores = compute_participation_from_adj(pred_adj)
    #participation_scores = data['participation_scores']
    print(f"Computed participation scores: {participation_scores.shape}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Individual bar charts (ノードごと、標準誤差付き)
    plot_simple_bar_chart(participation_scores, args.output_dir)
    
    # 2. Subplot heatmaps (ノードごと)
    plot_subplot_heatmaps(participation_scores, args.output_dir)
    
    # 3. Top participant time series
    plot_top_participant_time_series(participation_scores, args.output_dir)
    
    plot_compute_std_participation_scores(participation_scores, args.output_dir)
    
    plot_worst_participant_time_series(participation_scores, args.output_dir)
    
    print("Visualization completed!")
    print(f"Mean participation per node: {participation_scores.mean(axis=0)}")
    
    
    


if __name__ == '__main__':
    main()
