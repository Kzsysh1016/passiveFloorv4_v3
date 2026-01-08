#!/usr/bin/env python3
"""
Inference and visualization for conversation floor detection
"""

import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.gat_lstm_v2 import GATLSTMFloorDetector
from features.pariticipation_comprehensive import compute_comprehensive_participation_score
from scripts.train import ConversationDataset, create_complete_graph_edges
from features.pseudo_label import compute_edge_features  # ★ 追加



def attention_to_adjacency(attention_weights, edge_index, num_nodes):
    """
    Convert attention weights to adjacency matrix
    
    Args:
        attention_weights: Tensor, shape varies (see below)
        edge_index: (2, num_edges) tensor
        num_nodes: int
    
    Returns:
        adjacency_matrix: (num_nodes, num_nodes) numpy array
    """
    adj = np.zeros((num_nodes, num_nodes))
    
    attention_np = attention_weights.cpu().detach().numpy()
    edge_index_np = edge_index.cpu().numpy()
    
    # ★ Handle multi-head attention (average over heads)
    if attention_np.ndim == 2:
        # (num_edges, num_heads) -> (num_edges,)
        attention_np = attention_np.mean(axis=1)
        print(f"[DEBUG] Averaged multi-head attention: {attention_np.shape}")
    elif attention_np.ndim > 2:
        # (batch, ...) or other high-dim -> flatten and handle
        print(f"[WARNING] Unexpected attention shape: {attention_np.shape}")
        attention_np = attention_np.reshape(-1)
    
    # ★ Ensure length matches edges
    num_edges = edge_index_np.shape[1]
    if len(attention_np) != num_edges:
        print(f"[WARNING] attention length {len(attention_np)} != num_edges {num_edges}")
        # Truncate or pad
        if len(attention_np) > num_edges:
            attention_np = attention_np[:num_edges]
        else:
            padding = np.zeros(num_edges - len(attention_np))
            attention_np = np.concatenate([attention_np, padding])
    
    for idx in range(num_edges):
        src = edge_index_np[0, idx]
        dst = edge_index_np[1, idx]
        adj[src, dst] = attention_np[idx]
    
    return adj


def print_comprehensive_summary(comprehensive_result: dict):
    """
    総合スコアのサマリーを出力
    """
    print("\n" + "="*70)
    print("COMPREHENSIVE PARTICIPATION SCORE SUMMARY")
    print("="*70)
    
    print(f"\n【Overall Session Score】")
    print(f"  Comprehensive Mean: {comprehensive_result['comprehensive_mean']:.4f}")
    
    print(f"\n【Per-Node Scores】")
    components = comprehensive_result['components_per_node']
    for p, score in enumerate(components):
        print(f"  Node {p}: {score:.4f}")
    
    print(f"\n【Component Breakdown (Per-Node)】")
    breakdown = comprehensive_result['breakdown_dict']
    print(f"  Absolute (絶対量):")
    for p, val in enumerate(breakdown['absolute']):
        print(f"    Node {p}: {val:.4f}")
    
    print(f"  Peak (偏差・ピーク性):")
    for p, val in enumerate(breakdown['peak']):
        print(f"    Node {p}: {val:.4f}")
    
    print(f"  Margin (競争性):")
    for p, val in enumerate(breakdown['margin']):
        print(f"    Node {p}: {val:.4f}")
    
    print(f"\n【Time Series Statistics】")
    per_time = comprehensive_result['comprehensive_per_time']
    print(f"  Mean: {per_time.mean():.4f}")
    print(f"  Std:  {per_time.std():.4f}")
    print(f"  Min:  {per_time.min():.4f}")
    print(f"  Max:  {per_time.max():.4f}")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Inference with comprehensive participation scoring'
    )
    parser.add_argument('--data', type=str, required=True, 
                       help='Path to .npz data file')
    parser.add_argument('--checkpoint', type=str, required=True, 
                       help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='results/', 
                       help='Output directory')
    parser.add_argument('--window_size', type=int, default=90, 
                       help='Window size in frames')
    parser.add_argument('--stride', type=int, default=15, 
                       help='Stride for sliding window')
    parser.add_argument('--alpha', type=float, default=0.6, 
                       help='Weight for absolute participation')
    parser.add_argument('--beta', type=float, default=0.3, 
                       help='Weight for peak score (deviation)')
    parser.add_argument('--gamma', type=float, default=0.1, 
                       help='Weight for margin score')
    parser.add_argument('--device', type=str, 
                       default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    print(f"Device: {args.device}")
    print(f"Loading data from: {args.data}")
    print(f"Loading checkpoint from: {args.checkpoint}")

    # Load data
    data = np.load(args.data)
    heads = torch.tensor(data['heads'], dtype=torch.float32).to(args.device)
    bodies = torch.tensor(data['bodies'], dtype=torch.float32).to(args.device)
    audio = torch.tensor(data['audio'], dtype=torch.float32).to(args.device)
    
    P, T, _ = heads.shape
    print(f"Data loaded: {P} nodes, {T} frames")
    
    # Load model
    model = GATLSTMFloorDetector(
        num_node_features=7,
        gat_hidden_dim=64,
        gat_output_dim=64,
        gat_num_layers=2,
        gat_heads=4,
        lstm_hidden_dim=128,
        lstm_num_layers=2,
        dropout=0.1
    ).to(args.device)
    
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("Model loaded successfully!")
    
    # Edge index
    edge_index = create_complete_graph_edges(P, args.device)
    
    
    
    # Prepare results storage
    all_participation_scores = []
    all_adjacency_matrices = []
    timestamps = []
    
    print(f"\nRunning inference with window_size={args.window_size}, stride={args.stride}...")
    
    # Sliding window inference
    with torch.no_grad():
        for start_t in range(0, T - args.window_size + 1, args.stride):
            end_t = start_t + args.window_size
            
            # Extract window
            heads_window = heads[:, start_t:end_t, :]
            bodies_window = bodies[:, start_t:end_t, :]
            audio_window = audio[:, start_t:end_t]
            
            # Concatenate features
            node_features = torch.cat([
                heads_window,
                bodies_window,
                audio_window.unsqueeze(-1)
            ], dim=-1).transpose(0, 1).unsqueeze(0)  # (1, W, P, 7)

             # ★ edge特徴 (P,P,3) → (1,T,P,P,3) として渡す
            edge_feats = compute_edge_features(
                heads_window.cpu(), bodies_window.cpu(), audio_window.cpu()
            )  # (P,P,3)
            edge_feats = edge_feats.to(args.device)
            edge_feats_seq = edge_feats.unsqueeze(0).repeat(
                1, node_features.size(1), 1, 1, 1
            )  # (1,T,P,P,3)
            
            # ★ Model call unchanged
            participation_scores, attention_weights = model(
                node_features, edge_index, return_attention_weights=True,
                edge_feats_sequence=edge_feats_seq,
            )
            
            attn_kld = attention_weights["kd"]
            attn_centraility = attention_weights["centrality"]
              # (num_edges, num_heads)
            # ★ Debug: Check attention shape
            #print(f"[DEBUG] Attention weights shape (kd): {attn_kld.shape}")

            # ★ Convert attention to adjacency (with auto-handling of shapes)
            adj_matrix = attention_to_adjacency(
                attn_kld, edge_index, num_nodes=5
            )
            
            #all_participation_scores.append(participation_scores)#.cpu().numpy())
            all_adjacency_matrices.append(adj_matrix)
            timestamps.append(start_t)
    
    # Stack results
    #participation_scores_array = np.concatenate(all_participation_scores, axis=0)
    participation_scores_array = np.array(all_participation_scores)
    adjacency_matrices_array = np.stack(all_adjacency_matrices, axis=0)  # (T, 4, 4)
    
    print(f"Inference completed!")
    print(f"  Adjacency matrices shape: {adjacency_matrices_array.shape}")
    
    # ★ 総合スコア計算
    print(f"\nCalculating comprehensive participation scores...")
    comprehensive_result = compute_comprehensive_participation_score(
        adjacency_matrices_array,
        participation_targets=None,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma
    )

    print("per-node mean:", participation_scores_array.mean(axis=0))
    
    # Save results to npz
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, 'results.npz')
    
    np.savez(
        output_path,
        participation_scores=participation_scores_array,
        pred_adj=adjacency_matrices_array,
        comprehensive_per_time=comprehensive_result['comprehensive_per_time'],
        comprehensive_mean=np.array(comprehensive_result['comprehensive_mean']),
        components_per_node=comprehensive_result['components_per_node'],
        timestamps=np.array(timestamps),
        edge_index=edge_index.cpu().numpy()
    )
    
    print(f"Results saved to {output_path}")
    
    # ★ サマリー出力
    print_comprehensive_summary(comprehensive_result)
    
    # ★ 可視化
    print(f"\nGenerating visualizations...")
    
    print(f"\nAll results saved to: {args.output_dir}")


def create_complete_graph_edges(num_nodes, device):
    """Create complete graph edge index"""
    edges = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                edges.append([i, j])
    return torch.tensor(edges, dtype=torch.long).t().to(device)


if __name__ == '__main__':
    main()