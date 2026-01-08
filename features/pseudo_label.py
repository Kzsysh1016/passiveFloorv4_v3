# features/pseudo_label.py
"""
Pseudo-label generation for knowledge distillation
Computes alignment scores as soft target distributions
"""

import torch
import numpy as np
from typing import List
import os
import torch.nn.functional as F

import torch
import torch.nn.functional as F

def compute_relative_alignment(
    dirs: torch.Tensor,   # (P, 3)  向きベクトル（補正後 head or body）
    pos: torch.Tensor,    # (P, 3)  各話者の座標（補正後・ワールド or カメラ空間）
) -> torch.Tensor:
    """
    相手への相対向きを用いたアライメント行列を計算する。
    align_ij = cos( dir_i, p_j - p_i )  （i が j の方をどれだけ向いているか）

    dirs: (P,3)  各ノードの向きベクトル（正規化前でOK）
    pos : (P,3)  各ノードの位置ベクトル
    return: (P,P) in [-1,1]  ※後で [0,1] に線形変換して使う
    """
    P = dirs.shape[0]
    device, dtype = dirs.device, dirs.dtype

    # 正規化
    d_norm = F.normalize(dirs, p=2, dim=1)          # (P,3)

    # 相手への方向ベクトル v_{i->j} = p_j - p_i
    # pos_diff[i,j,:] = pos[j] - pos[i]
    pos_i = pos.unsqueeze(1)                        # (P,1,3)
    pos_j = pos.unsqueeze(0)                        # (1,P,3)
    pos_diff = pos_j - pos_i                        # (P,P,3)

    # 正規化（ゼロ割回避）
    pos_diff_norm = F.normalize(
        pos_diff,
        p=2, dim=-1,
    )                                               # (P,P,3)

    # dir_i と v_{i->j} の cos: sum_k d_i[k] * v_ij[k]
    d_norm_expanded = d_norm.unsqueeze(1)           # (P,1,3)
    cos_ij = (d_norm_expanded * pos_diff_norm).sum(dim=-1)  # (P,P) in [-1,1]

    # 自分自身は 0 にしておく
    cos_ij.fill_diagonal_(0.0)

    return cos_ij



def compute_pseudo_labels(
    heads: torch.Tensor,
    bodies: torch.Tensor,
    audio: torch.Tensor,
    head_weight: float = 0.1,
    body_weight: float = 0.3,
    speech_weight: float = 0.6,
    
) -> torch.Tensor:
    """
    Compute pseudo attention labels from multimodal features
    Output is NOT softmax-normalized; will be treated as logits for distillation.
    
    Args:
        heads: (P, W, 3) or (P, 3) head direction vectors
        bodies: (P, W, 3) or (P, 3) body direction vectors  
        audio: (P, W) or (P,) speech activity
        head_weight: Weight for head alignment
        body_weight: Weight for body alignment
        speech_weight: Weight for speech co-occurrence
        
    Returns:
        pseudo_adj: (P, P) pseudo attention weights in [0, 1]
    """
    # Handle both windowed (P, W, 3) and single frame (P, 3) inputs
    if heads.dim() == 3:
        avg_heads = heads.mean(dim=1)
        avg_bodies = bodies.mean(dim=1)
        avg_audio = audio.mean(dim=1)
    else:
        avg_heads = heads
        avg_bodies = bodies
        avg_audio = audio
    
    P = avg_heads.shape[0]
    pseudo_adj = torch.zeros((P, P), device=heads.device, dtype=heads.dtype)
    
    # Normalize direction vectors
    avg_heads_norm = torch.nn.functional.normalize(avg_heads, p=2, dim=1)
    avg_bodies_norm = torch.nn.functional.normalize(avg_bodies, p=2, dim=1)
    
    # Normalize audio to [0,1]
    a_min, a_max = avg_audio.min(), avg_audio.max()
    if a_max > a_min:
        avg_audio_norm = (avg_audio - a_min) / (a_max - a_min)
    else:
        avg_audio_norm = torch.zeros_like(avg_audio)
    
    for i in range(P):
        for j in range(P):
            if i == j:
                pseudo_adj[i, j] = 0.0
                continue
            
            # Cosine similarity in [-1,1]
            head_cos = torch.dot(avg_heads_norm[i], avg_heads_norm[j])
            head_alignment = (1.0 - head_cos) / 2.0  # [0,1]
            
            body_cos = torch.dot(avg_bodies_norm[i], avg_bodies_norm[j])
            body_alignment = (1.0 - body_cos) / 2.0
            
            # Speech co-occurrence
            speech_co = avg_audio_norm[i] * avg_audio_norm[j]
            
            pseudo_score = 1.0*(
                head_weight * head_alignment +
                body_weight * body_alignment +
                speech_weight * speech_co
            )
            
            pseudo_adj[i, j] = torch.clamp(pseudo_score, 0.0, 1.0)

            #save for debug
            SAVE_DIR ="./results"
            os.makedirs(SAVE_DIR, exist_ok=True)
            output_path = os.path.join(SAVE_DIR, "pseudo_labels_debug.npz")
            np.savez(output_path,
                    pseudo_adj =pseudo_adj.cpu().numpy(),
                    head_alignment = head_alignment.cpu().numpy(),
                    body_alignment = body_alignment.cpu().numpy(),
                    speech_co = speech_co.cpu().numpy()
                )
    
    return pseudo_adj


def compute_pseudo_labels_batch(
    heads_batch: torch.Tensor,
    bodies_batch: torch.Tensor,
    audio_batch: torch.Tensor,
) -> torch.Tensor:
    """
    Batch version of compute_pseudo_labels
    ★ NO softmax normalization (output is logits for distillation)
    
    Args:
        heads_batch: (B, P, W, 3)
        bodies_batch: (B, P, W, 3)
        audio_batch: (B, P, W)
        
    Returns:
        pseudo_adj_batch: (B, P, P) unnormalized logits
    """
    B = heads_batch.shape[0]
    pseudo_labels = []
    
    for b in range(B):
        pseudo_adj = compute_pseudo_labels(
            heads_batch[b],
            bodies_batch[b],
            audio_batch[b]
        )
        pseudo_labels.append(pseudo_adj)
    
    return torch.stack(pseudo_labels, dim=0)


def compute_attn_KLD_batch(
    heads_batch: torch.Tensor,
    bodies_batch: torch.Tensor,
    audio_batch: torch.Tensor,
    reduce: str = "outgoing",
) -> torch.Tensor:
    """
    Compute temporal participation targets using compute_pseudo_labels()
    
    This function computes participation scores by:
    1. Computing pseudo attention matrix using average pooled features
    2. Aggregating row/column sums as participation targets
    
    ★ Uses compute_pseudo_labels() for stable, frame-averaged targets
    Output is raw participation scores (not probability distribution)
    
    Args:
        heads_batch: (B, P, W, 3) head direction vectors
        bodies_batch: (B, P, W, 3) body direction vectors
        audio_batch: (B, P, W) speech activity
        reduce: "outgoing" (row sum) or "incoming" (column sum)
        
    Returns:
        participation_targets: (B, P) participation scores
    """
    B, P, W, _ = heads_batch.shape
    device = heads_batch.device
    dtype = heads_batch.dtype

    participation_list = []

    for b in range(B):
        heads = heads_batch[b]  # (P, W, 3)
        bodies = bodies_batch[b]  # (P, W, 3)
        audio = audio_batch[b]  # (P, W)

        # Compute pseudo attention matrix using average pooled features
        # This uses compute_pseudo_labels which averages across W dimension
        pseudo_adj = compute_pseudo_labels(
            heads, bodies, audio
        )  # (P, P)

        # Aggregate per-node participation
        if reduce == "outgoing":
            # Sum of outgoing edges from each node
            part_b = pseudo_adj.sum(dim=1)  # (P,)
        elif reduce == "incoming":
            # Sum of incoming edges to each node
            part_b = pseudo_adj.sum(dim=0)  # (P,)
        else:
            raise ValueError(f"Unknown reduce: {reduce}")

        # Min-max normalization per batch for stability
        minv, maxv = part_b.min(), part_b.max()
        if maxv > minv:
            part_b = (part_b - minv) / (maxv - minv)
        
        participation_list.append(part_b.unsqueeze(0))

    participation_targets = torch.cat(participation_list, dim=0)  # (B, P)
    return participation_targets

# features/pseudo_label.py の末尾あたりに追加


def compute_edge_features(
    heads: torch.Tensor,
    bodies: torch.Tensor,
    audio: torch.Tensor,
) -> torch.Tensor:
    """
    heads:  (P, W, 3) or (P, 3)
    bodies: (P, W, 3) or (P, 3)
    audio:  (P, W) or (P,)
    return: edge_feats (P, P, 3) = [head_align, body_align, speech_co]
    """
    # 既存の compute_pseudo_labels と同じ時間集約
    if heads.dim() == 3:
        avg_heads = heads.mean(dim=1)   # (P,3)
        avg_bodies = bodies.mean(dim=1) # (P,3)
        avg_audio = audio.mean(dim=1)   # (P,)
    else:
        avg_heads = heads
        avg_bodies = bodies
        avg_audio = audio

    P = avg_heads.shape[0]
    device, dtype = avg_heads.device, avg_heads.dtype

    edge_feats = torch.zeros((P, P, 3), device=device, dtype=dtype)

    # 方向ベクトルを正規化
    heads_norm = F.normalize(avg_heads, p=2, dim=1)
    bodies_norm = F.normalize(avg_bodies, p=2, dim=1)

    # audioを [0,1] に
    a_min, a_max = avg_audio.min(), avg_audio.max()
    if a_max > a_min:
        audio_norm = (avg_audio - a_min) / (a_max - a_min)
    else:
        audio_norm = torch.zeros_like(avg_audio)

    for i in range(P):
        for j in range(P):
            if i == j:
                continue

            # head alignment [0,1]
            head_cos = torch.dot(heads_norm[i], heads_norm[j])
            head_align = (1.0 - head_cos) / 2.0

            # body alignment [0,1]
            body_cos = torch.dot(bodies_norm[i], bodies_norm[j])
            body_align = (1.0 - body_cos) / 2.0

            # speech co-occurrence [0,1]
            speech_co = audio_norm[i] * audio_norm[j]

            edge_feats[i, j, 0] = head_align
            edge_feats[i, j, 1] = body_align
            edge_feats[i, j, 2] = speech_co

    return edge_feats  # (P,P,3)


def compute_edge_features_batch(
    heads_batch: torch.Tensor,   # (B, P, W, 3)
    bodies_batch: torch.Tensor,  # (B, P, W, 3)
    audio_batch: torch.Tensor,   # (B, P, W)
) -> torch.Tensor:
    """
    バッチ版 edge特徴
    return: (B, P, P, 3)
    """
    B = heads_batch.shape[0]
    feats_list = []
    for b in range(B):
        feats = compute_edge_features(
            heads_batch[b],
            bodies_batch[b],
            audio_batch[b],
        )  # (P,P,3)
        feats_list.append(feats)
    return torch.stack(feats_list, dim=0)

# features/pseudo_label.py に追加
#使わない
def compute_pseudo_labels_vec(
    heads: torch.Tensor,
    bodies: torch.Tensor,
    audio: torch.Tensor,
) -> torch.Tensor:
    """
    heads:  (P, W, 3) or (P, 3)
    bodies: (P, W, 3) or (P, 3)
    audio:  (P, W) or (P,)
    return: pseudo_adj_vec (P, P, 3)
            [:,:,0] = head_align, [:,:,1] = body_align, [:,:,2] = speech_co
    """
    head_weight = 0.6
    body_weight = 0.4
    speech_weight =0.0

    if heads.dim() == 3:
        avg_heads = heads.mean(dim=1)   # (P,3)
        avg_bodies = bodies.mean(dim=1)
        avg_audio = audio.mean(dim=1)   # (P,)
    else:
        avg_heads = heads
        avg_bodies = bodies
        avg_audio = audio

    P = avg_heads.shape[0]
    device, dtype = avg_heads.device, avg_heads.dtype

    pseudo_adj_vec = torch.zeros((P, P, 3), device=device, dtype=dtype)

    heads_norm = F.normalize(avg_heads, p=2, dim=1)
    bodies_norm = F.normalize(avg_bodies, p=2, dim=1)

    a_min, a_max = avg_audio.min(), avg_audio.max()
    if a_max > a_min:
        audio_norm = (avg_audio - a_min) / (a_max - a_min)
    else:
        audio_norm = torch.zeros_like(avg_audio)

    for i in range(P):
        for j in range(P):
            if i == j:
                continue

            head_cos = torch.dot(heads_norm[i], heads_norm[j])
            head_align = (1.0 - head_cos) / 2.0  # [0,1]

            body_cos = torch.dot(bodies_norm[i], bodies_norm[j])
            body_align = (1.0 - body_cos) / 2.0  # [0,1]

            speech_co = audio_norm[i] * audio_norm[j]  # [0,1]

            pseudo_adj_vec[i, j, 0] = head_align*head_weight
            pseudo_adj_vec[i, j, 1] = body_align*body_weight
            pseudo_adj_vec[i, j, 2] = speech_co*speech_weight

    return pseudo_adj_vec


def compute_pseudo_labels_vec_batch(
    heads_batch: torch.Tensor,   # (B,P,W,3)
    bodies_batch: torch.Tensor,  # (B,P,W,3)
    audio_batch: torch.Tensor,   # (B,P,W)
) -> torch.Tensor:
    """
    return: (B, P, P, 3)
    """
    B = heads_batch.shape[0]
    out = []
    for b in range(B):
        out.append(
            compute_pseudo_labels_vec(
                heads_batch[b],
                bodies_batch[b],
                audio_batch[b],
            )
        )
    return torch.stack(out, dim=0)




