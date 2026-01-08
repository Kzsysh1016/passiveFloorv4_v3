# loss/attention_loss.py
"""
Loss functions for attention supervision and floor detection
Based on knowledge distillation with pseudo labels as soft targets
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionSupervisionLoss(nn.Module):
    """
    Supervise GAT attention weights using pseudo labels via knowledge distillation (KL divergence)
    
    Treats pseudo_labels as a soft target distribution and learns attention to match
    the shape/structure rather than exact values.
    """
    
    def __init__(self, temperature: float = 1.0, 
                 reduction: str = 'mean',):
        """
        Args:
            temperature: Temperature for softmax (higher = softer distribution, lower = sharper)
                        Recommended: 1.0 (standard) to 4.0 (softer)
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction
    
    def forward(
        self, 
        attention_weights,  # Can be list or tensor
        pseudo_labels: torch.Tensor,
        edge_index: torch.Tensor,
        batch_size: int = None
    ) -> tuple:
        """
        Knowledge distillation loss: KL(pseudo_dist || attention_dist)
        
        Returns:
            (kl_loss, mean_entropy)
        """
        # Handle list of attention weights
        if isinstance(attention_weights, list):
            attn = attention_weights[-1]
        else:
            attn = attention_weights
        
        # If multi-head, average heads
        if attn.dim() == 2:
            attn = attn.mean(dim=1)  # (total_num_edges,)
        
        # Ensure pseudo_labels shape (B, P, P)
        if pseudo_labels.dim() == 3:
            batch_size = pseudo_labels.size(0)
            num_nodes = pseudo_labels.size(1)
        else:
            batch_size = 1
            pseudo_labels = pseudo_labels.unsqueeze(0)
            num_nodes = pseudo_labels.size(1)
        
        # Edge indexing
        src_idx, dst_idx = edge_index  # each shape (num_edges_per_graph,)
        num_edges_per_graph = edge_index.size(1)
        expected_total_edges = batch_size * num_edges_per_graph
        
        # Ensure attn length matches expected; if provided flattened or per-batch, adapt
        attn_flat = attn
        if attn_flat.numel() != expected_total_edges:
            # try to reshape if possible, else pad/truncate
            if attn_flat.numel() > expected_total_edges:
                attn_flat = attn_flat[:expected_total_edges]
            else:
                pad = torch.zeros(expected_total_edges - attn_flat.numel(), device=attn_flat.device, dtype=attn_flat.dtype)
                attn_flat = torch.cat([attn_flat, pad], dim=0)
        
        attn_batch = attn_flat.view(batch_size, num_edges_per_graph)  # (B, E)
        
        # Compute KL per batch and per source node robustly by using src indices
        total_kl = 0.0
        total_entropy = 0.0
        count = 0
        device = attn_batch.device
        dtype = attn_batch.dtype
        
        for b in range(batch_size):
            attn_b = attn_batch[b]  # (E,)
            pseudo_adj_b = pseudo_labels[b]  # (P, P)
            
            # build adjacency logits for predicted attention per this graph
            adj_pred = torch.zeros((num_nodes, num_nodes), device=device, dtype=dtype)
            for e in range(num_edges_per_graph):
                s = int(src_idx[e].item())
                d = int(dst_idx[e].item())
                adj_pred[s, d] = attn_b[e]
            
            # For each source node, compute per-node KL between pseudo row and attn row
            for s in range(num_nodes):
                logits_pred = adj_pred[s]            # (P,)
                logits_pseudo = pseudo_adj_b[s]      # (P,)
                
                # If all zeros (no outgoing edges), skip
                if torch.allclose(logits_pred, torch.zeros_like(logits_pred)):
                    continue
                
                # Softmax with temperature (masking self-edge is allowed; softmax handles zeros)
                pred_prob = F.softmax(logits_pred / max(self.temperature, 1e-6), dim=0)
                pseudo_prob = F.softmax(logits_pseudo / max(self.temperature, 1e-6), dim=0)
                
                # KL(pseudo || pred) implemented via F.kl_div(input=log_pred, target=pseudo_prob)
                kl_node = F.kl_div(pred_prob.log(), pseudo_prob, reduction='sum')
                total_kl = total_kl + kl_node
                
                # entropy of pred (for regularization)
                entropy_node = -torch.sum(pred_prob * torch.log(pred_prob + 1e-12))
                total_entropy = total_entropy + entropy_node
                
                count += 1
        
        if count == 0:
            kl_loss = torch.tensor(0.0, device=device, dtype=dtype)
            mean_entropy = torch.tensor(0.0, device=device, dtype=dtype)
        else:
            if self.reduction == 'mean':
                kl_loss = total_kl / count
                mean_entropy = total_entropy / count
            else:
                kl_loss = total_kl
                mean_entropy = total_entropy
        
 
        return kl_loss, mean_entropy

class CombinedLoss(nn.Module):
    """
    Combined loss: Knowledge distillation (KL) + Participation + Temporal smoothness
    """
    
    def __init__(
        self,
        attention_weight: float = 0.5,
        participation_weight: float = 0.3,
        temporal_weight: float = 0.2,
        temperature: float = 2.0,  # ★ Temperature for distillation
        entropy_reg: float = 0.01,  # ★ Entropy regularization weight
    ):
        super().__init__()
        
        self.attention_weight = attention_weight
        self.participation_weight = participation_weight
        self.temporal_weight = temporal_weight
        self.entropy_reg = entropy_reg
        
        # ★ KL divergence based supervision
        self.attention_loss = AttentionSupervisionLoss(temperature=temperature)
    
    
    def forward(
            self,
            attention_weights: dict,
            pseudo_labels: torch.Tensor,
            edge_index: torch.Tensor,
            batch_size: int = None,
            participation_scores: torch.Tensor = None,
            participation_targets: torch.Tensor = None,
            prev_participation: torch.Tensor = None,
        ) -> dict:

            losses = {}
            attn_for_kd = attention_weights["kd"]              # (B*E_kd,)
            attn_for_centrality = attention_weights["centrality"]  # (B,T,E_c,H_

            # 1) Attention supervision (GAT ← pseudo_labels)
            attn_loss_val, attn_entropy = self.attention_loss(
                attn_for_kd, pseudo_labels, edge_index, batch_size
            )
            losses["attention_loss"] = attn_loss_val
            losses["attention_entropy"] = attn_entropy

            total_loss = self.attention_weight * attn_loss_val

            # 2) Participation (self-supervised centrality) or legacy MSE
           
            # 3) Temporal smoothness (必要なら)
            if (
                self.temporal_weight > 0.0
                and prev_participation is not None
                and participation_scores is not None
            ):
                temporal_loss = F.mse_loss(
                    participation_scores, prev_participation
                )
                losses["temporal_loss"] = temporal_loss
                total_loss += self.temporal_weight * temporal_loss

            # 4) Entropy 正則化（attention collapse 対策、必要なら）
            if self.entropy_reg > 0.0:
                entropy_loss = -attn_entropy  # maximize entropy
                total_loss += self.entropy_reg * entropy_loss
                losses["entropy_loss"] = entropy_loss

            losses["total_loss"] = total_loss
            return losses