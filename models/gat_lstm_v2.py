# models/gat_lstm.py

import torch
import torch.nn as nn
from .gat_layer import MultiLayerGAT

# models/gat_lstm_v2.py

class GATLSTMFloorDetector(nn.Module):
    def __init__(
        self,
        num_node_features: int = 7,
        gat_hidden_dim: int = 64,
        gat_output_dim: int = 64,
        gat_num_layers: int = 2,
        gat_heads: int = 4,
        lstm_hidden_dim: int = 128,
        lstm_num_layers: int = 2,
        dropout: float = 0.1,
        edge_dim: int = 3,
    ):
        super().__init__()
        # self.num_nodes は持たない
        self.gat_output_dim = gat_output_dim
        self.lstm_hidden_dim = lstm_hidden_dim

        self.gat = MultiLayerGAT(
            num_node_features=num_node_features,
            hidden_dim=gat_hidden_dim,
            output_dim=gat_output_dim,
            num_layers=gat_num_layers,
            heads=gat_heads,
            dropout=dropout,
            edge_dim=edge_dim,
        )

    def forward(
        self,
        node_features_sequence: torch.Tensor,   # (B, T, P, F)  P 可変
        edge_index: torch.Tensor,              # (2, E)  この P 用
        return_attention_weights: bool = False,
        edge_feats_sequence: torch.Tensor = None,  # (B, T, P, P, 3)
    ):
        batch_size, seq_len, num_nodes, num_features = node_features_sequence.shape
        # ★ assert は削除
        gat_outputs = []
        all_attention_weights = [] if return_attention_weights else None

        # P に応じて一度だけ batched edge_index を作る
        edge_index_batch = self._create_batch_edge_index(edge_index, batch_size, num_nodes)

        for t in range(seq_len):
            x_t = node_features_sequence[:, t].reshape(-1, num_features)  # (B*P,F)

            if edge_feats_sequence is not None:
                edge_feats_pt = edge_feats_sequence[:, t]  # (B,P,P,3)
                src, dst = edge_index
                edge_attr_bt = edge_feats_pt[:, src, dst, :]  # (B,E,3)
                edge_attr = edge_attr_bt.reshape(-1, edge_attr_bt.size(-1))  # (B*E,3)
            else:
                edge_attr = None

            if return_attention_weights:
                gat_out, attn_layers = self.gat(
                    x_t, edge_index_batch, edge_attr=edge_attr,
                    return_attention_weights=True
                )
                all_attention_weights.append(attn_layers[-1])
            else:
                gat_out = self.gat(x_t, edge_index_batch)

            gat_out = gat_out.reshape(batch_size, num_nodes, self.gat_output_dim)
            gat_outputs.append(gat_out)

        gat_outputs = torch.stack(gat_outputs, dim=1)   # (B,T,P,D)
        participation_scores = 0

        if return_attention_weights:
            attn_last = all_attention_weights[-1]              # (B,E_kd,H)
            attn_last_mean = attn_last.mean(dim=-1)            # (B,E_kd)
            attn_for_kd = attn_last_mean.reshape(-1)           # (B*E_kd,)
            attn_for_centrality = torch.stack(all_attention_weights, dim=1)
            attention_outputs = {
                "kd": attn_for_kd,
                "centrality": attn_for_centrality,
            }
        else:
            attention_outputs = None

        return participation_scores, attention_outputs


    def _create_batch_edge_index(self, edge_index, batch_size, num_nodes):
        edge_index_batch = edge_index.clone()
        if batch_size == 1:
            return edge_index_batch

        edge_list = [edge_index]
        for b in range(1, batch_size):
            offset_edges = edge_index + (b * num_nodes)
            edge_list.append(offset_edges)
        edge_index_batch = torch.cat(edge_list, dim=1)
        return edge_index_batch
