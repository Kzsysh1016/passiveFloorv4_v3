# models/gat_layer.py
"""
Standard GAT Layer Implementation
Based on:
- Original GAT paper (Veličković et al., 2018)
- CAL implementation: https://github.com/yongduosui/CAL
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, softmax
import torch_scatter


class GATLayer(MessagePassing):
    """
    Graph Attention Network Layer
    
    Standard GAT implementation:
    - Attention computed from node features only
    - Multi-head attention support
    - Learnable attention mechanism: a_ij = softmax(LeakyReLU(a^T [Wh_i || Wh_j]))
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: int = 0,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.0,
        add_self_loops: bool = False,
        bias: bool = True,
    ):
        super().__init__(aggr='add', node_dim=0)
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_dim = edge_dim
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        
        # Linear transformation for node features
        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)
        
        # Attention mechanism parameters
        # a^T [Wh_i || Wh_j] = a_l^T Wh_i + a_r^T Wh_j
        self.att_l = nn.Parameter(torch.Tensor(1, heads, out_channels))
        self.att_r = nn.Parameter(torch.Tensor(1, heads, out_channels))

        if edge_dim > 0:
                self.edge_mlp = nn.Sequential(
                    nn.Linear(edge_dim, out_channels),
                    nn.ReLU(),
                    nn.Linear(out_channels, heads),  # (E,heads)
                )
        else:
                self.edge_mlp = None
            
        if bias and concat:
            self.bias = nn.Parameter(torch.Tensor(heads * out_channels))
        elif bias and not concat:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_l)
        nn.init.xavier_uniform_(self.att_r)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, x, edge_index, edge_attr=None, return_attention_weights=False):
        """
        Args:
            x: Node feature matrix (num_nodes, in_channels)
            edge_index: Edge indices (2, num_edges)
            return_attention_weights: If True, return attention weights
            
        Returns:
            out: Updated node embeddings
            attention_weights (optional): (edge_index, alpha)
        """
        H, C = self.heads, self.out_channels
        
        # Linear transformation
        x = self.lin(x).view(-1, H, C)  # (num_nodes, heads, out_channels)
        
        # Add self-loops
        if self.add_self_loops:
            num_nodes = x.size(0)
            edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        
        # Compute attention coefficients
        alpha_l = (x * self.att_l).sum(dim=-1)  # (num_nodes, heads)
        alpha_r = (x * self.att_r).sum(dim=-1)  # (num_nodes, heads)
        
        # Propagate
        out = self.propagate(
            edge_index, 
            x=x, 
            alpha=(alpha_l, alpha_r), 
            edge_attr=edge_attr,
            return_attention_weights=return_attention_weights
        )
        
        # Concatenate or average multi-head outputs
        if self.concat:
            out = out.view(-1, H * C)
        else:
            out = out.mean(dim=1)
        
        # Add bias
        if self.bias is not None:
            out = out + self.bias
        
        if return_attention_weights:
            return out, self._alpha
        else:
            return out
    
    def message(self, x_j, alpha_i, alpha_j, index, ptr, size_i, edge_attr, return_attention_weights):
        """
        Compute messages and attention weights
        
        Args:
            x_j: Features of neighbor nodes (num_edges, heads, out_channels)
            alpha_i: Attention scores for source nodes (num_edges, heads)
            alpha_j: Attention scores for target nodes (num_edges, heads)
            index: Target node indices
            ptr: Not used
            size_i: Number of target nodes
            return_attention_weights: Whether to store attention weights
        """
        # Compute attention logits
        alpha = alpha_i + alpha_j  # (num_edges, heads)

        if self.edge_mlp is not None and edge_attr is not None:
            # edge_attr: (E, edge_dim)
            edge_logits = self.edge_mlp(edge_attr)  # (E,H)
            alpha = alpha + edge_logits

        alpha = F.leaky_relu(alpha, self.negative_slope)
        
        # Normalize attention coefficients using softmax
        alpha = softmax(alpha, index, ptr, size_i)
        
        # Store attention weights if requested
        if return_attention_weights:
            self._alpha = alpha
        
        # Dropout
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        
        # Compute messages
        out = x_j * alpha.unsqueeze(-1)  # (num_edges, heads, out_channels)
        
        return out
    
    def __repr__(self):
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, heads={self.heads})')


class MultiLayerGAT(nn.Module):
    """
    Multi-layer GAT for conversation floor detection
    """
    
    def __init__(
        self,
        num_node_features: int,
        hidden_dim: int = 64,
        output_dim: int = 64,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        edge_dim: int = 0,
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        # First layer
        self.convs.append(
            GATLayer(
                num_node_features,
                hidden_dim,
                heads=heads,
                concat=True,
                dropout=dropout,
                edge_dim=edge_dim
            )
        )
        self.norms.append(nn.LayerNorm(hidden_dim * heads))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(
                GATLayer(
                    hidden_dim * heads,
                    hidden_dim,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                    edge_dim=edge_dim
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim * heads))
        
        # Output layer
        if num_layers > 1:
            self.convs.append(
                GATLayer(
                    hidden_dim * heads,
                    output_dim,
                    heads=1,
                    concat=False,
                    dropout=dropout,
                    edge_dim=edge_dim
                )
            )
            self.norms.append(nn.LayerNorm(output_dim))
    
    def forward(self, x, edge_index, edge_attr=None, return_attention_weights=False):
        """
        Args:
            x: (num_nodes, num_features)
            edge_index: (2, num_edges)
            edge_attr: (num_edges, edge_dim) - optional edge features
            return_attention_weights: If True, return all attention weights
            
        Returns:
            x: Updated node embeddings
            attention_weights (optional): List of attention weights per layer
        """
        attention_weights_list = []
        
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if return_attention_weights:
                x, alpha = conv(x, edge_index, edge_attr=edge_attr, return_attention_weights=True)
                attention_weights_list.append(alpha)
            else:
                x = conv(x, edge_index, edge_attr=edge_attr)
            
            x = norm(x)
            
            if i < self.num_layers - 1:
                x = F.elu(x)
        
        if return_attention_weights:
            return x, attention_weights_list
        else:
            return x
