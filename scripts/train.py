#!/usr/bin/env python3
"""
Training pipeline for conversation floor detection
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
# Import model components
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.gat_lstm_v2 import GATLSTMFloorDetector
#from models.gat_transfomer import GATTransformerFloorDetector
from loss.attention_loss import CombinedLoss
from features.pseudo_label import compute_pseudo_labels_batch, compute_attn_KLD_batch, compute_edge_features_batch,compute_pseudo_labels_vec_batch


class ConversationDataset(Dataset):
    """
    Dataset for conversation floor detection with sliding windows
    """
    
    def __init__(
        self, 
        data_path: str, 
        window_size: int = 90,
        stride: int = 15,
        num_nodes = None
    ):
        self.window_size = window_size
        self.stride = stride
       
        # Load data
        data = np.load(data_path)
        self.heads = torch.tensor(data['heads'], dtype=torch.float32)      # (P, T, 3)
        self.bodies = torch.tensor(data['bodies'], dtype=torch.float32)    # (P, T, 3)
        self.audio =  torch.tensor(data['audio'], dtype=torch.float32)      # (P, T)
        self.frame_numbers = data['frame_numbers']
        
        P, T, _ = self.heads.shape
        self.num_nodes = P
        
        # Generate window indices
        self.windows = []
        for start_t in range(0, T - window_size + 1, stride):
            end_t = start_t + window_size
            self.windows.append((start_t, end_t))
        
        print(f"Dataset initialized: {len(self.windows)} windows of size {window_size}")
    
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        start_t, end_t = self.windows[idx]
        
        # Extract window data
        heads_window = self.heads[:, start_t:end_t, :]    # (P, W, 3)
        bodies_window = self.bodies[:, start_t:end_t, :]
        audio_window = self.audio[:, start_t:end_t]
        
        # Concatenate features: [head, body, speech]
        node_features = torch.cat([
            heads_window,   # (P, W, 3)
            bodies_window,  # (P, W, 3)
            audio_window.unsqueeze(-1)  # (P, W, 1)
        ], dim=-1)  # (P, W, 7)
        
        # Transpose to (W, P, 7) for sequence processing
        node_features = node_features.transpose(0, 1)
        
        return {
            'node_features': node_features,  # (W, P, 7)
            'heads': heads_window,           # (P, W, 3)
            'bodies': bodies_window,         # (P, W, 3)
            'audio': audio_window,           # (P, W)
            'start_frame': start_t,
            'end_frame': end_t
        }



def create_complete_graph_edges(num_nodes: int, device: str = 'cpu'):
    """Create edge index for complete graph (fully connected)"""
    edges = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                edges.append([i, j])
    
    edge_index = torch.tensor(edges, dtype=torch.long).t()
    return edge_index.to(device)


def train_epoch(
    model, 
    dataloader, 
    criterion, 
    optimizer, 
    edge_index, 
    device
):
    """Train for one epoch with knowledge distillation"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch_idx, batch in enumerate(dataloader):
        node_features = batch['node_features'].to(device)
        heads = batch['heads'].to(device)
        bodies = batch['bodies'].to(device)
        audio =  batch['audio'].to(device)
        
        batch_size = node_features.shape[0]
        # ★ R^3 pseudo ラベル (B,P,P,3)
        #pseudo_vec = compute_pseudo_labels_vec_batch(heads, bodies, audio).to(device)

        #heads = torch.zeros_like(heads)
        #bodies = torch.zeros_like(bodies)
        #audio = torch.zeros_like(audio)
        edge_feats = compute_edge_features_batch(heads, bodies, audio)  # (B, P, P, 3)
        edge_feats = edge_feats.to(device)
        edge_feats_sequence = edge_feats.unsqueeze(1).repeat(1, node_features.size(1), 1, 1, 1)
        
        # Generate pseudo labels (as logits, not probability)
        pseudo_labels = compute_pseudo_labels_batch(heads, bodies, audio)  # (B, P, P)

        participation_targets = compute_attn_KLD_batch(
                heads, bodies, audio).to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        participation_scores, attention_weights = model(
            node_features, 
            edge_index, 
            return_attention_weights=True,
            edge_feats_sequence= edge_feats_sequence,
        )
        

        # ★ Debug output for pseudo labels (knowledge distillation source)
        if batch_idx == 0:
            print(f"\n[DEBUG PSEUDO LABELS - KD Source]")
            print(f"  pseudo_labels shape: {pseudo_labels.shape}")
            print(f"  min/max/mean/std: {pseudo_labels.min():.6f} / {pseudo_labels.max():.6f} / "
                  f"{pseudo_labels.mean():.6f} / {pseudo_labels.std():.6f}")
            print(f"  per-node mean: {pseudo_labels.mean(dim=(0, 2))}")
        
        # Compute loss (with KL divergence from pseudo labels)
        losses = criterion(
            attention_weights=attention_weights,
            pseudo_labels=pseudo_labels,
            edge_index=edge_index,
            batch_size=batch_size,
            participation_scores=participation_scores,
            participation_targets= participation_targets,
            prev_participation =None,
        )
        
        loss = losses['total_loss']
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1
        
        if batch_idx % 50 == 0:
            print(f"[train] batch {batch_idx} "
                  f"attn_kl={losses['attention_loss'].item():.4f} "
                  f"part={losses.get('participation_loss', 0.0):.4f} "
                  f"total={loss.item():.4f}")
    
    return (total_loss / num_batches, losses['attention_loss'].item()/num_batches, 
            losses.get('participation_loss', 0.0)/num_batches)


def evaluate(model, dataloader, criterion, edge_index, device):
    """Evaluate with knowledge distillation loss"""
    model.eval()
    total_loss = 0.0
    total_attn = 0.0
    total_part = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            node_features = batch['node_features'].to(device)
            heads = batch['heads'].to(device)
            bodies = batch['bodies'].to(device)
            audio = batch['audio'].to(device)

            #heads = torch.zeros_like(heads)
            #bodies = torch.zeros_like(bodies)
            #audio = torch.zeros_like(audio)
            # ★ R^3 pseudo ラベル (B,P,P,3) だめそう
            #pseudo_vec = compute_pseudo_labels_vec_batch(heads, bodies, audio).to(device)

            edge_feats = compute_edge_features_batch(heads, bodies, audio)  # (B, P, P, 3)
            edge_feats = edge_feats.to(device)
            edge_feats_sequence = edge_feats.unsqueeze(1).repeat(1, node_features.size(1), 1, 1, 1)
            
            # Generate pseudo labels (as logits, not probability)
            pseudo_labels = compute_pseudo_labels_batch(heads, bodies, audio)  # (B, P, P)

            
            participation_scores, attention_weights = model(
                node_features, edge_index, return_attention_weights=True,
                edge_feats_sequence=edge_feats_sequence,
            )

            participation_targets = compute_attn_KLD_batch(
                heads, bodies, audio).to(device)
        
            losses = criterion(
                attention_weights=attention_weights,
                pseudo_labels=pseudo_labels,
                edge_index=edge_index,
                participation_scores=participation_scores,
                participation_targets= participation_targets,
                prev_participation =None,
            )
            
            total_loss += losses['total_loss'].item()
            total_attn += losses['attention_loss'].item()
            total_part += losses.get('participation_loss', 0.0)
            num_batches += 1
    
    return (total_loss / num_batches, total_attn / num_batches,
            total_part / num_batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Path to .npz data file')
    parser.add_argument('--window_size', type=int, default=90, help='Window size in frames')
    parser.add_argument('--stride', type=int, default=15, help='Stride for sliding window')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Save directory')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume_from', type=str, default=None, help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    print(f"Device: {args.device}")
    print(f"Loading data from: {args.data}")
    
    # Create dataset
    dataset = ConversationDataset(
        args.data,
        window_size=args.window_size,
        stride=args.stride,
    )

    P = dataset.num_nodes
    
    # Split train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    
    #print(f"Train: {train_size} samples, Val: {val_size} samples")
    
    # Create model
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
    
    # Edge index for complete graph
    edge_index = create_complete_graph_edges(num_nodes=P, device=args.device)

    if args.resume_from is not None:
        ckpt = torch.load(args.resume_from, map_location=args.device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(f"Loaded weights from {args.resume_from}")
    
    # Loss with knowledge distillation (temperature=2.0)
    criterion = CombinedLoss(
        attention_weight=1.0,
        participation_weight=0.0,
        temporal_weight=0,
        temperature=2.0,  # ★ KD temperature (higher = softer dist, better for diverse scenarios)
        entropy_reg = 0.01,  # ★ Entropy regularization weight
    )
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)
    
    # Training loop
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    for epoch in range(args.epochs):
        train_loss, train_attn, train_part  = train_epoch(model, train_loader, criterion, optimizer, edge_index, args.device)
        val_loss, val_attn, val_part = evaluate(model, val_loader, criterion, edge_index, args.device)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        #scheduler.step(train_loss)

        print(f"Epoch {epoch}: "
            f"train_total={train_loss:.4f}, train_attn={train_attn:.4f}, train_part={train_part:.4f} "
            f"val_total={val_loss:.4f}, val_attn={val_attn:.4f}, val_part={val_part:.4f}")
        
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, os.path.join(args.save_dir, 'best_model.pt'))
            print(f"  → Saved best model (val_loss: {val_loss:.4f})")
    
    # Plot losses
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Progress')
    plt.savefig(os.path.join(args.save_dir, 'training_curve.png'))
    plt.close()
    
    print(f"\nTraining completed! Best val loss: {best_val_loss:.4f}")
    print(f"Model saved to: {args.save_dir}")
    
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item()**2
    print("grad norm:", total_norm**0.5)



if __name__ == "__main__":
    main()
