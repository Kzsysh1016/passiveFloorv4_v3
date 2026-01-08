# models/concrete_speaker_node.py
"""
Node representation for conversation floor detection
Simplified version that works with standard GAT layers
"""

import torch
import torch.nn as nn
from typing import Optional


class ConcreteSpeakerNode:
    """
    Represents a participant in conversation
    Holds multimodal features: head direction, body direction, speech state
    """
    
    def __init__(
        self,
        node_id: int,
        head_direction: Optional[torch.Tensor] = None,
        body_direction: Optional[torch.Tensor] = None,
        speech_state: float = 0.0,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.node_id = node_id
        self.device = device if device is not None else torch.device("cpu")
        self.dtype = dtype
        
        # Multimodal features (already normalized)
        self.head_direction = (
            head_direction.to(self.device).to(self.dtype)
            if head_direction is not None
            else torch.zeros(3, device=self.device, dtype=self.dtype)
        )
        
        self.body_direction = (
            body_direction.to(self.device).to(self.dtype)
            if body_direction is not None
            else torch.zeros(3, device=self.device, dtype=self.dtype)
        )
        
        self.speech_state = float(speech_state)
        
        # Node embedding (will be computed by GAT)
        self.embedding = None
        
        # Participation metrics
        self.attention_score = 0.0
        self.floor_assignment = -1
        self.floor_focus_position = torch.zeros(3, device=self.device, dtype=self.dtype)
    
    def get_feature_vector(self) -> torch.Tensor:
        """
        Returns concatenated feature vector
        [head_x, head_y, head_z, body_x, body_y, body_z, speech_state]
        
        Returns:
            feature: (7,) tensor
        """
        return torch.cat([
            self.head_direction.view(-1),
            self.body_direction.view(-1),
            torch.tensor([self.speech_state], device=self.device, dtype=self.dtype)
        ], dim=0)
    
    def set_embedding(self, embedding: torch.Tensor):
        """Set node embedding computed by GAT"""
        self.embedding = embedding.detach()
    
    def __repr__(self):
        return f"ConcreteSpeakerNode(id={self.node_id})"
