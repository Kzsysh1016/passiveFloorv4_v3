# utils/buffer.py

import numpy as np
from collections import deque
from typing import List, Tuple
from models.concrete_speaker_node import ConcreteSpeakerNode
from models.edge_features.speaker_edge import SpeakerEdge
import torch


class ExperienceBuffer:
    """時系列データの過去サンプルを保持し、サンプリング可能"""
    
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.buffer = deque(maxlen=max_size)
    
    def add(self, nodes: List[ConcreteSpeakerNode], 
            edges: List[SpeakerEdge], 
            pseudo_adj: torch.Tensor):
        self.buffer.append((nodes, edges, pseudo_adj))
    
    def sample(self, batch_size: int = 5) -> List[Tuple]:
        if len(self.buffer) == 0:
            return []
        
        indices = np.random.choice(len(self.buffer), 
                                   size=min(batch_size, len(self.buffer)), 
                                   replace=False)
        return [self.buffer[i] for i in indices]
    
    def is_ready(self) -> bool:
        return len(self.buffer) >= self.max_size // 2
