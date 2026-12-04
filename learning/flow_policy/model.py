"""Small deterministic action-chunk baseline, shared encoder for later Flow."""
import torch
from torch import nn
from .observations import FEATURE_DIM
from .schema import HORIZON


class ChunkBC(nn.Module):
    def __init__(self):
        super().__init__()
        self.scan_encoder = nn.Sequential(
            nn.Conv1d(8, 32, 7, stride=2), nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=2), nn.ReLU(),
            nn.Conv1d(64, 64, 3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8), nn.Flatten(),
            nn.Linear(512, 128), nn.ReLU())
        self.state_encoder = nn.Sequential(nn.Linear(FEATURE_DIM, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(192, 128), nn.ReLU(),
                                  nn.Linear(128, HORIZON*2), nn.Tanh())

    def forward(self, scan, features):
        x = torch.cat((self.scan_encoder(scan), self.state_encoder(features)), dim=-1)
        return self.head(x).reshape(-1, HORIZON, 2)
