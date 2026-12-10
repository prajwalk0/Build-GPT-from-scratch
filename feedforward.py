import torch
import torch.nn as nn


dropout = 0.2

class FeedForward(nn.Module):
    def __init__(self,C):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(C,4*C),
            nn.ReLU(),
            nn.Linear(4*C, C),
            nn.Dropout(dropout)
        )
    def forward(self,x):
        return self.net(x)

if __name__=='__main__':
    B, T, C = 4, 8, 32
    x = torch.randn(B,T,C)
    ffd = FeedForward(C)
    out = ffd(x)
    print(out.shape)