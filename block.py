import torch
import torch.nn as nn
from attention import MultiHeadAttention
from feedforward import FeedForward


class Block (nn.Module):
    def __init__(self,C,num_heads):
        super().__init__()
        assert C % num_heads==0 
        head_size = C// num_heads
        self.sa = MultiHeadAttention(num_heads, head_size)
        self.ffwd = FeedForward(C)
        self.ln1 = nn.LayerNorm(C)
        self.ln2 = nn.LayerNorm(C)

    def forward(self,x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# hyperparameters
B,T,C = 4,8,32
num_heads = 4
n_layer = 3
x= torch.randn(B,T,C)

if __name__=='__main__':
    #block = Block(C,num_heads)
    #n_layer = 3
    """block = nn.Sequential(
        Block(C,num_heads),
        Block(C,num_heads),
        Block(C,num_heads)
    )"""
    block = nn.Sequential(
        *[Block(C,num_heads) for _ in range(n_layer)]
    )

    out = block(x)
    print(out.shape)

    print(sum(p.numel() for p in block.parameters() if p.requires_grad))