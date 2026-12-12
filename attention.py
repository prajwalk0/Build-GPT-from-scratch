import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(1337)


#token = x[0,3]  # it takes first batch and 4th token 
#print(token.shape)  #[32]

"""
## The math behind attention mechanism

ones = torch.ones((8,8)) # this creates tensor shape of [3,3] each with value 1
tril = torch.tril(ones)  # this creates lower triangular of ones
wei = torch.ones((8,8))
wei = wei.masked_fill(tril==0, value=float('inf'))
wei = F.softmax(wei,dim=-1)
#print(ones)
#print(tril)
#print(wei)
"""

"""Q = torch.tensor([[1,2],[2,1],[1,1]], dtype=torch.float32)
#print(Q, type(Q))
#print(Q.shape)

K = torch.tensor([[2,1],[1,3],[2,2]],dtype=torch.float32)
print(K, type(K))
#print(K.shape)

V = torch.tensor([[2,3],[4,1],[3,2]], dtype=torch.float32)
#print(V, type(V))
#print(V.shape)

kt = torch.transpose(K,0,1)
#print(kt)

similarity = Q @ kt
print("Similarity score is:",similarity)

softmax = F.softmax(similarity, dim=-1)
print("softmax:",softmax)

attention_mat = softmax @ V
print("attention matrix :",attention_mat)
"""

"""head_size = 16 # dimensionality of Q,K and V of each attention head
key = nn.Linear(C, head_size, bias=False)  # bias=False --> don't include any learnable vector
query = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)

k=key(x)
q = query(x)
v = value(x)

print("k shape is",k.shape)
print("q shape is",q.shape)
print("v shape is",v.shape)

tril = torch.tril(torch.ones(T,T))
wei = q @ k.transpose(-2,-1) # (4,8,16)@(4,16,8)-->(4,8,8) 
wei = wei/(head_size**0.5)
wei = wei.masked_fill(tril==0, float('-inf'))   # this prevents token from accessing future tokens
wei = F.softmax(wei, dim=-1)

out = wei @ v

print("first batch softmax weights:",wei[0])
#print("wei shape is",wei.shape)
print("First batch softmax weights", wei[0].shape)
print("sum of attnetion weights",wei[0].sum(dim=-1))

print("Output shape:", out.shape)
print("Output:", out[0])"""

B,T,C = 4,8,32


# parameters
block_size = 8
num_heads = 4
head_size = C//num_heads # 32//4=8
dropout = 0.2

class Head(nn.Module):
    '''A single Head Attention'''
    def __init__(self, head_size):
        super().__init__() # sets up the parameter of the parent class(i.e nn.Module)
        self.key = nn.Linear(C, head_size, bias=False)
        self.query = nn.Linear(C, head_size, bias=False)
        self.value = nn.Linear (C, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        # Casual Masking
        self.register_buffer(
            'tril',
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self,x):
        k = self.key(x)   #(B,T,head_size=8)
        q = self.query(x)
        v = self.value(x)

        wei = q @ k.transpose(-2,-1) # (B,T, head_size) @ (B, head_size, T)--> (B,T,T)
        wei = wei/ (k.shape[-1]**0.5)
        wei = wei.masked_fill(self.tril[:T,:T]==0, float('-inf'))
        wei = F.softmax(wei, dim=-1)   # (B,T,T)
        wei = self.dropout(wei)
        out = wei @ v  # (B,T,T) @ (B,T,head_size) --> (B,T, head_size=8)
        return out




class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):   #(num_heads=4, head_size=8)
        super().__init__()
        ## nn.ModuleList() creates four independent heads
        self.heads = nn.ModuleList(                       
            [Head(head_size) for _ in range(num_heads)]
        )

        # output projection
        self.proj = nn.Linear(num_heads*head_size,C)  
        # introduce dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        out = torch.cat([h(x) for h in self.heads], dim=-1) # this only joins the output. It doesn't learn how to mix information across different heads
        # project concatenated output
        out = self.proj(out)  
        out = self.dropout(out)
        return out

if __name__=='__main__':
    x = torch.randn(B,T,C)
    #print("x shape is",x.shape)  #-->[4,8,32]
    head = Head(head_size)
    output = head(x)
    print(output.shape)


    mha = MultiHeadAttention(num_heads, head_size)
    outputm = mha(x)
    residual_out = outputm + x
    #print("Input shape:", x.shape)
    print("Multi-head output shape:", outputm.shape)
    print("residual output shape:",residual_out.shape)

    ## Layer Normalization(LayerNorm)
