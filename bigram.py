import torch
import torch.nn as nn
import torch.nn.functional as F

from data import get_batch, decode

# paramteres
batch_size = 32
block_size = 8
max_iters = 3000

class BigramLanguageModel(nn.Module):  # creating a python class that inherits from Pytorch nn.Module

    def __init__(self):
        super().__init__()  # initialize the parent class
        self.embedding_layer = nn.Embedding(vocab_size,vocab_size)

    def forward(self,idx,targets=None):
        logits = self.embedding_layer(idx)
        if targets is None:
            loss = None
        else:
            B,T,C = logits.shape  # gives batch, time and channel dimensions
            logits = logits.view(B*T, C)  # (4,8,65)---> (32,65)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets) # predicts the loss of the model
        
        return logits,loss  

    def generate(self,idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss =  self(idx)  # class the forward method of the model
            # focus only on the last time step
            logits = logits[:,-1,:]  # (B,T,C)---> (B,C)
            probs = F.softmax(logits, dim=-1) # channel dimension
            # sampling the next token
            idx_next = torch.multinomial(probs, num_samples=1)  # will sample based on probability distribution
            # append the new token
            idx = torch.cat((idx,idx_next), dim=-1)  # channel dimension
            
        return idx

model = BigramLanguageModel()    

@torch.no_grad()
def estimate_loss():
    model.eval()
    results = {}

    for split in ['train', 'val']:
        losses = torch.zeros(100)

        for k in range(100):
            xb, yb = get_batch(split)
            logits, loss = model(xb, yb)
            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()
    return results

## ----Optimization
optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3)

for iter in range(max_iters):
    if iter % 300 == 0:
        losses = estimate_loss()
        print(
            f"Step {iter}: "
            f"train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}"
        )

    xb, yb = get_batch('train')

    optimizer.zero_grad()
    logits, loss = model(xb, yb)
    loss.backward()
    optimizer.step()

model.eval()
## To check the generator
context = torch.zeros((1,1),dtype=torch.long)
with torch.no_grad():
    generated = model.generate(context, max_new_tokens=100)
print(generated)
print("shape of generated is :", generated.shape)

print(decode(generated[0].tolist()))