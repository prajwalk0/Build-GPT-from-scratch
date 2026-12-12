import torch

torch.manual_seed(1337)


with open('input.txt','r', encoding='UTF-8') as f:
    text = f.read()

#print('length of dataset:',len(text))
#print(text[:5000])

chars = sorted(list(set(text)))
#print(chars)

# creating mappings

stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}
#print(stoi)
#print(itos)

# encoder and decoder
encode = lambda s:[stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

#print(encode("Hii there"))
#print(decode(encode("Hii there")))

# Testing
assert decode(encode(text)) == text

#print("Encoding and decoding succesfull")

vocab_size = len(chars)
#print("Vocabulary size",vocab_size)

# encode entire dataset
encoded_text = encode(text)

# convert the encoded data into a Pytorch Tensor
data = torch.tensor(encoded_text, dtype=torch.long)

    #print("First 20 tokens",data[:20])
    #print("Tensor shape",data.shape)
    #print("Tensor dtype", data.dtype)

    # Splitting data
n = int(0.9* len(data))
train_data = data[:n]
val_data = data[n:]

#print("Training data", len(train_data))
#print("Validation data", len(val_data))

# Generate random input-target batches for training or validation

block_size = 8
batch_size = 32
device = "cuda" if torch.cuda.is_available() else "cpu"
# To start at a random starting postion

def get_batch(split):
    if split == 'train':
         data = train_data
    elif split == 'val':
        data = val_data
    else:
        raise ValueError("split must be 'train' or 'val'")
    ix = torch.randint(0,len(data)-block_size,(batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

    #xb, yb = get_batch('train')
    #print('Input shape:', xb.shape)
    #print("Target shape:",yb.shape)