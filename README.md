# Build GPT from Scratch

A hands-on PyTorch project that starts with a character-level bigram model and builds up to a decoder-only Transformer trained on Tiny Shakespeare.

## Objective

Understand how GPT-style language models learn to predict the next token by working through tokenization, embeddings, causal self-attention, Transformer blocks, training, and autoregressive generation.

## Project Roadmap

- [x] Build a character vocabulary and encode the dataset
- [x] Split the corpus into training and validation sets and implement batching
- [x] Train a bigram language model as a baseline
- [x] Implement single-head and multi-head causal self-attention
- [x] Build Transformer blocks with feed-forward layers, residual connections, layer normalization, and dropout
- [x] Add token and positional embeddings and a next-character prediction head
- [x] Train the GPT-style model and generate text

## Dataset

The project uses Tiny Shakespeare in `input.txt`. Each unique character maps to an integer ID, giving a vocabulary of 65 tokens. The first 90% of the corpus is used for training and the remaining 10% for validation. Each target sequence is the corresponding input sequence shifted by one character.

## Implementation

### Bigram Baseline

The bigram model uses a learnable embedding table to produce next-character logits from the current character. It was trained with cross-entropy loss and AdamW and reached a validation loss of approximately **2.48**.

### Causal Self-Attention

Each attention head learns separate query, key, and value projections. A causal mask limits each token to its own position and earlier positions. Multi-head attention concatenates the head outputs and applies a learned linear projection.

The standalone attention demo used 4 sequences of 8 characters, with 32 features per character and 4 attention heads.

```text
Input:                  [4, 8, 32]
Individual head output: [4, 8, 8]
Concatenated output:    [4, 8, 32]
Projected output:       [4, 8, 32]
```

### GPT-Style Model

The model adds learned token and positional embeddings, passes them through stacked Transformer blocks, and projects the result to 65 next-character logits at each position. During generation, it samples one character at a time using the last position's logits and feeds back up to the most recent 64 characters.

## GPT Training Results

| Setting | Value |
|---|---:|
| Parameters | 816,705 |
| Batch size | 16 |
| Context window | 64 characters |
| Embedding width | 128 |
| Attention heads | 4 |
| Transformer blocks | 4 |
| Dropout | 0.2 |
| Training steps | 3,000 |
| Learning rate | 0.0003 |

| Cross-entropy loss | Initial | Final |
|---|---:|---:|
| Training | 4.5227 | 1.8585 |
| Validation | 4.5222 | 1.9513 |

The generated sample shows patterns from the training corpus, including uppercase speaker labels, line breaks, and fragments of dialogue.

```text
CUSLET:
Hith feend mer love the crieat; your you reang hence
Husto monestey as haved he sbyind puss ole,
And fid in withmas slow destlarvazs so way her des:
Ler weak my do putiright! lire, in satiry,
I and the me I not sumbe.
```

## Run

With Python and PyTorch installed, run the script from the directory containing `input.txt`.

```bash
python gpt.py
```

The script prints training and validation losses, then generates a text sample.

