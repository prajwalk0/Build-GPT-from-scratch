# Build GPT from Scratch

A hands-on implementation of a GPT-style language model using Python and PyTorch, exploring the core concepts behind Large Language Models (LLMs) through practical implementation.

## Objective

The goal of this project is to understand how GPT-style language models work internally by building one from scratch. The implementation focuses on the fundamental components of modern LLMs, including tokenization, embeddings, self-attention, Transformer architecture, model training, and autoregressive text generation.

## Project Roadmap

- [x] Set up project environment and dataset
- [x] Implement character-level tokenization
- [x] Prepare training and validation datasets
- [x] Implement random batch generation
- [x] Build a Bigram Language Model
- [x] Implement model training and evaluation
- [x] Implement autoregressive text generation
- [x] Implement single-head self-attention
- [x] Implement multi-head attention
- [ ] Understand and implement residual connections
- [ ] Implement dropout
- [ ] Implement layer normalization
- [ ] Build feed-forward networks
- [ ] Assemble the Transformer block
- [ ] Implement token and positional embeddings
- [ ] Build a GPT-style language model
- [ ] Train and generate text using the completed model

## Tech Stack

- Python
- PyTorch
- NumPy

## Dataset

The project currently uses a character-level text corpus (`input.txt`) for training and experimentation.

## Core Concepts

- Character-level tokenization and vocabulary construction
- Token embeddings and positional embeddings
- Next-token prediction
- Query, Key, and Value representations
- Scaled dot-product attention
- Causal masking
- Single-head and multi-head self-attention
- Transformer blocks
- Loss calculation and optimization
- Backpropagation and gradient-based learning
- Autoregressive text generation

## Project Progress

### 1. Dataset Preparation and Batching — Completed

- Loaded and processed the text corpus.
- Built character-to-integer (`stoi`) and integer-to-character (`itos`) mappings.
- Implemented encoding and decoding functions.
- Converted the encoded text into a PyTorch tensor.
- Split the dataset into 90% training and 10% validation data.
- Implemented `get_batch()` to generate random input-target batches for next-token prediction.

**Current configuration:**
- `batch_size = 4`
- `block_size = 8`

### 2. Bigram Language Model — Completed

Implemented a character-level Bigram Language Model using PyTorch.

**Implementation details:**

- Created a `BigramLanguageModel` class inheriting from `torch.nn.Module`.
- Used `nn.Embedding` as a learnable lookup table to generate logits for next-character prediction.
- Implemented the forward pass to calculate logits and cross-entropy loss.
- Implemented autoregressive text generation using softmax and multinomial sampling.
- Trained the model using the AdamW optimizer and backpropagation.
- Implemented training and validation loss evaluation.
- Generated text samples from the trained model.

**Training configuration:**
- `batch_size = 32`
- `block_size = 8`
- `vocab_size = 65`
- `max_iters = 3000`
- `learning_rate = 0.01`

**Training results:**

| Metric | Initial | Final |
|---|---:|---:|
| Training loss | 4.7365 | 2.4570 |
| Validation loss | 4.7284 | 2.4846 |

The model successfully learned character-level transition patterns and generated text using autoregressive sampling.

**Key learning:** Understood how embedding layers, logits, cross-entropy loss, backpropagation, optimization, and autoregressive generation work together in a language model.

### 3. Self-Attention and Multi-Head Attention — Implementation Completed

Implemented single-head and multi-head self-attention mechanisms in PyTorch.

**Implementation details:**

- Generated Query, Key, and Value representations using separate `nn.Linear` layers.
- Calculated attention scores using Query-Key dot products.
- Applied scaling using the square root of the head dimension.
- Implemented causal masking to prevent tokens from attending to future positions.
- Applied softmax to obtain attention weights.
- Calculated contextual representations through weighted aggregation of Value vectors.
- Created multiple independent attention heads using `nn.ModuleList`.
- Concatenated the outputs of multiple heads.
- Applied a learnable output projection to combine information from the heads.

**Current test configuration:**
- `batch_size = 4`
- `block_size = 8`
- `n_embd = 32`
- `num_heads = 4`
- `head_size = 8`

**Output shape:**

```text
Input:                  [4, 8, 32]
Individual head output: [4, 8, 8]
Concatenated output:    [4, 8, 32]
Projected output:       [4, 8, 32]
```

**Key learning:** Understood how self-attention computes relationships between tokens, aggregates contextual information, and combines multiple attention heads to produce richer token representations.

*Next steps:* Residual connections, dropout, layer normalization, and feed-forward networks before assembling the complete Transformer block.

## Future Goals

- Complete the Transformer architecture.
- Understand the internal workings of GPT-style language models.
- Train a GPT model on a text corpus.
- Experiment with model configurations and text generation.