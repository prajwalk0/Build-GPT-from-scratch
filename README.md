# Build GPT from Scratch

A hands-on implementation of a GPT-style language model using Python and PyTorch, exploring the core concepts behind Large Language Models (LLMs) through practical implementation.

## Objective

The goal of this project is to understand how GPT-style language models work internally by building one from scratch. The implementation focuses on the fundamental components of modern LLMs, including tokenization, embeddings, self-attention, Transformer architecture, model training, and autoregressive text generation.

## Project Roadmap

- [x] Set up project environment and dataset
- [x] Implement character-level tokenization
- [x] Prepare training and validation datasets
- [x] Implement random batch generation
- [ ] Build a Bigram Language Model
- [ ] Implement model training and evaluation
- [ ] Implement autoregressive text generation
- [ ] Understand and implement self-attention
- [ ] Build multi-head attention
- [ ] Implement feed-forward networks
- [ ] Add residual connections and layer normalization
- [ ] Assemble the Transformer architecture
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
- Self-attention and multi-head attention
- Transformer blocks
- Loss calculation and optimization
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

### 2. Bigram Language Model — In Progress