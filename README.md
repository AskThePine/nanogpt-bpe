# nanogpt-bpe

---

A from-scratch GPT-2 implementation for training and text generation. The Byte-Level BPE tokenizer is adapted from the GPT-2 source, and the model architecture references [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt).

---

## Project Structure

```
nanogpt/
├── src/nanogpt/               
│   ├── bpe.py                 # BPE tokenizer
│   ├── gpt2.py                # GPT-2 model
│   └── dataloader.py          # Distributed data loader
├── scripts/                   
│   ├── download_dataset.py    # Download training data
│   ├── bpe_train.py           # Train tokenizer
│   ├── train.py               # Train model
│   └── generate.py            # Text generation
├── data/                      # Training data
└── artifacts/                 # Artifacts
```


## Install

```bash
# Core dependencies
pip install -e .

# Full dependencies (includes dataset download & pretrained weights)
pip install -e ".[full]"
```

## Quick Start
### Download training data

```bash
python scripts/download_dataset.py --split train --out_file train.txt --max_rows 500000
python scripts/download_dataset.py --split validation --out_file valid.txt
```

Uses the TinyStories dataset — ~2.2 million short English stories, ideal for lightweight training and experimentation.

### Train tokenizer

```bash
python scripts/bpe_train.py --num_merges 16000
```

Vocab size = 256 (base bytes) + 16000 (merges) + 1 (special token) = 16257.

### Train model

```bash
# Single GPU
python scripts/train.py --max_steps 200

# Multi-GPU (DDP)
torchrun --nproc_per_node=4 scripts/train.py --max_steps 200
```

All tunable parameters are in the `TrainConfig` class in `scripts/train.py`, or run `--help`.

### Generate text

```bash
python scripts/generate.py --prompt "Once upon a time" --max_new_tokens 64
```



## Acknowledgements

- GPT-2 model architecture & BPE algorithm referenced from [openai/gpt-2](https://github.com/openai/gpt-2) (MIT License)
- Model structure & training pipeline referenced from [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt) (MIT License)
