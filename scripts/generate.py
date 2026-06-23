import argparse
import os
from dataclasses import dataclass

import torch
# import tiktoken

from nanogpt.gpt2 import GPT2, GPTConfig
from nanogpt.bpe import BPE


@dataclass
class GenerateConfig:
    # Input
    prompt: str = "Once upon a time, there was a little girl named Lily. "
    max_new_tokens: int = 64
    num_return_sequences: int = 4
    top_k: int = 50

    # Model
    vocab_size: int = 50304
    block_size: int = 2048
    model_dir: str = "artifacts/checkpoints"
    tokenizer_dir: str = "artifacts/tokenizer"
    model_name: str = "gpt2-wxs-bpe"


def build_tokenizer(cfg: GenerateConfig) -> BPE:
    tokenizer = BPE()
    tokenizer.load(load_dir=cfg.tokenizer_dir)
    return tokenizer


def load_model(cfg: GenerateConfig, device: torch.device) -> GPT2:
    model = GPT2(GPTConfig(vocab_size=cfg.vocab_size, block_size=cfg.block_size))
    checkpoint_path = os.path.join(cfg.model_dir, cfg.model_name + ".pt")
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def prepare_input(
    tokenizer: BPE, cfg: GenerateConfig, device: torch.device
) -> torch.Tensor:
    tokens = tokenizer.encode(cfg.prompt)
    tokens = torch.tensor(tokens, dtype=torch.long, device=device)
    tokens = tokens.unsqueeze(0).repeat(cfg.num_return_sequences, 1)
    ids = tokens.to(device)
    return ids


def main():
    parse = argparse.ArgumentParser(description="Train GPT2.")
    parse.add_argument("--prompt", type=str, default=None)
    parse.add_argument("--max_new_tokens", type=int, default=64)
    parse.add_argument("--num_return_sequences", type=int, default=4)
    parse.add_argument("--top_k", type=int, default=50)
    parse.add_argument("--vocab_size", type=int, default=16384)
    parse.add_argument("--block_size", type=int, default=2048)
    parse.add_argument("--model_dir", type=str, default="artifacts/checkpoints")
    parse.add_argument("--tokenizer_dir", type=str, default="artifacts/tokenizer")
    parse.add_argument("--model_name", type=str, default="gpt2-wxs-bpe")
    args = parse.parse_args()

    kwargs = {k: v for k, v in vars(args).items() if v is not None}
    cfg = GenerateConfig(**kwargs)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # tokenizer = tiktoken.get_encoding("gpt2")
    tokenizer = build_tokenizer(cfg)
    model = load_model(cfg, device)

    eot_token = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

    ids = prepare_input(tokenizer, cfg, device)
    ids = model.generate(ids, max_new_length=cfg.max_new_tokens, top_k=cfg.top_k)

    for tokens in ids:
        token_list = tokens.tolist()
        if eot_token in token_list:
            token_list = token_list[: token_list.index(eot_token)]
        decode = tokenizer.decode(token_list)
        print(decode)
        print("-" * 80)


if __name__ == "__main__":
    main()
