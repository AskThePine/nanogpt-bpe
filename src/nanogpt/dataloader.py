import os

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm
# import tiktoken


class DataLoader:
    """
    Distributed data loader backed by memory-mapped binary token files.

    On first use, if `data_path` is a .txt file and no corresponding .bin exists,
    the loader encodes the text line-by-line (OOM-safe) and writes a uint16 .bin.
    Subsequent loads use np.memmap for zero-copy, on-demand paging.

    Each process reads a non-overlapping slice of the token stream, determined
    by `process_rank` and `num_processes`. When the stream is exhausted, the
    position wraps back to the process's starting offset.
    """

    def __init__(
        self,
        tokenizer,
        data_path: str,
        B: int,
        T: int,
        process_rank: int,
        num_processes,
    ):
        """
        Parameters:
            tokenizer:     Tokenizer with an encode(text) to list[int] method.
            data_path:     Path to .txt or .bin file.
            B:             Micro batch size (sequences per step).
            T:             Sequence length (tokens per sequence, a.k.a. block_size).
            process_rank:  Rank of the current process.
            num_processes: Total number of processes.
        """
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")

        bin_path = data_path.replace(".txt", ".bin")
        if not os.path.exists(bin_path):
            ids_list = []
            with open(data_path, "r", encoding="utf-8") as f:
                for line in tqdm(f, unit="rows", desc="Preprocessing"):
                    ids = tokenizer.encode(line, allowed_special={"<|endoftext|>"})
                    ids_list.extend(ids)
            ids = np.array(ids_list, dtype=np.uint16)
            ids.tofile(bin_path)
            print(f"Saved {len(ids)} tokens to {bin_path}.")

        self.tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
        print(f"{bin_path} tokens length: {len(self.tokens)}")

        self.reset()

    def reset(self):
        """Reset the read pointer to this process's starting offset."""
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self) -> tuple[Tensor]:
        """Return the next (x, y) training batch."""
        B, T = self.B, self.T
        assert self.current_position + B * T * self.num_processes + 1 <= len(
            self.tokens
        )
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        buf = torch.tensor(buf, dtype=torch.long)
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.current_position += B * T * self.num_processes
        if self.current_position + B * T * self.num_processes + 1 > len(self.tokens):
            self.current_position = B * T * self.process_rank
        return x, y
