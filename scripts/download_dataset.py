import argparse
import os
import gc
from datasets import load_dataset

from tqdm import tqdm


def download(args: argparse.Namespace):
    """
    Download TinyStories from HuggingFace and save as a plain-text file.

    Uses datasets.load_dataset(streaming=True) for lazy, line-by-line iteration.
    Each row's "text" field is written as one line to the output file.
    """
    dataset = load_dataset("roneneldan/TinyStories", split=args.split, streaming=True)
    if args.max_rows is not None:
        dataset = dataset.take(args.max_rows)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, args.out_file)

    row_count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for item in tqdm(dataset, unit="rows", desc="Downloading"):
            f.write(item["text"] + "\n")
            row_count += 1

    size_mb = os.stat(out_path).st_size / 1024 / 1024
    print(f"Saved {row_count} rows ({size_mb:.2f} MB) to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Download TinyStories dataset using the datasets library."
    )
    parser.add_argument(
        "--split", type=str, default="train", choices=["train", "validation"]
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="data",
        help="Output directory.",
    )
    parser.add_argument(
        "--out_file",
        type=str,
        default="input.txt",
        help="Output filename under directory.",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Max rows to download. Default: all.",
    )
    args = parser.parse_args()

    download(args)

    gc.collect()


if __name__ == "__main__":
    main()
