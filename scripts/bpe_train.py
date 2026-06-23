import argparse

from nanogpt.bpe import BPE


def main():
    parser = argparse.ArgumentParser(description="Train BPE.")
    parser.add_argument(
        "--train_data_path", type=str, default="data/train.txt", help="Train data path."
    )
    parser.add_argument("--num_merges", type=int, default=16000, help="BPE merge nums.")
    parser.add_argument(
        "--save_dir",
        type=str,
        default="artifacts/tokenizer/",
        help="BPE save directory.",
    )
    args = parser.parse_args()

    bpe = BPE()
    bpe.train(text_path=args.train_data_path, num_merges=args.num_merges)
    bpe.save(save_dir=args.save_dir)


if __name__ == "__main__":
    main()
