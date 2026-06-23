from collections.abc import Sequence, Mapping, Iterable
from typing import Any, AbstractSet, Literal
import regex as re
from collections import Counter
import os
import json
import functools

from tqdm import tqdm


class BPE:
    """
    Byte-Level BPE tokenizer compatible with GPT-2 tokenization.

    Core idea: map each raw byte (0-255) to a printable Unicode character,
    so the tokenizer can process arbitrary binary data as if it were text.
    Pre-tokenize via GPT-2 regex to iteratively merge the most frequent
    adjacent character pairs to encode / decode via learned merge rules.

    Attributes:
        bytes_to_unicode: 0..255 -> visible Unicode char
        unicode_to_bytes: Reverse of the above.
        pat:              Pre-tokenization regex (From GPT-2).
        special_tokens:   Optional special tokens, e.g. ["<|endoftext|>"].
        token_to_id:      Token string -> integer ID.
        id_to_token:      Integer ID -> token string.
        merge_rules:      Learned merge pairs, in training order.
        pair_ranks:       Encoding priority.
        cache:            encode_token() memoization cache.
        config:           Tokenizer metadata dict.
    """

    def __init__(self, special_tokens: Sequence[str] | None = None):
        """
        Initialize the BPE tokenizer.

        Builds the byte to Unicode mapping, compiles the pre-tokenization regex,
        and sets up empty data structures. Call train() or load() afterwards.

        Parameters:
            special_tokens: Optional special tokens. Defaults to ["<|endoftext|>"].
        """
        self.bytes_to_unicode: dict[int, str] = self._get_bytes_to_unicode_dict()
        self.unicode_to_bytes: dict[str, int] = {
            val: key for key, val in self.bytes_to_unicode.items()
        }

        # From: https://github.com/openai/gpt-2/blob/master/src/encoder.py#L53
        self.pat = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        )
        if not special_tokens:
            self.special_tokens = ["<|endoftext|>"]
        else:
            self.special_tokens = special_tokens

        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.merge_rules: list[tuple[str, str]] = []
        self.pair_ranks: dict[tuple[str, str], int] = {}
        self.cache: dict[tuple[str, ...], list[str]] = {}

        self.config: dict[str, Any] = dict(
            type="byte_level_bpe",
            version="0.2",
            author="WXS",
            special_tokens=self.special_tokens,
        )

    @functools.lru_cache()
    def _get_bytes_to_unicode_dict(self) -> dict[int, str]:
        """
        Build the byte to Unicode mapping table for the GPT-2 specification.
        From: https://github.com/openai/gpt-2/blob/master/src/encoder.py#L8-L28
        """
        unicode_bytes = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        unicodes = unicode_bytes.copy()

        cnt = 0
        for i in range(2**8):
            if i not in unicode_bytes:
                unicodes.append(2**8 + cnt)
                unicode_bytes.append(i)
                cnt += 1
        unicodes = [chr(x) for x in unicodes]

        return dict(zip(unicode_bytes, unicodes))

    def get_pair_freqs(
        self, tokens: Mapping[tuple[str, ...], int]
    ) -> Counter[tuple[str, str]]:
        """
        Count the frequency of each adjacent character pair.
        """
        pair_counts = Counter()
        for token, freq in tokens.items():
            for pair in zip(token, token[1:]):
                pair_counts[pair] += freq
        return pair_counts

    def merge(self, text: Sequence[str], top_pair: tuple[str, str]) -> list[str]:
        """
        Apply a single merge operation to a token sequence.
        """
        new_text = []
        i = 0
        while i < len(text):
            if i < len(text) - 1 and (text[i], text[i + 1]) == top_pair:
                new_text.append(text[i] + text[i + 1])
                i += 2
            else:
                new_text.append(text[i])
                i += 1
        return new_text

    def pre_tokenize(self, text: str) -> list[list[str]]:
        """
        Convert raw text into a byte-level character sequence.

        Steps:
        1. Split text into word pieces using self.pat.
        2. Encode each word piece as UTF-8 bytes.
        3. Map each byte to a visible Unicode character via bytes_to_unicode.
        """
        tokens = []
        for token in re.findall(self.pat, text):
            token = [self.bytes_to_unicode[byte] for byte in token.encode("utf-8")]
            tokens.append(token)
        return tokens

    def count_token_freqs(
        self, tokens: Iterable[Iterable[str]]
    ) -> Counter[tuple[str, ...]]:
        """
        Count the frequency of each token after pre-tokenization.
        """
        return Counter(tuple(token) for token in tokens)

    def reset(self):
        self.token_to_id.clear()
        self.id_to_token.clear()
        self.merge_rules.clear()
        self.pair_ranks.clear()
        self.cache.clear()

    def train(
        self,
        text: str | None = None,
        text_path: str | None = None,
        num_merges: int = 0,
        verbose: bool = False,
        show_progress: bool = True,
    ) -> Counter[tuple[str, ...]]:
        """
        Train BPE merge rules.

        Steps:
        1. Pre-tokenize and count token frequencies.
        2. Run num_merges iterations:
           a. Count the frequency of all adjacent character pairs.
           b. Pick the highest-frequency pair.
           c. Merge that pair in all tokens, preserving frequency weights.
           d. Record the merge rule.
        3. Call `_build_vocab()` to construct the final vocabulary.

        vocabulary size ~ 256 (base bytes) + num_merges + len(special_tokens)

        Parameters:
            text:          Training corpus (a single string).
            text_path:     Training data path.
            num_merges:    Number of BPE merge operations.
            verbose:       If True, print each merge step.
            show_progress: If True, display a tqdm progress bar.

        Returns:
            The final token frequency table.
        """
        if text is None and text_path is None:
            raise ValueError("Either text or text_path must be provided.")
        if text is not None and text_path is not None:
            raise ValueError("text and text_path are mutually exclusive.")
        if num_merges < 0:
            raise ValueError("num_merges must be non-negative.")

        self.reset()
        self.config["num_merges"] = num_merges
        token_freqs: Counter[tuple[str, ...]] = Counter()

        if text is not None:
            tokens = self.pre_tokenize(text)
            token_freqs = self.count_token_freqs(tokens)
        else:
            with open(text_path, "r", encoding="utf-8") as f:
                lines = f
                if show_progress:
                    lines = tqdm(lines, desc="Pre-tokenizing", unit="lines")
                for line in lines:
                    tokens = self.pre_tokenize(line)
                    token_freqs.update(self.count_token_freqs(tokens))

        iterator = range(num_merges)
        if show_progress:
            iterator = tqdm(
                iterator, total=num_merges, desc="Training BPE", unit="merge"
            )
        for i in iterator:
            new_token_freqs: Counter[tuple[str, ...]] = Counter()
            pair_counts = self.get_pair_freqs(token_freqs)
            if not pair_counts:
                break
            top_pair, top_count = max(pair_counts.items(), key=lambda x: (x[1], x[0]))

            for token, freq in token_freqs.items():
                token = self.merge(list(token), top_pair)
                token = tuple(token)
                new_token_freqs[token] += freq
            token_freqs = new_token_freqs

            self.merge_rules.append(top_pair)
            if verbose:
                print(f"step: {i:4d}, merge: {top_pair}, freq={top_count}")
        self._build_vocab()

        return token_freqs

    def _build_vocab(self):
        """
        Build the complete vocabulary from base bytes, merge rules, and special tokens.

        ID assignment order:
        ```
        0..255         — base byte to Unicode characters
        256..256+N     — merged tokens
        256+N..256+N+S — special tokens
        ```

        Also populates pair_ranks: earlier merges get higher priority (lower rank).
        """
        vocab_list = list(self.bytes_to_unicode.values())
        for rule in self.merge_rules:
            vocab_list.append("".join(rule))
        vocab_list.extend(self.special_tokens)
        self.token_to_id = {token: idx for idx, token in enumerate(vocab_list)}
        self.id_to_token = {idx: token for idx, token in enumerate(vocab_list)}
        self.pair_ranks = {pair: idx for idx, pair in enumerate(self.merge_rules)}

    def save(
        self,
        save_dir: str = ".",
        vocab_path: str = "vocab.json",
        merges_path: str = "merges.txt",
        config_path: str = "tokenizer_config.json",
    ):
        """
        Save the trained tokenizer to disk.

        Produces three files under `save_dir`:
        - `vocab.json`:            token to id mapping.
        - `merges.txt`:            merge rules.
        - `tokenizer_config.json`: tokenizer metadata.

        Parameters:
            save_dir:    Output directory.
            vocab_path:  Vocab JSON filename.
            merges_path: Merges text filename.
            config_path: Config JSON filename.
        """
        if not self.token_to_id:
            raise ValueError("vocab is empty. Please call train() before save().")
        if save_dir is None:
            save_dir = "."
        os.makedirs(save_dir, exist_ok=True)

        with open(os.path.join(save_dir, vocab_path), "w", encoding="utf-8") as f:
            json.dump(self.token_to_id, f, ensure_ascii=False, indent=2)

        with open(os.path.join(save_dir, merges_path), "w", encoding="utf-8") as f:
            f.write(f"#version: {self.config['version']}\n")
            for first, second in self.merge_rules:
                f.write(f"{first} {second}\n")

        with open(os.path.join(save_dir, config_path), "w", encoding="utf-8") as f:
            json.dump(self.config, f, ensure_ascii=False, indent=2)

    def load(
        self,
        load_dir: str = ".",
        vocab_path: str = "vocab.json",
        merges_path: str = "merges.txt",
        config_path: str = "tokenizer_config.json",
    ):
        """
        Load a previously saved tokenizer from disk.

        Reconstructs token_to_id, id_to_token, merge_rules, pair_ranks,
        and config from the three saved files.

        Parameters:
            load_dir:    Directory containing the tokenizer files.
            vocab_path:  Vocab JSON filename.
            merges_path: Merges text filename.
            config_path: Config JSON filename.
        """
        self.reset()
        with open(os.path.join(load_dir, vocab_path), "r", encoding="utf-8") as f:
            self.token_to_id = json.load(f)
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}

        with open(os.path.join(load_dir, merges_path), "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                self.merge_rules.append(tuple(line.split(" ")))

        with open(os.path.join(load_dir, config_path), "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.special_tokens = self.config.get("special_tokens", self.special_tokens)

        self.pair_ranks = {pair: idx for idx, pair in enumerate(self.merge_rules)}

    def get_pairs(self, token: Sequence[str]) -> set[tuple[str, str]]:
        """
        Return the set of all adjacent character pairs in a token sequence.
        """
        return set(zip(token, token[1:]))

    def encode_token(self, token: Sequence[str]) -> list[str]:
        """
        Apply learned BPE merge rules to a single pre-tokenized word token.

        Steps:
        1. Find all adjacent character pairs in the token.
        2. Select the pair with the lowest rank.
        3. Merge it and repeat until no known merge rules remain.
        4. Cache the result in `self.cache`.
        """
        cache_key = tuple(token)
        if cache_key in self.cache:
            return self.cache[cache_key]

        pairs = self.get_pairs(token)
        if not pairs:
            return token

        while True:
            best_pair = min(
                pairs, key=lambda pair: self.pair_ranks.get(pair, float("inf"))
            )
            if best_pair not in self.pair_ranks:
                break
            token = self.merge(token, best_pair)
            if len(token) == 1:
                break
            else:
                pairs = self.get_pairs(token)

        self.cache[cache_key] = token
        return token

    def encode_ordinary(self, text: str) -> list[int]:
        """
        Ordinary encoding (without special token handling).
        """
        token_ids = []
        for token in self.pre_tokenize(text):
            for item in self.encode_token(token):
                token_ids.append(self.token_to_id[item])
        return token_ids

    def encode(
        self, text: str, allowed_special: AbstractSet[str] | Literal["all"] = set()
    ) -> list[int]:
        """
        Encode a string into token IDs.

        Steps:
        1. Build a regex from allowed special tokens.
        2. Split text by the regex.
           a. Special-token fragments: direct ID lookup.
           b. Ordinary fragments:      call `encode_ordinary()` to encoding.
        """
        if not self.token_to_id:
            raise ValueError(
                "vocab is empty. Please call train() or load() before encode()."
            )
        if allowed_special == "all":
            allowed_special = self.special_tokens_set
        else:
            allowed_special = allowed_special
        disallowed_special = self.special_tokens_set - allowed_special

        for special_token in disallowed_special:
            if special_token in text:
                raise ValueError(
                    f"Encountered special token {special_token!r} in text.\n"
                    f"Pass allowed_special={{'{special_token}'}} "
                    f"or allowed_special='all' to encode it as a special token."
                )
        if not allowed_special:
            return self.encode_ordinary(text)

        pattern = (
            "("
            + "|".join(
                re.escape(token)
                for token in sorted(allowed_special, key=len, reverse=True)
            )
            + ")"
        )
        token_ids = []
        for part in re.split(pattern, text):
            if part == "":
                continue
            if part in allowed_special:
                token_ids.append(self.token_to_id[part])
            else:
                token_ids.extend(self.encode_ordinary(part))
        return token_ids

    def decode(self, token_ids: Iterable[int], errors="replace") -> str:
        """
        Decode a list of token IDs back to a string.

        Parameters:
            token_ids: Iterable of integer token IDs.
            errors:    UTF-8 decode error handling: "strict" / "replace" / "ignore".

        Returns:
            str: The decoded string.
        """
        if not self.id_to_token:
            raise ValueError(
                "vocab is empty. Please call train() or load() before decode()."
            )

        byte_buffer = []
        text_list = []
        for idx in token_ids:
            if idx not in self.id_to_token:
                raise ValueError(f"Unknown token id: {idx}.")
            token = self.id_to_token[idx]
            if token in self.special_tokens_set:
                if byte_buffer:
                    text_list.append(bytes(byte_buffer).decode("utf-8", errors=errors))
                    byte_buffer.clear()
                text_list.append(token)
                continue
            for ch in token:
                byte_buffer.append(self.unicode_to_bytes[ch])
        if byte_buffer:
            text_list.append(bytes(byte_buffer).decode("utf-8", errors=errors))

        return "".join(text_list)

    @property
    def special_tokens_set(self) -> set[str]:
        return set(self.special_tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def eot_token_id(self) -> int:
        return self.token_to_id["<|endoftext|>"]
