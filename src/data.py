from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import requests
import torch

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
TINYSTORIES_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-{split}.txt"

DATASETS = ("shakespeare_char", "tinystories")


# Tokenizers (Char and tiktoken)
class CharTokenizer:
    def __init__(self, chars: list[str]) -> None:
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)


class TiktokenTokenizer:
    def __init__(self, name: str = "gpt2") -> None:
        import tiktoken

        self.enc = tiktoken.get_encoding(name)
        self.eot = self.enc.eot_token

    @property
    def vocab_size(self) -> int:
        return self.enc.n_vocab

    def encode(self, s: str) -> list[int]:
        return self.enc.encode_ordinary(s)

    def decode(self, ids) -> str:
        return self.enc.decode(list(ids))


def load_tokenizer(meta: dict):
    if meta["tokenizer"] == "char":
        return CharTokenizer(meta["char"])

    return TiktokenTokenizer(meta["tokenizer"].removeprefix("tiktoken:"))


# Preparation
def _download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)

        tmp.rename(dest)
    return dest


def prepare_shakespeare_char(root: Path) -> None:
    out = root / "shakespeare_char"
    text = _download(SHAKESPEARE_URL, out / "input.txt").read_text(encoding="utf-8")
    tok = CharTokenizer(sorted(set(text)))
    n = int(0.9 * len(text))
    train, val = text[:n], text[n:]
    np.array(tok.encode(train), dtype=np.uint16).tofile(out / "train.bin")
    np.array(tok.encode(val), dtype=np.uint16).tofile(out / "val.bin")
    meta = {
        "tokenizer": "char",
        "chars": tok.chars,
        "vocab_size": tok.vocab_size,
        "bytes_per_token": len(val.encode("utf-8")) / len(val),
    }
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"shakespeare_char: train {len(train):,} tokens, val {len(val):,} tokens")


def _tokenize_stories(
    path: Path, out_bin: Path, tok: TiktokenTokenizer, max_tokens: int | None
) -> tuple[int, int]:
    """Reads TinyStories in streaming mode (histories separated by <|endoftext|>) and writes uint16"""

    n_tokens = n_bytes = 0
    buf: list[str] = []
    with open(path, encoding="utf-8") as f, open(out_bin, "wb") as fout:

        def flush():
            nonlocal n_tokens, n_bytes
            for story in "".join(buf).split("<|endoftext|>"):
                story = story.strip()
                if not story:
                    continue
                ids = tok.encode(story) + [tok.eot]
                np.array(ids, dtype=np.uint16).tofile(fout)
                n_tokens += len(ids)
                n_bytes += len(story.encode("utf-8"))
            buf.clear()

        for line in f:
            buf.append(line)
            if len(buf) >= 20_000 and "<|endoftext|>" in line:
                flush()
                if max_tokens and n_tokens >= max_tokens:
                    break
        if buf:
            flush()
    return n_tokens, n_bytes


def prepare_tinystories(root: Path, max_train_tokens: int | None = None) -> None:
    out = root / "tinystories"
    tok = TiktokenTokenizer("gpt2")
    stats = {}
    for split, fname in (("val", "valid"), ("train", "train")):
        txt = _download(TINYSTORIES_URL.format(split=fname), out / f"{fname}.txt")
        limit = max_train_tokens if split == "train" else None
        stats[split] = _tokenize_stories(txt, out / f"{split}.bin", tok, limit)
        print(f"tinystories {split}: {stats[split][0]:,} tokens")
    vt, vb = stats["val"]
    meta = {
        "tokenizer": "tiktoken:gpt2",
        "vocab_size": tok.vocab_size,
        "bytes_per_token": vb / vt,
    }
    (out / "meta.json").write_text(json.dumps(meta))


# Batch loaders
class TokenData:
    """Contiguous random windows from a memmap. The validation uses a fixed windows."""

    def __init__(self, data_dir: str | Path, dataset: str):
        self.dir = Path(data_dir) / dataset
        if not (self.dir / "meta.json").exists():
            raise FileNotFoundError(
                f"No existe {self.dir}/meta.json. Execute: python -m llmlab.data {dataset}"
            )
        self.meta = json.loads((self.dir / "meta.json").read_text())

    def _arr(self, split: str) -> np.memmap:
        # It reopens in each call: avoids the memory leak known in memmap in large loops.
        return np.memmap(self.dir / f"{split}.bin", dtype=np.uint16, mode="r")

    def get_batch(
        self,
        split: str,
        batch_size: int,
        block_size: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """(batch_size, block_size) ids. HF convention: is used as input_ids and as labels.
        The model displaces internally (the position t predicts the token t+1)"""
        arr = self._arr(split)
        starts = torch.randint(
            len(arr) - block_size, (batch_size,), generator=generator
        ).tolist()
        return torch.stack(
            [torch.from_numpy(arr[i : i + block_size].astype(np.int64)) for i in starts]
        )

    def fixed_val_batches(
        self, n_batches: int, batch_size: int, block_size: int, seed: int = 0
    ):
        """Always the same windows: val_loss is comparable between evals and runs"""
        g = torch.Generator().manual_seed(seed)
        return [
            self.get_batch("val", batch_size, block_size, generator=g)
            for _ in range(n_batches)
        ]


def main():
    p = argparse.ArgumentParser(description="Download and tokenize a dataset")
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("--data-dir", default="data")
    p.add_argument(
        "--max-train-tokens",
        type=int,
        default=None,
        help="Train tokens limit (Complete TinyStories is ~0.5B tokens)",
    )
    a = p.parse_args()
    root = Path(a.data_dir)
    if a.dataset == "shakespeare_char":
        prepare_shakespeare_char(root)
    else:
        prepare_tinystories(root, a.max_train_tokens)


if __name__ == "__main__":
    main()
