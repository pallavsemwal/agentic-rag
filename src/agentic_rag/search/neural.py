"""Embedding models and rerankers, and a batch job that runs them on a machine with a GPU.

This file needs only torch, transformers and numpy, so it can be copied to a GPU machine alone:

    python neural.py <job folder>

The job folder holds one folder per test set, written by `rag-neural-job`. Finished parts are kept,
so a stopped job continues where it was.
"""

import json
import lzma
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

TASK = "Given a web search query, retrieve relevant passages that answer the query"
EMBEDDERS = {
    "qwen3-embedding-0.6b": (
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    ),
    "bge-m3": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"),
}
RERANKERS = {
    "qwen3-reranker-0.6b": (
        "Qwen/Qwen3-Reranker-0.6B",
        "e61197ed45024b0ed8a2d74b80b4d909f1255473",
    ),
    "bge-reranker-v2-m3": (
        "BAAI/bge-reranker-v2-m3",
        "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    ),
}
MAX_TOKENS = 1024  # longest input, for a passage or a query and passage together


def device_and_type() -> tuple[str, torch.dtype]:
    if not torch.cuda.is_available():
        # Without these instructions a CPU emulates bfloat16, about 10 times slower.
        info = Path("/proc/cpuinfo")
        flags = info.read_text() if info.exists() else ""
        fast = "avx512_bf16" in flags or "amx_bf16" in flags
        return "cpu", torch.bfloat16 if fast else torch.float32
    return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def batches(lengths: Sequence[int], budget: int) -> Iterator[list[int]]:
    """Group inputs of similar length, so that little of each batch is padding."""
    batch: list[int] = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        longest = lengths[batch[0]] if batch else lengths[i]
        if batch and longest * (len(batch) + 1) > budget:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


class Model:
    """A tokenizer, a model on the best device, and batching that survives a full GPU."""

    def __init__(self, repo: tuple[str, str], kind, side: str, budget: int):
        name, revision = repo
        self.device, dtype = device_and_type()
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, padding_side=side)
        self.model = kind.from_pretrained(name, revision=revision, dtype=dtype)
        self.model = self.model.to(self.device).eval()
        self.budget = budget

    @torch.inference_mode()
    def run(self, inputs: list[list[int]], step) -> np.ndarray:
        results: list = [None] * len(inputs)
        for batch in batches([len(x) for x in inputs], self.budget):
            for part, values in self._attempt(inputs, batch, step):
                for i, value in zip(part, values, strict=True):
                    results[i] = value
        return np.stack(results)

    def _attempt(self, inputs, batch, step):
        try:
            padded = self.tokenizer.pad(
                {"input_ids": [inputs[i] for i in batch]}, return_tensors="pt"
            )
            return [(batch, step(padded.to(self.device)).float().cpu().numpy())]
        except RuntimeError as e:  # a full GPU raises one of several types
            if "out of memory" not in str(e) or len(batch) == 1:
                raise
        torch.cuda.empty_cache()
        half = len(batch) // 2
        first = self._attempt(inputs, batch[:half], step)
        return first + self._attempt(inputs, batch[half:], step)


class Embedder(Model):
    def __init__(self, name: str, budget: int = 16_000):
        self.name = name
        self.last_token = name.startswith("qwen3")  # BGE-M3 uses the first token instead
        side = "left" if self.last_token else "right"
        super().__init__(EMBEDDERS[name], AutoModel, side, budget)

    def passages(self, texts: Sequence[str]) -> np.ndarray:
        """Unit vectors, so a dot product is the cosine."""

        def step(batch):
            state = self.model(**batch).last_hidden_state[:, -1 if self.last_token else 0]
            return torch.nn.functional.normalize(state.float(), dim=-1)

        encoded = self.tokenizer(list(texts), truncation=True, max_length=MAX_TOKENS)
        return self.run(encoded["input_ids"], step)

    def queries(self, texts: Sequence[str]) -> np.ndarray:
        if self.last_token:
            texts = [f"Instruct: {TASK}\nQuery:{t}" for t in texts]
        return self.passages(texts)


class Reranker(Model):
    """Reads a query and a passage together and returns one relevance score."""

    def __init__(self, name: str, budget: int = 12_000):
        self.name, self.generative = name, name.startswith("qwen3")
        if not self.generative:
            super().__init__(RERANKERS[name], AutoModelForSequenceClassification, "right", budget)
            return
        super().__init__(RERANKERS[name], AutoModelForCausalLM, "left", budget)
        self.yes, self.no = self.tokenizer.convert_tokens_to_ids(["yes", "no"])
        head = (
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
            'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
            "<|im_end|>\n<|im_start|>user\n"
        )
        tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.head = self.tokenizer.encode(head, add_special_tokens=False)
        self.tail = self.tokenizer.encode(tail, add_special_tokens=False)

    def _yes_or_no(self, batch) -> torch.Tensor:
        logits = self.model(**batch, logits_to_keep=1).logits[:, -1]
        return (logits[:, self.yes] - logits[:, self.no])[:, None]

    def _one_score(self, batch) -> torch.Tensor:
        return self.model(**batch).logits

    def score(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        if self.generative:
            texts = [f"<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {d}" for q, d in pairs]
            room = MAX_TOKENS - len(self.head) - len(self.tail)
            encoded = self.tokenizer(texts, truncation=True, max_length=room)["input_ids"]
            inputs = [[*self.head, *ids, *self.tail] for ids in encoded]
            return self.run(inputs, self._yes_or_no)[:, 0]
        encoded = self.tokenizer(
            [q for q, _ in pairs],
            [d for _, d in pairs],
            truncation="only_second",
            max_length=MAX_TOKENS,
        )
        return self.run(encoded["input_ids"], self._one_score)[:, 0]


def nearest(queries: np.ndarray, passages: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact search: positions and cosines of the best k passages for each query."""
    order, best = [], []
    for start in range(0, len(queries), 64):
        scores = queries[start : start + 64].astype(np.float32) @ passages.T
        top = np.argpartition(-scores, min(k, scores.shape[1] - 1), axis=1)[:, :k]
        values = np.take_along_axis(scores, top, axis=1)
        rank = np.argsort(-values, axis=1, kind="stable")
        order.append(np.take_along_axis(top, rank, axis=1))
        best.append(np.take_along_axis(values, rank, axis=1))
    return np.concatenate(order), np.concatenate(best)


def embed(embedder: Embedder, texts: list[str], folder: Path, part: int = 10_000) -> np.ndarray:
    folder.mkdir(parents=True, exist_ok=True)
    started, parts = time.time(), []
    for start in range(0, len(texts), part):
        path = folder / f"part-{start:08}.npy"
        if not path.exists():
            vectors = embedder.passages(texts[start : start + part]).astype(np.float16)
            unfinished = path.with_suffix(".tmp.npy")
            np.save(unfinished, vectors)
            unfinished.replace(path)
            done = min(start + part, len(texts))
            print(f"  {done}/{len(texts)} passages, {time.time() - started:.0f} s", flush=True)
        parts.append(np.load(path))
    return np.concatenate(parts)


def embed_only(folder: Path, name: str) -> None:
    """Vectors for a whole index. One file of passages is in memory at a time."""
    out = folder / "out" / name
    out.mkdir(parents=True, exist_ok=True)
    embedder = None
    for path in sorted(folder.glob("passages-*.jsonl.xz")):
        target = out / f"part-{path.name[9:-9]}.npy"
        if target.exists():
            continue
        embedder = embedder or Embedder(name)
        with lzma.open(path, "rt", encoding="utf-8") as f:
            texts = [json.loads(line)["text"] for line in f]
        started = time.time()
        vectors = embedder.passages(texts).astype(np.float16)
        unfinished = target.with_suffix(".tmp.npy")
        np.save(unfinished, vectors)
        unfinished.replace(target)
        print(f"  {path.name}: {len(texts)} in {time.time() - started:.0f} s", flush=True)


def run_set(folder: Path) -> None:
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    if "embed" in settings:
        print(f"{folder.name}: vectors only", flush=True)
        return embed_only(folder, settings["embed"])
    ids, texts = [], []
    for path in sorted(folder.glob("passages-*.jsonl.xz")):
        with lzma.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                ids.append(row["id"])
                texts.append(row["text"])
    queries = json.loads((folder / "queries.json").read_text(encoding="utf-8"))
    found = {"bm25": json.loads((folder / "bm25.json").read_text(encoding="utf-8"))}
    out = folder / "out"
    out.mkdir(exist_ok=True)
    print(f"{folder.name}: {len(ids)} passages, {len(queries)} queries", flush=True)

    for name in EMBEDDERS:
        path = out / f"{name}.json"
        if not path.exists():
            print(f" {name}", flush=True)
            embedder = Embedder(name)
            passages = embed(embedder, texts, out / name).astype(np.float32)
            asked = embedder.queries(list(queries.values()))
            np.save(out / f"{name}-queries.npy", asked.astype(np.float32))
            order, cosine = nearest(asked, passages, settings["keep"])
            ranked = {
                q: [[ids[i], round(float(c), 5)] for i, c in zip(o, s, strict=True)]
                for q, o, s in zip(queries, order, cosine, strict=True)
            }
            path.write_text(json.dumps(ranked), encoding="utf-8")
            del embedder, passages
            torch.cuda.empty_cache()
        found[name] = json.loads(path.read_text(encoding="utf-8"))

    where = {passage_id: i for i, passage_id in enumerate(ids)}
    pairs = [
        (q, passage_id)
        for q in settings["rerank"]
        for passage_id in sorted(
            {p for run in found.values() for p, _ in run[q][: settings["depth"]]}
        )
    ]
    for name in RERANKERS:
        path = out / f"{name}.json"
        if path.exists():
            continue
        print(f" {name}: {len(pairs)} pairs", flush=True)
        reranker = Reranker(name)
        started = time.time()
        scores = reranker.score([(queries[q], texts[where[p]]) for q, p in pairs])
        seconds = time.time() - started
        table: dict[str, dict[str, float]] = {q: {} for q in settings["rerank"]}
        for (q, p), s in zip(pairs, scores, strict=True):
            table[q][p] = round(float(s), 4)
        path.write_text(json.dumps({"seconds": seconds, "scores": table}), encoding="utf-8")
        print(f"  {seconds:.0f} s", flush=True)
        del reranker
        torch.cuda.empty_cache()


def main() -> None:
    job = Path(sys.argv[1])
    where, dtype = device_and_type()
    name = torch.cuda.get_device_name() if where == "cuda" else "CPU"
    print(f"{name}, {dtype}, torch {torch.__version__}", flush=True)
    for folder in sorted(p for p in job.iterdir() if (p / "settings.json").exists()):
        run_set(folder)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
