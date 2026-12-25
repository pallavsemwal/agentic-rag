"""Models that judge whether a source supports an answer.

`ClaimChecker` reads one sentence of the answer and one passage at a time (MiniCheck).
`SpanChecker` reads the question, all passages and the answer together and marks the unsupported
words (LettuceDetect). Both return the probability that the text is supported, from 0 to 1.

Neither is used to answer questions: step 6 found them near chance on our real errors. They stay
here so that rag-checks can repeat that test.
"""

import re
from collections.abc import Sequence

import numpy as np
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification

from ..search.neural import Model
from .checks import claims
from .passages import Passage

MINICHECK = ("lytang/MiniCheck-DeBERTa-v3-Large", "2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb")
LETTUCEDETECT = (
    "KRLabsOrg/lettucedect-large-modernbert-en-v1",
    "22296c700ef0ba4ab3e5c9afffa0185caaf61e52",
)
WINDOW = 400  # tokens of a passage read at once, as in MiniCheck's own code
MAX_TOKENS = 4096  # LettuceDetect's default


def windows(lengths: Sequence[int], limit: int) -> list[slice]:
    """Consecutive pieces joined up to `limit` tokens. A longer piece stands alone."""
    result, start, total = [], 0, 0
    for i, length in enumerate(lengths):
        if i > start and total + length > limit:
            result.append(slice(start, i))
            start, total = i, 0
        total += length
    return result + [slice(start, len(lengths))] if lengths else []


class ClaimChecker(Model):
    name = "minicheck-deberta-v3-large"

    def __init__(self, budget: int = 4_000):
        super().__init__(MINICHECK, AutoModelForSequenceClassification, "right", budget)

    def pairs(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """Probability that each (source, claim) source supports its claim."""
        texts = [f"{source}{self.tokenizer.sep_token}{claim}" for source, claim in pairs]
        encoded = self.tokenizer(texts, truncation=True, max_length=2048)["input_ids"]
        return self.run(encoded, lambda b: self.model(**b).logits.float().softmax(-1)[:, 1])

    def split(self, passage: Passage) -> list[str]:
        """The passage in windows, each under its heading, which names the document."""
        pieces = [s for s in re.split(r"(?<=[.!?])\s+|\n+", passage.text) if s.strip()]
        if not pieces:
            return [passage.heading]
        ids = self.tokenizer(pieces, add_special_tokens=False)["input_ids"]
        return [
            f"{passage.heading}\n" + " ".join(pieces[w])
            for w in windows([len(i) for i in ids], WINDOW)
        ]

    def score(self, answer: str, passages: Sequence[Passage]) -> list[tuple[str, float]]:
        """Each sentence of the answer with the support of its best window."""
        sentences = claims(answer)
        sources = [w for p in passages for w in self.split(p)]
        if not sources or not sentences:
            return [(s, 0.0) for s in sentences]
        scores = self.pairs([(source, s) for s in sentences for source in sources])
        best = scores.reshape(len(sentences), len(sources)).max(axis=1)
        return [(s, float(b)) for s, b in zip(sentences, best, strict=True)]


class SpanChecker(Model):
    name = "lettucedetect-large-v1"

    def __init__(self, budget: int = MAX_TOKENS):
        super().__init__(LETTUCEDETECT, AutoModelForTokenClassification, "right", budget)

    def tokens(self, question: str, passages: Sequence[Passage], answer: str) -> list:
        """(start, end, support) for every token of the answer."""
        shown = "\n".join(f"passage {i}: {p.searchable}" for i, p in enumerate(passages, 1))
        prompt = (
            f"Briefly answer the following question:\n{question}\nBear in mind that your response "
            f"should be strictly based on the following {len(passages)} passages:\n{shown}\nIn case "
            "the passages do not contain the necessary information to answer the question, please "
            'reply with: "Unable to answer based on given passages."\noutput:'
        )
        encoded = self.tokenizer(
            prompt,
            answer,
            truncation="only_first",
            max_length=MAX_TOKENS,
            return_offsets_mapping=True,
        )
        ids = encoded["input_ids"]
        places = [
            (i, *encoded["offset_mapping"][i])
            for i, part in enumerate(encoded.sequence_ids())
            if part == 1
        ]
        made_up = self.run([ids], lambda b: self.model(**b).logits.float().softmax(-1)[..., 1])[0]
        return [(start, end, 1 - float(made_up[i])) for i, start, end in places if end > start]

    def score(self, question: str, passages: Sequence[Passage], answer: str) -> float:
        """Support of the least supported token."""
        return min((s for _, _, s in self.tokens(question, passages, answer)), default=0.0)
