"""cudaclaw's Python side: text matching for agents, with no dependencies and no GPU needed.

The GPU command dispatcher is the Rust crate in this repository. This package does not call it: everything here runs on
the CPU, and says so.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import urllib.request
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

__version__ = "1.2.0"
__all__ = ["CudaClaw", "Embedding", "Match", "same_request"]


@dataclass
class Embedding:
    vector: List[float]
    dim: int
    source: str


@dataclass
class Match:
    """The best candidate, and how clearly it is the best."""

    candidate: str
    similarity: float
    runner_up: Optional[str]
    margin: float


def _features(text: str) -> Dict[str, float]:
    """Words, and the three-letter pieces of words, so that `lights` and `light` still meet."""
    counts: Dict[str, float] = {}
    for word in re.findall(r"\w+", text.lower()):
        counts[f"w:{word}"] = counts.get(f"w:{word}", 0) + 1
        padded = f"<{word}>"
        pieces = [padded[i : i + 3] for i in range(len(padded) - 2)]
        for p in pieces:
            counts[f"c:{p}"] = counts.get(f"c:{p}", 0) + 1 / len(pieces)
    return counts


# Words that make a request polite and not different.
FILLER = set("a an the please kindly could can would you we i let s us hey ok okay just".split())


def same_request(query: str, candidate: str) -> bool:
    """Whether two requests say the same thing: the same words in the same order, but for politeness and a plural.

    Being close is not enough to act on. "Do not hold the haze" is very close to "hold the haze", and "delete the staging
    database" to "delete the production database". Word by word they are not the same, and spelling can tell no more.
    """

    def words(text: str) -> List[str]:
        text = text.lower().replace("\u2019", "'").replace("n't", " not")
        found = [w for w in re.findall(r"\w+", text) if w not in FILLER]
        return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in found]

    return words(query) == words(candidate) != []


class CudaClaw:
    """Hashed-feature text embeddings and similarity search.

    The vectors compare spelling, not meaning: "later lights" is close to "lights later", and not to "delay the lamps".
    They are the same in every process and on every machine.

    With ``plato_url`` (or the environment variable ``CUDACLAW_PLATO_URL``) each embedding is also reported there,
    including the start of its text. Without it nothing leaves the process.
    """

    def __init__(self, plato_url: Optional[str] = None):
        self.plato_url = plato_url or os.environ.get("CUDACLAW_PLATO_URL")
        self.has_cuda = self._check_cuda()
        self.embeddings: Dict[str, Embedding] = {}

    def _check_cuda(self) -> bool:
        """Is there an NVIDIA GPU on this machine?"""
        try:
            return subprocess.run(["nvidia-smi"], capture_output=True, timeout=5).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def generate_embedding(self, text: str, dim: int = 128) -> Embedding:
        """A unit vector for `text` (all zeroes if it has no words)."""
        vector = [0.0] * dim
        for feature, weight in _features(text).items():
            h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
            vector[(h >> 1) % dim] += weight if h & 1 else -weight
        size = math.sqrt(sum(v * v for v in vector))
        if size:
            vector = [v / size for v in vector]
        emb = Embedding(vector=vector, dim=dim, source="cpu")
        self.embeddings[text[:50]] = emb
        self._submit("Generated embedding", f"Dim: {dim}, Source: {emb.source}, Text: {text[:50]}")
        return emb

    def _cosine(self, a: str, b: str, dim: int) -> float:
        x, y = self.generate_embedding(a, dim), self.generate_embedding(b, dim)
        return sum(p * q for p, q in zip(x.vector, y.vector))

    def similarity(self, text1: str, text2: str) -> float:
        """From 0 to 1, where 1 is the same words and about 0.5 is nothing in common."""
        return (self._cosine(text1, text2, 128) + 1) / 2

    def batch_similarity(self, query: str, candidates: Iterable[str]) -> List[Dict]:
        """Every candidate with its similarity to `query`, closest first."""
        results = [{"candidate": c, "similarity": round(self.similarity(query, c), 3)} for c in candidates]
        results.sort(key=lambda r: r["similarity"], reverse=True)
        return results

    def match(
        self, query: str, candidates: Iterable[str], threshold: float = 0.6, margin: float = 0.1, loose: bool = False
    ) -> Optional[Match]:
        """The one candidate `query` means, or None if none does.

        Its words have to be the same, apart from politeness and a plural: see `same_request`. With `loose` it is enough to be
        close and clearly closer than the next. That finds more, and it also takes "earlier" for "later": use it to
        suggest, and never to act. Here similarity is the plain cosine: 1 is the same words, 0 is nothing in common.
        """
        ranked = sorted(((self._cosine(query, c, 2048), c) for c in set(candidates)), reverse=True)
        if not ranked or ranked[0][0] < threshold:
            return None
        second = ranked[1] if len(ranked) > 1 else (0.0, None)
        lead = ranked[0][0] - second[0]
        if lead < margin or not (loose or same_request(query, ranked[0][1])):
            return None
        return Match(ranked[0][1], round(ranked[0][0], 4), second[1], round(lead, 4))

    def get_device_info(self) -> Dict:
        return {
            "cuda_available": self.has_cuda,
            "embeddings_generated": len(self.embeddings),
            "total_dims": sum(e.dim for e in self.embeddings.values()),
        }

    def _submit(self, q: str, a: str) -> None:
        if not self.plato_url:
            return
        body = json.dumps({"question": q, "answer": a, "agent": "cudaclaw", "room": "cuda"}).encode()
        request = urllib.request.Request(f"{self.plato_url}/submit", data=body, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(request, timeout=5).close()
        except OSError:
            pass  # A report that does not arrive must not stop the work it is about.
