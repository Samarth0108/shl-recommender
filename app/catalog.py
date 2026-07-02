from __future__ import annotations
import json
import re
import os
from dataclasses import dataclass
from typing import List, Dict, Optional
from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-zA-Z0-9\+\#\.]+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


@dataclass
class CatalogItem:
    id: str
    name: str
    url: str
    test_type: str
    test_type_label: str
    description: str
    job_levels: List[str]
    duration_minutes: int
    remote_testing: bool
    adaptive_irt: bool
    keywords: List[str]

    def corpus_text(self) -> str:
        return " ".join([
            self.name, self.description, self.test_type_label,
            " ".join(self.job_levels), " ".join(self.keywords),
        ])

    def to_recommendation(self) -> Dict[str, str]:
        return {"name": self.name, "url": self.url, "test_type": self.test_type}


class Catalog:
    """Loads the SHL individual-test-solutions snapshot and exposes BM25 retrieval
    plus exact/fuzzy name lookup for comparisons. This is the single source of
    truth for every URL/name the agent is allowed to output -- nothing outside
    this list is ever surfaced to the user.
    """

    def __init__(self, path: Optional[str] = None):
        path = path or os.path.join(os.path.dirname(__file__), "..", "data", "catalog.json")
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.items: List[CatalogItem] = [CatalogItem(**r) for r in raw]
        self.by_id = {it.id: it for it in self.items}
        self._tokenized = [_tokenize(it.corpus_text()) for it in self.items]
        self.bm25 = BM25Okapi(self._tokenized)

    def search(self, query: str, top_k: int = 15,
               test_types: Optional[List[str]] = None,
               max_duration: Optional[int] = None,
               remote_only: bool = False,
               adaptive_only: bool = False) -> List[CatalogItem]:
        tokens = _tokenize(query)
        if not tokens:
            scores = [0.0] * len(self.items)
        else:
            scores = self.bm25.get_scores(tokens)
        ranked = sorted(zip(self.items, scores), key=lambda x: x[1], reverse=True)

        results = []
        for item, score in ranked:
            if test_types and item.test_type not in test_types:
                continue
            if max_duration and item.duration_minutes and item.duration_minutes > max_duration:
                continue
            if remote_only and not item.remote_testing:
                continue
            if adaptive_only and not item.adaptive_irt:
                continue
            results.append(item)
            if len(results) >= top_k:
                break
        # Fallback: if filters wiped everything out, relax and return best lexical matches
        if not results:
            results = [it for it, _ in ranked[:top_k]]
        return results

    def find_by_name(self, name: str) -> Optional[CatalogItem]:
        name_l = name.strip().lower()
        for it in self.items:
            if it.name.lower() == name_l:
                return it
        # loose contains match
        for it in self.items:
            if name_l in it.name.lower() or it.name.lower() in name_l:
                return it
        return None

    def all_names(self) -> List[str]:
        return [it.name for it in self.items]
