"""Lightweight BM25F retrieval for the course knowledge base.

The knowledge points are already well-structured units (roughly 800-1600
Chinese characters each), so point-level BM25F is enough for the first RAG
iteration.  The tokenizer and field weights intentionally stay close to the
original static search implementation.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

K1 = 1.2
B = 0.75
FIELDS = (
    ("title", 3.0),
    ("aliases", 2.0),
    ("tags", 2.0),
    ("summary", 1.5),
    ("body", 1.0),
)
TYPE_WEIGHTS = {"example": 0.94, "figure": 0.97}

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LATIN_TOKEN_RE = re.compile(r"[0-9a-z._\-/+:#]+")
TRAILING_LATIN_PUNCT = re.compile(r"[.\-:/#+]+$")


def normalize(text: Any) -> str:
    value = "" if text is None else str(text)
    value = "".join(
        chr(ord(ch) - 0xFEE0) if 0xFF01 <= ord(ch) <= 0xFF5E else ch
        for ch in value
    )
    return value.replace("\u3000", " ").lower()


def tokenize(text: Any) -> list[str]:
    """CJK unigrams + bigrams; Latin runs as a whole plus sub-tokens."""
    value = normalize(text)
    out: list[str] = []
    i = 0
    n = len(value)
    while i < n:
        ch = value[i]
        if CJK_RE.match(ch):
            j = i
            while j < n and CJK_RE.match(value[j]):
                j += 1
            run = value[i:j]
            for pos, char in enumerate(run):
                out.append(char)
                if pos + 1 < len(run):
                    out.append(run[pos : pos + 2])
            i = j
        elif ch.isascii() and ch.isalnum():
            j = i
            while j < n and (value[j].isascii() and (value[j].isalnum() or value[j] in "._-/+:#")):
                j += 1
            run = TRAILING_LATIN_PUNCT.sub("", value[i:j])
            if run:
                out.append(run)
                parts = [part for part in re.split(r"[^0-9a-z]+", run) if len(part) > 1 and part != run]
                out.extend(parts)
            i = j
        else:
            i += 1
    return out


def _table_text(value: dict[str, Any]) -> str:
    lines: list[str] = []
    head = value.get("head") or []
    rows = value.get("rows") or []
    if head:
        lines.append(" | ".join(str(cell) for cell in head))
    for row in rows:
        if isinstance(row, (list, tuple)):
            lines.append(" | ".join(str(cell) for cell in row))
    return "\n".join(lines)


def section_text(section: dict[str, Any]) -> str:
    kind = section.get("k")
    value = section.get("v")
    if kind == "svg":
        return ""
    if isinstance(value, str):
        return value
    if kind == "bullets" and isinstance(value, list):
        return "\n".join(str(item) for item in value)
    if kind == "steps" and isinstance(value, list):
        lines = []
        for index, item in enumerate(value, 1):
            if isinstance(item, dict):
                title = item.get("t") or f"第 {index} 步"
                detail = item.get("d") or ""
                lines.append(f"{index}. {title} {detail}".strip())
            else:
                lines.append(f"{index}. {item}")
        return "\n".join(lines)
    if kind == "flow" and isinstance(value, list):
        return " → ".join(str(item) for item in value)
    if kind == "table" and isinstance(value, dict):
        return _table_text(value)
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    if isinstance(value, dict):
        return _table_text(value)
    return str(value or "")


def point_body_text(point: dict[str, Any]) -> str:
    """Human-readable / indexable body with section headings preserved."""
    chunks: list[str] = []
    for section in point.get("sections") or []:
        label = section.get("l")
        text = section_text(section)
        if not text:
            continue
        if label:
            chunks.append(f"【{label}】\n{text}")
        else:
            chunks.append(text)
    return "\n\n".join(chunks)


def point_search_text(point: dict[str, Any]) -> str:
    """Same substance as point_body_text, including section labels."""
    parts: list[str] = []
    for section in point.get("sections") or []:
        if section.get("l"):
            parts.append(str(section.get("l")))
        text = section_text(section)
        if text:
            parts.append(text)
    return "\n".join(parts)


class KnowledgeBase:
    def __init__(self, data: dict[str, Any]):
        self.raw = data
        self.chapters = data.get("chapters") or []
        self.chapter_map = {
            chapter.get("id") or chapter.get("key"): chapter for chapter in self.chapters
        }
        self.points = data.get("points") or []
        self.by_id = {point["id"]: point for point in self.points}
        self._docs: list[dict[str, Any]] = []
        self._postings: dict[str, dict[int, float]] = defaultdict(dict)
        self._df: Counter[str] = Counter()
        self._avg_dl = 1.0
        self._build()

    def _build(self) -> None:
        for doc_index, point in enumerate(self.points):
            body = point_search_text(point)
            source = {
                "title": point.get("title") or "",
                "aliases": " ".join(point.get("aliases") or []),
                "tags": " ".join(point.get("tags") or []),
                "summary": point.get("summary") or "",
                "body": body,
            }
            weighted_tf: Counter[str] = Counter()
            weighted_len = 0.0
            for field, weight in FIELDS:
                tokens = tokenize(source.get(field, ""))
                weighted_len += len(tokens) * weight
                for token, count in Counter(tokens).items():
                    weighted_tf[token] += count * weight
            self._docs.append({"dl": max(weighted_len, 1.0), "wtf": weighted_tf})

        for doc_index, doc in enumerate(self._docs):
            for token, weight in doc["wtf"].items():
                self._postings[token][doc_index] = weight
                self._df[token] += 1
        self._avg_dl = sum(doc["dl"] for doc in self._docs) / max(len(self._docs), 1)

    def _idf(self, token: str) -> float:
        df = self._df.get(token, 0)
        n_docs = len(self._docs)
        return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))

    def _phrase_boost(self, point: dict[str, Any], query: str) -> float:
        nq = re.sub(r"\s+", "", normalize(query))
        if len(nq) < 2:
            return 1.0

        def contains(haystack: Any) -> bool:
            return nq in re.sub(r"\s+", "", normalize(haystack))

        if contains(point.get("title") or ""):
            return 2.3
        if any(contains(alias) for alias in point.get("aliases") or []):
            return 1.9
        if any(contains(tag) for tag in point.get("tags") or []):
            return 1.5
        if contains(point.get("summary") or ""):
            return 1.25
        return 1.0

    def _query_tokens(self, query: str) -> list[str]:
        raw = list(dict.fromkeys(token for token in tokenize(query) if token))
        strong = [token for token in raw if len(token) >= 2 or re.search(r"[0-9a-z]", token)]
        return strong if strong else raw

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        query = str(query or "").strip()
        if not query:
            return []
        query_tokens = self._query_tokens(query)
        if not query_tokens:
            return []

        scores: dict[int, float] = defaultdict(float)
        hit_counts: dict[int, int] = defaultdict(int)
        for token in query_tokens:
            postings = self._postings.get(token)
            if not postings:
                continue
            idf = self._idf(token)
            for doc_index, weighted_tf in postings.items():
                doc = self._docs[doc_index]
                denominator = weighted_tf + K1 * (1 - B + B * doc["dl"] / self._avg_dl)
                scores[doc_index] += idf * weighted_tf * (K1 + 1) / denominator
                hit_counts[doc_index] += 1

        if not scores:
            return []

        ranked: list[tuple[float, dict[str, Any]]] = []
        for doc_index, base in scores.items():
            point = self.points[doc_index]
            coverage = hit_counts[doc_index] / len(query_tokens)
            importance = 1 + 0.13 * ((point.get("importance") or 2) - 1)
            type_weight = TYPE_WEIGHTS.get(point.get("type"), 1.0)
            score = (
                base
                * (0.42 + 0.58 * coverage)
                * self._phrase_boost(point, query)
                * importance
                * type_weight
            )
            ranked.append((score, point))
        ranked.sort(key=lambda item: (item[0], item[1].get("importance") or 0), reverse=True)

        results: list[dict[str, Any]] = []
        for score, point in ranked[: max(1, int(top_k))]:
            chapter = self.chapter_map.get(point.get("chapter"), {})
            results.append(
                {
                    "n": len(results) + 1,
                    "point_id": point["id"],
                    "title": point.get("title") or "",
                    "score": round(score, 6),
                    "chapter": point.get("chapter") or "",
                    "chapter_short": chapter.get("short") or chapter.get("label") or "",
                    "chapter_label": chapter.get("label") or chapter.get("short") or "",
                    "source": point.get("source") or "",
                    "slides": point.get("slides") or [],
                    "snippet": (point.get("summary") or "")[:160],
                }
            )
        return results

    def search_many(
        self, queries: list[str], top_k: int = 5, per_query: int = 8
    ) -> list[dict[str, Any]]:
        """Reciprocal-rank fuse several retrievals for one user question.

        Natural-language questions often mix a key term, a colloquial phrase
        and question scaffolding.  The question planner produces a few extra
        phrasing variants; fusing their rankings recovers the relevant point
        even when one wording misses the textbook term.
        """
        cleaned: list[str] = []
        for query in queries:
            query = str(query or "").strip()
            if query and query not in cleaned:
                cleaned.append(query)
        if not cleaned:
            return []
        if len(cleaned) == 1:
            return self.search(cleaned[0], top_k)

        fused: dict[str, float] = defaultdict(float)
        metadata: dict[str, dict[str, Any]] = {}
        best_raw: dict[str, float] = {}
        for query in cleaned:
            hits = self.search(query, per_query)
            for rank, hit in enumerate(hits, 1):
                point_id = hit["point_id"]
                fused[point_id] += 1.0 / (60 + rank)
                if point_id not in metadata or hit["score"] > best_raw.get(point_id, -1):
                    metadata[point_id] = hit
                    best_raw[point_id] = hit["score"]

        ordered = sorted(
            fused.items(),
            key=lambda item: (item[1], best_raw.get(item[0], 0)),
            reverse=True,
        )
        results: list[dict[str, Any]] = []
        for point_id, _rrf_score in ordered[: max(1, int(top_k))]:
            item = dict(metadata[point_id])
            item["n"] = len(results) + 1
            results.append(item)
        return results

    def context_text(self, results: list[dict[str, Any]]) -> str:
        blocks: list[str] = []
        for result in results:
            point = self.by_id.get(result["point_id"])
            if not point:
                continue
            body = point_body_text(point)
            blocks.append(
                "\n".join(
                    [
                        f"【资料{result['n']}】",
                        f"知识点ID：{point['id']}",
                        f"标题：{point.get('title') or ''}",
                        f"章节：{result['chapter_label']}",
                        f"来源：{point.get('source') or ''}",
                        f"摘要：{point.get('summary') or ''}",
                        "正文：",
                        body,
                    ]
                )
            )
        return "\n\n".join(blocks)
