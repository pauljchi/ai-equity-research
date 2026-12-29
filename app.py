import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from encoder import MODEL_REVISION, VECTOR_SIZE, TextEncoder


INDEX_ROOT = Path(__file__).resolve().parent / "data" / "index"
TOP_K = 3
RERANK_K = 16


def find_local_index(filing_ids: str | list[str]) -> Path:
    # One index must contain every requested filing for a comparison.
    requested = {filing_ids} if isinstance(filing_ids, str) else set(filing_ids)
    matches = []

    for manifest_path in INDEX_ROOT.glob("*/manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        indexed = {filing["filing_id"] for filing in manifest["filings"]}
        if requested.issubset(indexed):
            matches.append(manifest_path.parent)

    if not matches:
        names = ", ".join(sorted(requested))
        raise ValueError(f"No local index covers {names}. Run ingest.py first.")

    # Prefer the combined corpus, then the most recently created or updated folder.
    return max(
        matches,
        key=lambda path: (
            path.name.startswith("corpus-"),
            path.stat().st_mtime_ns,
            path.name,
        ),
    )


def load_index(index_dir: Path) -> tuple[list[dict], np.ndarray]:
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["encoder_revision"] != MODEL_REVISION:
        raise ValueError("The index was built with a different encoder revision.")

    chunk_data = (index_dir / "chunks.jsonl").read_bytes()
    if hashlib.sha256(chunk_data).hexdigest() != manifest["chunks_sha256"]:
        raise ValueError("The passage file differs from the one recorded in the manifest.")

    chunks = [json.loads(line) for line in chunk_data.splitlines()]
    vectors = np.load(index_dir / "vectors.npy", allow_pickle=False)

    # These checks catch an index built with incompatible dimensions or a
    # passage count that cannot line up with the vector rows.
    if len(chunks) != manifest["row_count"]:
        raise ValueError("The passage count differs from the manifest.")
    if vectors.shape != (len(chunks), VECTOR_SIZE):
        raise ValueError("The vector matrix does not match the passages.")

    return chunks, vectors


def keyword_scores(question: str, passages: list[str]) -> np.ndarray:
    common_words = {
        "a", "an", "and", "are", "did", "do", "does", "for", "how",
        "in", "is", "name", "of", "the", "to", "what", "which", "who",
    }
    query_words = set(re.findall(r"[a-z0-9]+", question.casefold())) - common_words
    passage_words = [
        set(re.findall(r"[a-z0-9]+", passage.casefold()))
        for passage in passages
    ]

    # A match for a rare term contributes more than a match for a word
    # found throughout the filing.
    scores = np.zeros(len(passages), dtype=np.float32)
    total_weight = 0.0
    for word in sorted(query_words):
        matches = np.array([word in words for words in passage_words])
        frequency = int(matches.sum())
        if frequency:
            weight = math.log1p(len(passages) / frequency)
            scores[matches] += weight
            total_weight += weight

    if total_weight:
        scores /= total_weight

    return scores

def filing_search_query(question: str, filing_id: str, chunks: list[dict]) -> str:
    # Split where a new question starts. Shared comparisons stay together.
    parts = re.split(
        r"(?:\s*[;?]\s*(?:and\s+)?|,?\s+and\s+)(?=(?:what|which|who|when|where|why|how)\b)",
        question,
        flags=re.IGNORECASE,
    )

    filings = {chunk["filing_id"]: chunk for chunk in chunks}
    filing = filings[filing_id]
    aliases_by_issuer = {}

    for metadata in filings.values():
        issuer = metadata.get("issuer", "").strip()
        if not issuer:
            continue
        short_name = re.sub(
            r"[\s,]+(?:incorporated|inc|corporation|corp|limited|ltd)\.?$",
            "",
            issuer,
            flags=re.IGNORECASE,
        )
        ticker = metadata.get("ticker", "").strip()
        aliases_by_issuer.setdefault(issuer.casefold(), set()).update(
            name for name in (issuer, short_name, ticker) if name
        )

    issuer_patterns = {
        issuer: r"(?<!\w)(?:" + "|".join(
            re.escape(alias) for alias in sorted(aliases, key=lambda name: (-len(name), name))
        ) + r")(?!\w)"
        for issuer, aliases in aliases_by_issuer.items()
    }

    target_issuer = filing.get("issuer", "").strip().casefold()
    target_year = str(filing.get("fiscal_year", ""))

    if len(parts) == 1:
        # The search already runs inside one filing. For a short shared
        # list question, use the topic as the search query.
        if len(issuer_patterns) < 2:
            return question

        alias = "(?:" + "|".join(issuer_patterns.values()) + ")"
        match = re.fullmatch(
            rf"\s*(?P<topic>(?:what|which)\s+.+?)\s+(?:do|did)\s+"
            rf"(?P<issuers>{alias}\s+and\s+{alias})\s+"
            r"(?:name|list|identify|report|disclose|"
            r"(?:say|report|disclose)\s+they\s+(?:use|name|list|identify|report|disclose))"
            r"\s*\??\s*",
            parts[0],
            flags=re.IGNORECASE,
        )
        if match:
            issuers = {
                issuer for issuer, pattern in issuer_patterns.items()
                if re.search(pattern, match["issuers"], re.IGNORECASE)
            }
            if len(issuers) == 2 and target_issuer in issuers:
                return f"{match['topic']}?"
        return question

    fiscal_year = r"(?:FY\s*|fiscal\s+year\s+)(20\d{2})"
    previous_issuer = None
    previous_topic = ""
    scoped = []

    for part in parts:
        issuers = [
            issuer for issuer, pattern in issuer_patterns.items()
            if re.search(pattern, part, re.IGNORECASE)
        ]
        years = set(re.findall(rf"\b{fiscal_year}\b", part, re.IGNORECASE))
        if len(issuers) > 1 or len(years) > 1:
            return question

        # Resolve a subject pronoun using the preceding issuer and an
        # explicit year in this clause.
        inherited = not issuers
        if inherited:
            if not previous_issuer or not years or not re.match(
                r"^(?:what|which|who|when|where|why|how)\s+"
                r"(?:did|does|do|is|are|was|were|has|have|had|will)\s+(?:it|they)\b",
                part,
                re.IGNORECASE,
            ):
                return question
            issuer = previous_issuer
            subject = r"\b(?:it|they)\b"
        else:
            issuer = issuers[0]
            subject = issuer_patterns[issuer]

        # Remove reporting language and the trailing filing-year cue
        # from the text used for search.
        search = part.strip(" ,;?")
        search = re.sub(
            rf"\s+\b(?:did|does|do)\s+{subject}\s+"
            r"(?:say|report|state|disclose|describe|mention|name|note|identify)\b",
            "",
            search,
            count=1,
            flags=re.IGNORECASE,
        )
        search = re.sub(
            rf"\s+in\s+(?:its\s+|their\s+)?{fiscal_year}\b(?:\s+(?:filings?|10-Ks?))?$",
            "",
            search,
            flags=re.IGNORECASE,
        ).strip()
        if len(search.split()) < 2:
            return question

        # A pronoun can omit the topic as well as the issuer.
        query = f"{previous_topic}? {search}?" if inherited else f"{search}?"
        scoped.append((issuer, next(iter(years), None), query))
        previous_issuer = issuer
        previous_topic = search

    # Keep the full question if a clause leaves the year ambiguous
    # alongside another clause that names a year for the same issuer.
    for issuer, year, _ in scoped:
        if year is None and any(
            other_issuer == issuer and other_year is not None
            for other_issuer, other_year, _ in scoped
        ):
            return question

    selected = [
        query for issuer, year, query in scoped
        if issuer == target_issuer and (year is None or year == target_year)
    ]
    if not selected or len(selected) == len(parts):
        return question
    return " ".join(selected)

def retrieve(
    question: str,
    filing_id: str,
    chunks: list[dict],
    vectors: np.ndarray,
    encoder: TextEncoder,
) -> list[tuple[dict, float]]:
    # Rank each filing separately so one company cannot fill all the slots.
    rows = [
        row for row, chunk in enumerate(chunks)
        if chunk["filing_id"] == filing_id
    ]
    if not rows:
        raise ValueError(f"The index has no passages for {filing_id}.")

    # Use the filing-specific wording for both ranking signals.
    search_query = filing_search_query(question, filing_id, chunks)
    query_vector = encoder.encode([search_query])[0]
    dense_scores = vectors[rows] @ query_vector
    passages = [chunks[row]["text"] for row in rows]

    exact_scores = keyword_scores(search_query, passages)
    scores = dense_scores + 0.35 * exact_scores
    candidates = np.argsort(-scores, kind="stable")[:RERANK_K].tolist()

    best_keyword = max(
        range(len(passages)),
        key=lambda position: (exact_scores[position], dense_scores[position]),
    )
    if exact_scores[best_keyword] > 0 and best_keyword not in candidates:
        candidates.append(best_keyword)

    # A direct answer can be in one sentence of a mixed passage.
    sentences = []
    first_sentence = []
    for position in candidates:
        passage = " ".join(passages[position].split())
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", passage)
        first_sentence.append(len(sentences))
        sentences.extend([part for part in parts if len(part.split()) >= 4] or [passage])

    sentence_scores = np.concatenate([
        encoder.encode(sentences[start:start + 32]) @ query_vector
        for start in range(0, len(sentences), 32)
    ])
    best_sentence_scores = np.maximum.reduceat(sentence_scores, first_sentence)
    reranked_scores = (scores[candidates] + best_sentence_scores) / 2
    ranked = np.argsort(-reranked_scores, kind="stable")[:TOP_K]

    # Keep the strongest exact-word match available to the answer stage.
    if exact_scores[best_keyword] > 0:
        keyword_position = candidates.index(best_keyword)
        if keyword_position not in ranked:
            ranked[-1] = keyword_position

    return [
        (chunks[rows[candidates[position]]], float(reranked_scores[position]))
        for position in ranked
    ]




def add_following_context(
    ranked: list[tuple[dict, float]],
    chunks: list[dict],
) -> list[tuple[dict, float | None]]:
    # MD&A comparisons can begin in the passage before a ranked window.
    row_by_id = {chunk["chunk_id"]: row for row, chunk in enumerate(chunks)}
    included = {chunk["chunk_id"] for chunk, _ in ranked}
    evidence = []

    for chunk, score in ranked:
        row = row_by_id[chunk["chunk_id"]]
        start = row - 1 if chunk["item"] == "Item 7" else row
        for context_row in range(max(0, start), min(row + 2, len(chunks))):
            if context_row == row:
                evidence.append((chunk, score))
                continue

            neighbor = chunks[context_row]
            neighbor_id = neighbor["chunk_id"]
            if (
                neighbor["filing_id"] == chunk["filing_id"]
                and neighbor["item"] == chunk["item"]
                and neighbor_id not in included
            ):
                evidence.append((neighbor, None))
                included.add(neighbor_id)

    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the local filing index.")
    parser.add_argument(
        "--filing",
        action="append",
        required=True,
        help="A filing ID from filings.json. Repeat to search two filings.",
    )
    parser.add_argument("--question", required=True, help="Your research question.")
    args = parser.parse_args()

    filing_ids = args.filing
    if len(filing_ids) > 2 or len(set(filing_ids)) != len(filing_ids):
        parser.error("Choose one or two different filings.")

    try:
        index_dir = find_local_index(filing_ids)
        chunks, vectors = load_index(index_dir)
        encoder = TextEncoder()
        results_by_filing = {
            filing_id: retrieve(args.question, filing_id, chunks, vectors, encoder)
            for filing_id in filing_ids
        }
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Index: {index_dir.name}")
    for filing_id, results in results_by_filing.items():
        print(f"\nFiling: {filing_id}")
        for rank, (chunk, score) in enumerate(results, start=1):
            print(f"\n{rank}. {chunk['chunk_id']} | retrieval score {score:.3f}")
            print(chunk["text"])
            print(f"SEC source: {chunk['source_url']}")


if __name__ == "__main__":
    main()