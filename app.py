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


def question_for_filing(question: str, filing: dict, chunks: list[dict]) -> str:
    clauses = re.split(
        r",\s+and\s+(?=(?:what|which|how|when|where|who|why)\b)",
        question,
        flags=re.IGNORECASE,
    )
    if len(clauses) != 2:
        return question

    issuers = {chunk["ticker"]: chunk["issuer"] for chunk in chunks}
    issuer_patterns = {}
    for ticker, issuer in issuers.items():
        short_name = re.sub(
            r",?\s+(?:corporation|corp|incorporated|inc|limited|ltd)\.?$",
            "",
            issuer,
            flags=re.IGNORECASE,
        )
        aliases = "|".join(re.escape(name) for name in (issuer, short_name, ticker))
        issuer_patterns[ticker] = rf"(?<!\w)(?:{aliases})(?!\w)"

    by_ticker = {}
    for clause in clauses:
        matches = [
            ticker for ticker, pattern in issuer_patterns.items()
            if re.search(pattern, clause, re.IGNORECASE)
        ]
        if len(matches) != 1:
            return question
        by_ticker[matches[0]] = clause.strip()

    ticker = filing["ticker"]
    if len(by_ticker) != 2 or ticker not in by_ticker:
        return question

    clause = by_ticker[ticker]
    # The selected filing already supplies the issuer and fiscal year.
    # Trim a trailing attribution phrase to focus the search on the topic.
    attribution = (
        rf"\s+(?:does|did)\s+{issuer_patterns[ticker]}\s+"
        rf"(?:name|identify|list|report)(?:\s+in\s+FY\s*{filing['fiscal_year']})?\s*\??$"
    )
    return re.sub(attribution, "", clause, flags=re.IGNORECASE).strip() or clause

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

    search_question = question_for_filing(question, chunks[rows[0]], chunks)
    query_vector = encoder.encode([search_question])[0]
    dense_scores = vectors[rows] @ query_vector
    passages = [chunks[row]["text"] for row in rows]

    exact_scores = keyword_scores(search_question, passages)
    scores = dense_scores + 0.35 * exact_scores
    ranked = np.argsort(-scores, kind="stable")[:TOP_K]

    # Give the strongest exact-word match the last slot if the combined
    # ranking would otherwise leave it out.
    best_keyword = max(
        range(len(passages)),
        key=lambda position: (exact_scores[position], dense_scores[position]),
    )
    if exact_scores[best_keyword] > 0 and best_keyword not in ranked:
        ranked[-1] = best_keyword

    return [(chunks[rows[position]], float(scores[position])) for position in ranked]


def add_following_context(
    ranked: list[tuple[dict, float]],
    chunks: list[dict],
) -> list[tuple[dict, float | None]]:
    # Consecutive rows are overlapping windows within a filing section.
    row_by_id = {chunk["chunk_id"]: row for row, chunk in enumerate(chunks)}
    included = {chunk["chunk_id"] for chunk, _ in ranked}
    evidence = []

    for chunk, score in ranked:
        evidence.append((chunk, score))
        next_row = row_by_id[chunk["chunk_id"]] + 1
        if next_row >= len(chunks):
            continue

        neighbor = chunks[next_row]
        neighbor_id = neighbor["chunk_id"]
        if (
            neighbor["filing_id"] == chunk["filing_id"]
            and neighbor["item"] == chunk["item"]
            and neighbor_id not in included
        ):
            # The neighbor adds context. It has no ranking score of its own.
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