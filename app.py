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


def find_local_index(filing_id: str) -> Path:
    matches = [
        manifest.parent
        for manifest in INDEX_ROOT.glob("*/manifest.json")
        if manifest.parent.name.startswith(f"{filing_id}-")
    ]
    if not matches:
        raise ValueError(f"No local index for {filing_id}. Run ingest.py first.")

    return max(matches, key=lambda path: path.stat().st_mtime_ns)


def load_index(index_dir: Path) -> tuple[list[dict], np.ndarray]:
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["encoder_revision"] != MODEL_REVISION:
        raise ValueError("The index was built with a different encoder revision.")

    chunk_data = (index_dir / "chunks.jsonl").read_bytes()
    if hashlib.sha256(chunk_data).hexdigest() != manifest["chunks_sha256"]:
        raise ValueError("The passage file differs from the one recorded in the manifest.")

    chunks = [json.loads(line) for line in chunk_data.splitlines()]
    vectors = np.load(index_dir / "vectors.npy", allow_pickle=False)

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


def retrieve(
    question: str,
    filing_id: str,
    chunks: list[dict],
    vectors: np.ndarray,
    encoder: TextEncoder,
) -> list[tuple[dict, float]]:
    rows = [
        row for row, chunk in enumerate(chunks)
        if chunk["filing_id"] == filing_id
    ]
    if not rows:
        raise ValueError(f"The index has no passages for {filing_id}.")

    query_vector = encoder.encode([question])[0]
    dense_scores = vectors[rows] @ query_vector
    passages = [chunks[row]["text"] for row in rows]
    exact_scores = keyword_scores(question, passages)
    scores = dense_scores + 0.35 * exact_scores
    ranked = np.argsort(-scores, kind="stable")[:TOP_K]

    best_keyword = max(
        range(len(passages)),
        key=lambda position: (exact_scores[position], dense_scores[position]),
    )
    if exact_scores[best_keyword] > 0 and best_keyword not in ranked:
        ranked[-1] = best_keyword

    return [(chunks[rows[position]], float(scores[position])) for position in ranked]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the local filing index.")
    parser.add_argument("--filing", required=True, help="A filing ID from filings.json.")
    parser.add_argument("--question", required=True, help="Your research question.")
    args = parser.parse_args()

    try:
        index_dir = find_local_index(args.filing)
        chunks, vectors = load_index(index_dir)
        results = retrieve(args.question, args.filing, chunks, vectors, TextEncoder())
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Index: {index_dir.name}")
    for rank, (chunk, score) in enumerate(results, start=1):
        print(f"\n{rank}. {chunk['chunk_id']} | retrieval score {score:.3f}")
        print(chunk["text"])
        print(f"SEC source: {chunk['source_url']}")


if __name__ == "__main__":
    main()