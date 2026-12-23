import argparse
from getpass import getpass
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import requests

from app import find_local_index, load_index, retrieve
from encoder import TextEncoder
from lambda_function import foundry_comparison


def show_retrieval(case, chunks, vectors, encoder, by_id):
    gold = case["evidence_chunk_ids"]
    if not gold:
        print("  Top 3: skipped (no labeled evidence)")
        return 0, 0
    if foundry_comparison(case["question"], case["filing_ids"], chunks) is not None:
        print("  Top 3: skipped (the app uses filing excerpts directly)")
        return 0, 0

    hits = 0
    filing_checks = 0
    for filing_id in case["filing_ids"]:
        expected = {
            chunk_id for chunk_id in gold
            if by_id[chunk_id]["filing_id"] == filing_id
        }
        if not expected:
            print(f"  Top 3 {filing_id}: skipped (no labeled evidence)")
            continue

        filing_checks += 1
        ranked = retrieve(case["question"], filing_id, chunks, vectors, encoder)
        ranked_ids = [chunk["chunk_id"] for chunk, _ in ranked]
        hit = bool(expected.intersection(ranked_ids))
        hits += hit
        print(f"  Top 3 {filing_id}: {'hit' if hit else 'miss'} | {', '.join(ranked_ids)}")
    return hits, filing_checks


def show_claims(answer, selected, by_id):
    # Check citation IDs, filing IDs, and links against the local index.
    sources = {source["chunk_id"]: source for source in answer.get("sources", [])}
    claims = answer.get("claims", [])
    valid = 0

    for claim in claims:
        filing_id = claim["filing_id"]
        ids = claim["chunk_ids"]
        matches = filing_id in selected and bool(ids) and all(
            chunk_id in sources
            and chunk_id in by_id
            and sources[chunk_id]["filing_id"] == by_id[chunk_id]["filing_id"] == filing_id
            and sources[chunk_id]["source_url"] == by_id[chunk_id]["source_url"]
            for chunk_id in ids
        )
        valid += matches
        print(f"  Claim [{filing_id}]: {claim['text']}")
        print(f"  Quote: {claim['quote']}")
        print(f"  Citations {'match' if matches else 'need review'}: {', '.join(ids)}")

    return valid, len(claims)

def matches_expected_status(case, answer, by_id):
    expected = case["expected_status"]
    if answer.get("status") != expected:
        return False
    if expected == "insufficient":
        return answer.get("claims") == [] and answer.get("sources") == []
    if expected != "partial":
        return True

    expected_answered = {
        by_id[chunk_id]["filing_id"] for chunk_id in case["evidence_chunk_ids"]
    }
    expected_missing = set(case["filing_ids"]) - expected_answered
    actual_answered = {
        claim["filing_id"] for claim in answer.get("claims", [])
    }
    actual_missing = set(answer.get("missing_filing_ids", []))
    return actual_answered == expected_answered and actual_missing == expected_missing

def main():
    datasets = {
        "v1.0": ("questions.jsonl", {"dev": 8, "holdout": 4}),
        "v1.1": ("questions_v1_1.jsonl", {"dev": 18, "holdout": 12}),
    }

    parser = argparse.ArgumentParser(description="Run a filing QA evaluation.")
    parser.add_argument("--dataset", choices=tuple(datasets), default="v1.0")
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also submit each case to the reviewer URL.",
    )
    args = parser.parse_args()

    filename, counts = datasets[args.dataset]
    question_file = Path(__file__).with_name(filename)
    lines = question_file.read_text(encoding="utf-8-sig").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    cases = [case for case in cases if case["split"] == args.split]

    expected_count = counts[args.split]
    if len(cases) != expected_count:
        parser.error(f"Expected {expected_count} {args.split} questions in {filename}.")

    print(f"Running {len(cases)} {args.split} questions from {args.dataset}.")

    if args.live:
        url = urlsplit(input("Reviewer URL: ").strip())
        host = url.hostname or ""
        if (
            url.scheme != "https"
            or url.netloc != host
            or not host.endswith(".lambda-url.us-east-1.on.aws")
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            parser.error("Enter the existing HTTPS Lambda Function URL from us-east-1.")
        ask_url = f"https://{host}/ask"
        code = getpass("Reviewer access code: ").strip()
        if not code:
            parser.error("Enter the reviewer access code.")

    selected_filings = sorted({fid for case in cases for fid in case["filing_ids"]})
    index_dir = find_local_index(selected_filings)
    chunks, vectors = load_index(index_dir)
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    encoder = TextEncoder()
    print(f"Local index: {index_dir.name}")

    retrieval_hits = retrieval_total = 0
    status_matches = valid_citations = claim_total = 0

    with requests.Session() as session:
        for case in cases:
            print(f"\n{case['id']} | {case['question']}", flush=True)
            hits, total = show_retrieval(case, chunks, vectors, encoder, by_id)
            retrieval_hits += hits
            retrieval_total += total

            if not args.live:
                continue

            started = perf_counter()
            try:
                response = session.post(
                    ask_url,
                    headers={"Authorization": f"Bearer {code}"},
                    json={"question": case["question"], "filing_ids": case["filing_ids"]},
                    timeout=(5, 65),
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                raise SystemExit(f"{case['id']}: request interrupted: {exc}") from exc

            elapsed = perf_counter() - started
            if response.status_code in (401, 403, 429):
                raise SystemExit(
                    f"{case['id']}: HTTP {response.status_code}. Check the access code or call cap."
                )
            if response.status_code != 200:
                print(f"  Hosted result: HTTP {response.status_code} ({elapsed:.2f}s)")
                continue

            answer = response.json()
            expected = case["expected_status"]
            actual = answer.get("status")
            correct = matches_expected_status(case, answer, by_id)
            status_matches += correct

            verdict = "match" if correct else "review"
            print(f"  Hosted status: {actual} | expected: {expected} | {verdict} ({elapsed:.2f}s)")
            if case["reference_answer"]:
                print(f"  Reference answer: {case['reference_answer']}")

            valid, total = show_claims(answer, case["filing_ids"], by_id)
            valid_citations += valid
            claim_total += total

    print(f"\nLocal evidence hit in top 3: {retrieval_hits}/{retrieval_total} filing checks")
    if args.live:
        print(f"Hosted status matches: {status_matches}/{len(cases)}")
        print(f"Claims with matching citation IDs and links: {valid_citations}/{claim_total}")


if __name__ == "__main__":
    main()