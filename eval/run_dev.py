import argparse
from contextlib import ExitStack
from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch
from urllib.parse import urlsplit

import requests

from app import find_local_index, load_index, retrieve
from encoder import TextEncoder


def show_retrieval(case, chunks, vectors, encoder, by_id):
    gold = case["evidence_chunk_ids"]
    if not gold:
        print("  Top 3: skipped (no labeled evidence)")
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
        quote = " ".join(claim["quote"].split())
        matches = filing_id in selected and bool(ids) and bool(quote) and all(
            chunk_id in sources
            and chunk_id in by_id
            and sources[chunk_id]["filing_id"] == by_id[chunk_id]["filing_id"] == filing_id
            and sources[chunk_id]["source_url"] == by_id[chunk_id]["source_url"]
            and quote in " ".join(by_id[chunk_id]["text"].split())
            for chunk_id in ids
        )
        valid += matches
        print(f"  Claim [{filing_id}]: {claim['text']}")
        print(f"  Quote: {claim['quote']}")
        print(f"  Citation and quote {'match' if matches else 'need review'}: {', '.join(ids)}")
        for chunk_id in ids:
            print(f"    SEC link: {sources.get(chunk_id, {}).get('source_url', '(missing)')}")

    return valid, len(claims)

def matches_expected_status(case, answer, by_id):
    expected = case["expected_status"]
    if answer.get("status") != expected:
        return False
    if expected == "insufficient":
        return answer.get("claims") == [] and answer.get("sources") == []
    if expected == "answer":
        actual_answered = {claim["filing_id"] for claim in answer.get("claims", [])}
        return actual_answered == set(case["filing_ids"]) and answer.get("missing_filing_ids") == []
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


def claims_from(answer, filing_id):
    return [claim for claim in answer.get("claims", []) if claim["filing_id"] == filing_id]


FOUNDRY_NAMES = {
    "TSMC": r"\b(?:tsmc|taiwan semiconductor manufacturing)\b",
    "Samsung": r"\bsamsung\b",
    "GlobalFoundries": r"\b(?:global\s*foundries|gf)\b",
    "UMC": r"\b(?:umc|united microelectronics)\b",
}
FOUNDRY_CONTEXT = (
    r"\b(?:foundr(?:y|ies)|wafers?|(?:ics?|integrated circuits?)"
    r"\s*(?:\([^)]*\))?\s+in the form of programmable logic devices)\b"
)


def foundry_names(text):
    return {name for name, pattern in FOUNDRY_NAMES.items() if re.search(pattern, text, re.I)}


def check_d07(answer):
    expected_by_filing = {
        "nvda-2026": {"TSMC", "Samsung"},
        "amd-2025": {"TSMC", "GlobalFoundries", "UMC", "Samsung"},
    }
    issues = []
    for filing_id, expected in expected_by_filing.items():
        mentioned = set()
        supported = set()
        for claim in claims_from(answer, filing_id):
            names = foundry_names(claim["text"])
            mentioned.update(names)
            quote = " ".join(claim["quote"].split())
            if names and not re.search(FOUNDRY_CONTEXT, quote, re.I):
                issues.append(f"{filing_id}: foundry quote lacks manufacturing context.")
                continue
            quoted_names = foundry_names(quote)
            if names - quoted_names:
                missing = ", ".join(sorted(names - quoted_names))
                issues.append(f"{filing_id}: displayed quote omits {missing}.")
            supported.update(names & quoted_names)

        if expected - mentioned:
            missing = ", ".join(sorted(expected - mentioned))
            issues.append(f"{filing_id}: findings omit {missing}.")
        unsupported = (expected & mentioned) - supported
        if unsupported:
            missing = ", ".join(sorted(unsupported))
            issues.append(f"{filing_id}: no supporting quote for {missing}.")
        if mentioned - expected:
            unexpected = ", ".join(sorted(mentioned - expected))
            issues.append(f"{filing_id}: unexpected foundry names: {unexpected}.")
    return issues


def check_h07(answer):
    tongfu = r"\btongfu(?:\s+microelectronics)?\b"
    providers = r"\b(?:spil|kyec|siliconware precision industries|king yuan electronics)\b"
    partner_quote = (
        rf"\b(?:joint ventures?|atmp jvs?)\b[^.;!?]{{0,140}}\bwith\s+{tongfu}"
        rf"|{tongfu}[^.;!?]{{0,140}}\bjoint[-\s]+venture partner\b"
    )
    matched = False
    issues = []
    for claim in claims_from(answer, "amd-2025"):
        if re.search(providers, claim["text"], re.I):
            issues.append("The joint-venture partner finding includes SPIL or KYEC.")
        if re.search(tongfu, claim["text"], re.I):
            if re.search(partner_quote, " ".join(claim["quote"].split()), re.I):
                matched = True
            else:
                issues.append("The displayed quote does not establish Tongfu as the joint-venture partner.")
    if not matched:
        issues.append("Expected Tongfu as the joint-venture partner with the matching quote.")
    return issues


def check_h12(answer):
    region = r"\basia[\s\-\u2010-\u2014]+pacific\b"
    location = rf"\b(?:located|based)\s+in\s+(?:the\s+)?{region}"
    matched = False
    issues = []
    for claim in claims_from(answer, "amd-2024"):
        if re.search(region, claim["text"], re.I):
            if re.search(location, " ".join(claim["quote"].split()), re.I):
                matched = True
            else:
                issues.append("The AMD finding names Asia-Pacific but its displayed quote does not establish the location.")
    if not matched:
        issues.append("Expected AMD's Asia-Pacific location with the matching quote.")
    return issues


def check_h10(answer):
    models = {
        "amd-2024": ("MI300X", r"\bMI[\s-]*300X\b"),
        "amd-2025": ("MI350X", r"\bMI[\s-]*350X\b"),
    }
    deployment = r"\bdeploy(?:s|ed|ing|ments?)?\b"
    deployers = r"\b(?:hyperscal\w*|OEMs?|ODMs?)\b"
    issues = []
    for filing_id, (model, model_pattern) in models.items():
        mentioned = False
        linked_deployment = (
            rf"{deployment}[^.!?]{{0,120}}{model_pattern}"
            rf"|{model_pattern}[^.!?]{{0,120}}{deployment}"
        )
        for claim in claims_from(answer, filing_id):
            finding = claim["text"]
            for other_id, (other_model, other_pattern) in models.items():
                if other_id != filing_id and re.search(other_pattern, finding, re.I):
                    issues.append(f"{filing_id}: finding includes {other_model} from the other fiscal year.")
            if not re.search(model_pattern, finding, re.I):
                continue
            mentioned = True
            quote = " ".join(claim["quote"].split())
            if not (re.search(linked_deployment, quote, re.I) and re.search(deployers, quote, re.I)):
                issues.append(f"{filing_id}: displayed quote does not show the requested customers deploying {model}.")
        if not mentioned:
            issues.append(f"{filing_id}: finding omits {model}.")
    return issues


def check_m05(answer):
    product = r"\bMI[\s-]*308\b"
    amount = r"(?<![\w.])\$?\s*(?:440\s*(?:million|m)|440,000,000|0\.44\s*billion)\b"
    net_charge = r"\bnet inventory(?: and related)? charges\b"
    net_amount = (
        rf"{amount}\s+(?:of\s+|in\s+)?{net_charge}"
        rf"|{net_charge}\s+(?:of|totaling|were)\s+(?:approximately\s+|about\s+)?{amount}"
    )
    quarterly_amount = r"(?<![\w.])\$?\s*(?:800\s*(?:million|m)|800,000,000|0\.8\s*billion)\b"

    product_mentioned = amount_mentioned = False
    issues = []
    for claim in claims_from(answer, "amd-2025"):
        finding = claim["text"]
        names_product = bool(re.search(product, finding, re.I))
        gives_amount = bool(re.search(amount, finding, re.I))
        product_mentioned |= names_product
        amount_mentioned |= gives_amount

        if re.search(quarterly_amount, finding, re.I):
            issues.append("The finding includes the separate $800 million quarterly charge.")
        if names_product or gives_amount:
            quote = " ".join(claim["quote"].split())
            if not (
                re.search(product, quote, re.I)
                and re.search(net_amount, quote, re.I)
                and re.search(r"\bexport\s+(?:control|restrictions?)", quote, re.I)
            ):
                issues.append("The displayed quote does not connect MI308 to the $440 million net export-related charge.")

    if not product_mentioned:
        issues.append("The findings omit the AMD Instinct MI308 product.")
    if not amount_mentioned:
        issues.append("The findings omit the approximately $440 million net charge.")
    return issues


CONTENT_CHECKS = {
    "D07": check_d07,
    "H07": check_h07,
    "H10": check_h10,
    "H12": check_h12,
    "M05": check_m05,
}


def ask_local(handler, case, code):
    event = {
        "rawPath": "/ask",
        "requestContext": {"http": {"method": "POST"}},
        "headers": {"authorization": f"Bearer {code}"},
        "body": json.dumps({
            "question": case["question"],
            "filing_ids": case["filing_ids"],
        }),
        "isBase64Encoded": False,
    }
    response = handler.lambda_handler(event, None)
    return response["statusCode"], json.loads(response["body"])


def main():
    datasets = {
        "v1.0": ("questions.jsonl", {"dev": 8, "holdout": 4}),
        "v1.1": ("questions_v1_1.jsonl", {"dev": 18, "holdout": 12}),
        "mda": ("questions_mda.jsonl", {"dev": 8}),
    }

    parser = argparse.ArgumentParser(description="Run a filing QA evaluation.")
    parser.add_argument("--dataset", choices=tuple(datasets), default="v1.0")
    parser.add_argument("--split", choices=("dev", "holdout"))
    parser.add_argument(
        "--case", action="append", default=[], metavar="ID",
        help="Run the given case ID regardless of split. Repeat to select several cases.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Submit cases to the reviewer URL.")
    mode.add_argument(
        "--local-bedrock", action="store_true",
        help="Call the local Lambda handler with real Bedrock via the equity-research AWS profile.",
    )
    args = parser.parse_args()

    filename, counts = datasets[args.dataset]
    question_file = Path(__file__).with_name(filename)
    lines = question_file.read_text(encoding="utf-8-sig").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    if args.case:
        if args.split or len(args.case) != len(set(args.case)):
            parser.error("Use distinct --case values without --split.")
        cases_by_id = {case["id"]: case for case in cases}
        unknown = set(args.case) - cases_by_id.keys()
        if unknown:
            parser.error(f"Unknown case IDs in {filename}: {', '.join(sorted(unknown))}.")
        cases = [cases_by_id[case_id] for case_id in args.case]
        scope = "selected"
    else:
        scope = args.split or "dev"
        if scope not in counts:
            parser.error(f"Dataset {args.dataset} has no {scope} split.")
        cases = [case for case in cases if case["split"] == scope]
        if len(cases) != counts[scope]:
            parser.error(f"Expected {counts[scope]} {scope} questions in {filename}.")

    print(f"Running {len(cases)} {scope} questions from {args.dataset}.")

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
    status_matches = valid_citations = claim_total = content_matches = 0
    content_total = sum(case["id"] in CONTENT_CHECKS for case in cases)
    content_reviews = []

    with ExitStack() as stack:
        if args.live:
            session = stack.enter_context(requests.Session())
        elif args.local_bedrock:
            import boto3
            import lambda_function as handler

            boto3.setup_default_session(profile_name="equity-research", region_name="us-east-1")
            code = "local-eval-only"
            stack.enter_context(patch.dict(os.environ, {
                "INDEX_S3_URI": "",
                "REVIEWER_CODE_SHA256": hashlib.sha256(code.encode()).hexdigest(),
            }))
            stack.enter_context(patch.object(handler, "find_local_index", return_value=index_dir))
            stack.enter_context(patch.object(handler, "load_index", return_value=(chunks, vectors)))
            stack.enter_context(patch.object(handler, "get_encoder", return_value=encoder))
            reservations = stack.enter_context(patch.object(handler, "reserve_bedrock_call"))

        for case in cases:
            case_id = case["id"]
            print(f"\n{case_id} | {case['question']}", flush=True)
            hits, total = show_retrieval(case, chunks, vectors, encoder, by_id)
            retrieval_hits += hits
            retrieval_total += total

            if not (args.live or args.local_bedrock):
                continue

            started = perf_counter()
            if args.local_bedrock:
                before = reservations.call_count
                http, answer = ask_local(handler, case, code)
                elapsed = perf_counter() - started
                print(f"  Local HTTP {http} ({elapsed:.2f}s) | Bedrock calls: {reservations.call_count - before}")
            else:
                try:
                    response = session.post(
                        ask_url,
                        headers={"Authorization": f"Bearer {code}"},
                        json={"question": case["question"], "filing_ids": case["filing_ids"]},
                        timeout=(5, 65),
                        allow_redirects=False,
                    )
                except requests.RequestException as exc:
                    raise SystemExit(f"{case_id}: request interrupted: {exc}") from exc
                elapsed = perf_counter() - started
                http = response.status_code
                if http in (401, 403, 429):
                    raise SystemExit(f"{case_id}: HTTP {http}. Check the access code or call cap.")
                answer = response.json() if http == 200 else {}
                print(f"  Hosted HTTP {http} ({elapsed:.2f}s)")

            if http != 200:
                if answer.get("error"):
                    print(f"  Error: {answer['error']}")
                if case_id in CONTENT_CHECKS:
                    content_reviews.append(case_id)
                continue

            expected = case["expected_status"]
            actual = answer.get("status")
            correct = matches_expected_status(case, answer, by_id)
            status_matches += correct
            verdict = "match" if correct else "REVIEW"
            print(f"  Status: {actual} | expected: {expected} | {verdict}")
            if case["reference_answer"]:
                print(f"  Reference answer: {case['reference_answer']}")

            valid, total = show_claims(answer, case["filing_ids"], by_id)
            valid_citations += valid
            claim_total += total
            check = CONTENT_CHECKS.get(case_id)
            if check is not None:
                issues = check(answer)
                if issues:
                    content_reviews.append(case_id)
                    print("  Content: REVIEW")
                    for issue in issues:
                        print(f"    - {issue}")
                else:
                    content_matches += 1
                    print("  Content: PASS")

    print(f"\nLocal evidence hit in top 3: {retrieval_hits}/{retrieval_total} filing checks")
    if args.live or args.local_bedrock:
        print(f"Expected status and filing coverage: {status_matches}/{len(cases)}")
        print(f"Claims with matching SEC links and indexed quotes: {valid_citations}/{claim_total}")
        if content_total:
            print(f"Content checks passed: {content_matches}/{content_total}")
            print(f"Content cases to review: {', '.join(content_reviews) or 'none'}")
        if args.local_bedrock:
            print(f"Bedrock call attempts: {reservations.call_count}")
        if args.case or args.local_bedrock:
            passed = (
                status_matches == len(cases)
                and valid_citations == claim_total
                and content_matches == content_total
            )
            return 0 if passed else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
