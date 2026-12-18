import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

import numpy as np
import requests
from bs4 import BeautifulSoup, Comment, NavigableString

from encoder import MODEL_REVISION, VECTOR_SIZE, TextEncoder


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHUNK_TOKENS = 180
OVERLAP_TOKENS = 30
BATCH_SIZE = 16


def find_filing(filing_id):
    manifest = json.loads((ROOT / "filings.json").read_text(encoding="utf-8-sig"))
    for filing in manifest["filings"]:
        if filing["filing_id"] == filing_id:
            return filing

    raise ValueError(f"Unknown filing ID: {filing_id}")


def download_filing(url):
    contact = os.environ.get("SEC_CONTACT_EMAIL", "").strip()
    if not contact or contact == "you@example.com":
        raise ValueError("Set SEC_CONTACT_EMAIL in PowerShell to your email address.")

    response = requests.get(
        url,
        headers={"User-Agent": f"AI Equity Research Assistant {contact}"},
        timeout=30,
    )
    response.raise_for_status()
    return response.content


def find_item_anchor(soup, item_label):
    for link in soup.find_all("a", href=True):
        label = " ".join(link.stripped_strings).rstrip(".").casefold()
        href = link["href"]
        if label == item_label.casefold() and href.startswith("#"):
            anchor = unquote(href[1:])
            target = soup.find(id=anchor)
            if target is None:
                target = soup.find("a", attrs={"name": anchor})
            if target is not None:
                return target, href

    raise ValueError(f"Could not find a body link for {item_label}.")


def extract_business(html):
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "ix:header", "ix:hidden"]):
        if tag.parent is not None:
            tag.decompose()

    start, fragment = find_item_anchor(soup, "Item 1")
    end, _ = find_item_anchor(soup, "Item 1A")

    parts = []
    for node in start.next_elements:
        if node is end:
            break
        if isinstance(node, NavigableString) and not isinstance(node, Comment):
            text = " ".join(node.split())
            if text and text.casefold() != "table of contents":
                parts.append(text)
    else:
        raise ValueError("Could not find the end of Item 1.")

    if not parts:
        raise ValueError("Item 1 contained no extractable text.")

    return " ".join(parts), fragment


def split_passages(text, encoder):
    offsets = encoder.tokenizer.encode(text, add_special_tokens=False).offsets
    step = CHUNK_TOKENS - OVERLAP_TOKENS

    for start in range(0, len(offsets), step):
        end = min(start + CHUNK_TOKENS, len(offsets))
        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]
        yield text[start_char:end_char]

        if end == len(offsets):
            break


def build_index(filing):
    filing_id = filing["filing_id"]
    cache_path = DATA_DIR / "raw" / f"{filing_id}.html"
    cached = cache_path.is_file()
    html = cache_path.read_bytes() if cached else download_filing(filing["source_url"])
    business_text, fragment = extract_business(html)

    if not cached:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_path.parent) as temp_dir:
            staged_html = Path(temp_dir) / cache_path.name
            staged_html.write_bytes(html)
            staged_html.replace(cache_path)

    encoder = TextEncoder()
    passages = list(split_passages(business_text, encoder))
    if not passages:
        raise ValueError("The extracted filing text produced no passages.")

    chunks = [
        {
            **filing,
            "chunk_id": f"{filing_id}:item1:{number:04d}",
            "item": "Item 1",
            "source_url": filing["source_url"] + fragment,
            "text": passage,
        }
        for number, passage in enumerate(passages, start=1)
    ]
    chunks_jsonl = "".join(
        json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks
    )
    manifest = {
        "filings": [filing],
        "source_sha256": hashlib.sha256(html).hexdigest(),
        "encoder_revision": MODEL_REVISION,
        "chunk_tokens": CHUNK_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS,
        "vector_size": VECTOR_SIZE,
        "row_count": len(chunks),
        "chunks_sha256": hashlib.sha256(chunks_jsonl.encode("utf-8")).hexdigest(),
    }
    manifest_json = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    version = hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()[:12]
    index_dir = DATA_DIR / "index" / f"{filing_id}-{version}"

    if not index_dir.exists():
        vectors = np.concatenate([
            encoder.encode(passages[start:start + BATCH_SIZE])
            for start in range(0, len(passages), BATCH_SIZE)
        ])

        index_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=index_dir.parent) as temp_dir:
            staged_index = Path(temp_dir) / "index"
            staged_index.mkdir()
            np.save(staged_index / "vectors.npy", vectors, allow_pickle=False)
            (staged_index / "chunks.jsonl").write_bytes(chunks_jsonl.encode("utf-8"))
            (staged_index / "manifest.json").write_text(manifest_json, encoding="utf-8")
            try:
                staged_index.rename(index_dir)
            except FileExistsError:
                if not index_dir.is_dir():
                    raise

    print(f"Indexed {len(chunks)} passages from {filing_id}.")
    print(f"Index folder: {index_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the local SEC filing index.")
    parser.add_argument("--filing", required=True, help="A filing ID from filings.json.")
    args = parser.parse_args()
    build_index(find_filing(args.filing))