import argparse
import hashlib
import json
import os
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

import numpy as np
import requests
from bs4 import BeautifulSoup, Comment, NavigableString, XMLParsedAsHTMLWarning

from encoder import MODEL_REVISION, VECTOR_SIZE, TextEncoder


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHUNK_TOKENS = 180
OVERLAP_TOKENS = 30
BATCH_SIZE = 16


def download_filing(url):
    # The SEC asks automated clients to identify themselves with a contact.
    contact = os.environ.get("SEC_CONTACT_EMAIL", "").strip()
    if not contact or contact == "you@example.com":
        raise ValueError("Set SEC_CONTACT_EMAIL in PowerShell to your email address.")

    # Space out network requests. Cached filings skip this function.
    time.sleep(0.2)
    response = requests.get(
        url,
        headers={"User-Agent": f"AI Equity Research Assistant {contact}"},
        timeout=30,
    )
    response.raise_for_status()
    return response.content


def find_item_anchor(soup, item):
    # Use the table-of-contents link to locate the section in the body.
    # Normalizing whitespace also handles AMD's nonbreaking spaces.
    for link in soup.find_all("a", href=True):
        label = " ".join(link.get_text(" ", strip=True).split()).rstrip(".").casefold()
        href = link["href"]
        if label != item.casefold() or not href.startswith("#"):
            continue

        anchor = unquote(href[1:])
        target = soup.find(id=anchor)
        if target is None:
            target = soup.find("a", attrs={"name": anchor})
        if target is not None:
            return target, href

    raise ValueError(f"Could not find a body link for {item}.")


def read_item_text(start, end, item):
    # Walk the HTML in reading order until the next section begins.
    parts = []
    for node in start.next_elements:
        if node is end:
            break
        if isinstance(node, NavigableString) and not isinstance(node, Comment):
            text = " ".join(node.split())
            if text:
                parts.append(text)
    else:
        raise ValueError(f"Could not find the end of {item}.")

    if not parts:
        raise ValueError(f"{item} contained no extractable text.")

    return " ".join(parts)

def read_mda_text(start, end):
    # Group text by its HTML block so standalone headings keep their own lines.
    blocks = []
    previous_block = None

    for node in start.next_elements:
        if node is end:
            break
        if not isinstance(node, NavigableString) or isinstance(node, Comment):
            continue

        text = " ".join(node.split())
        if not text or node.find_parent("table") is not None:
            continue

        block = node.find_parent(
            ["div", "p", "li", "h1", "h2", "h3", "h4", "h5", "h6"]
        )
        if not blocks or block is not previous_block:
            blocks.append((block, []))
            previous_block = block
        blocks[-1][1].append(text)
    else:
        raise ValueError("Could not find the end of Item 7.")

    paragraphs = []
    for block, parts in blocks:
        text = " ".join(parts)
        style = block.get("style", "").replace(" ", "").lower() if block is not None else ""
        if text.replace(" ", "").casefold() == "tableofcontents":
            continue
        if text.isdecimal() and "text-align:center" in style:
            continue
        paragraphs.append(text)

    if not paragraphs:
        raise ValueError("Item 7 contained no extractable prose.")

    return "\n\n".join(paragraphs)

def extract_items(html):
    # These are inline XBRL filings. We use the HTML parser because we
    # want the reader-facing text and its section links.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")

    # Remove hidden filing metadata and repeated navigation links.
    for tag in soup.find_all(["script", "style", "ix:header", "ix:hidden"]):
        if tag.parent is not None:
            tag.decompose()

    for link in soup.find_all("a", href=True):
        label = " ".join(link.get_text().split()).casefold()
        if label == "table of contents":
            link.decompose()

    business, business_fragment = find_item_anchor(soup, "Item 1")
    risks, risks_fragment = find_item_anchor(soup, "Item 1A")
    next_item, _ = find_item_anchor(soup, "Item 1B")
    mda, mda_fragment = find_item_anchor(soup, "Item 7")
    market_risk, _ = find_item_anchor(soup, "Item 7A")

    # Each tuple holds the section label, chunk ID component, SEC link, and text.
    return [
        ("Item 1", "item1", business_fragment, read_item_text(business, risks, "Item 1")),
        ("Item 1A", "item1a", risks_fragment, read_item_text(risks, next_item, "Item 1A")),
        ("Item 7", "item7", mda_fragment, read_mda_text(mda, market_risk)),
    ]


def read_filing(filing):
    cache_path = DATA_DIR / "raw" / f"{filing['filing_id']}.html"
    cached = cache_path.is_file()
    html = cache_path.read_bytes() if cached else download_filing(filing["source_url"])

    try:
        sections = extract_items(html)
    except ValueError as error:
        raise ValueError(f"{filing['filing_id']}: {error}") from error

    # Cache new downloads after extraction succeeds. A temporary file keeps
    # an interrupted write from leaving incomplete HTML in the cache.
    if not cached:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_path.parent) as temp_dir:
            staged_html = Path(temp_dir) / cache_path.name
            staged_html.write_bytes(html)
            staged_html.replace(cache_path)

    return html, sections


def split_passages(text, encoder):
    # Token offsets point back to the original text. Use those offsets to
    # slice the passage so we can display and cite the original wording.
    offsets = encoder.tokenizer.encode(text, add_special_tokens=False).offsets
    step = CHUNK_TOKENS - OVERLAP_TOKENS

    for start in range(0, len(offsets), step):
        end = min(start + CHUNK_TOKENS, len(offsets))
        yield text[offsets[start][0]:offsets[end - 1][1]]

        if end == len(offsets):
            break


def build_index(filings):
    encoder = TextEncoder()
    chunks = []
    source_hashes = {}

    for filing in filings:
        filing_id = filing["filing_id"]
        html, sections = read_filing(filing)
        source_hashes[filing_id] = hashlib.sha256(html).hexdigest()

        for item, item_id, fragment, text in sections:
            passages = list(split_passages(text, encoder))
            if not passages:
                raise ValueError(f"{filing_id} {item} produced no passages.")

            # Keep filing metadata with each passage so retrieval can filter
            # by fiscal year and link directly to the correct SEC section.
            for number, passage in enumerate(passages, start=1):
                chunks.append({
                    **filing,
                    "chunk_id": f"{filing_id}:{item_id}:{number:04d}",
                    "item": item,
                    "source_url": filing["source_url"] + fragment,
                    "text": passage,
                })

            print(f"{filing_id} {item}: {len(passages)} passages")

    chunks_bytes = "".join(
        json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks
    ).encode("utf-8")

    # The manifest records which filings, model, and chunk settings produced
    # this index. The chunk checksum lets the app detect a mismatched file.
    manifest = {
        "filings": filings,
        "source_sha256_by_filing": source_hashes,
        "encoder_revision": MODEL_REVISION,
        "chunk_tokens": CHUNK_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS,
        "vector_size": VECTOR_SIZE,
        "row_count": len(chunks),
        "chunks_sha256": hashlib.sha256(chunks_bytes).hexdigest(),
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    version = hashlib.sha256(manifest_bytes).hexdigest()[:12]
    index_name = "corpus" if len(filings) > 1 else filings[0]["filing_id"]
    index_dir = DATA_DIR / "index" / f"{index_name}-{version}"

    if not index_dir.exists():
        # Encode in batches to limit memory use. The order stays identical
        # to chunks.jsonl, so vector row N belongs to passage row N.
        texts = [chunk["text"] for chunk in chunks]
        vectors = np.concatenate([
            encoder.encode(texts[start:start + BATCH_SIZE])
            for start in range(0, len(texts), BATCH_SIZE)
        ])

        # Make the index visible to the app after all three files are ready.
        index_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=index_dir.parent) as temp_dir:
            staged_index = Path(temp_dir) / "index"
            staged_index.mkdir()
            np.save(staged_index / "vectors.npy", vectors, allow_pickle=False)
            (staged_index / "chunks.jsonl").write_bytes(chunks_bytes)
            (staged_index / "manifest.json").write_bytes(manifest_bytes)
            try:
                staged_index.rename(index_dir)
            except OSError:
                if not (index_dir / "manifest.json").is_file():
                    raise

    print(f"Indexed {len(chunks)} passages from {len(filings)} filing(s).")
    print(f"Index folder: {index_dir}")


def main():
    parser = argparse.ArgumentParser(description="Build a local SEC filing index.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true", help="Index every filing.")
    selection.add_argument("--filing", help="Index one filing by ID.")
    args = parser.parse_args()

    # filings.json is the input list. The manifest written by build_index()
    # records the specific index produced from that list.
    manifest = json.loads((ROOT / "filings.json").read_text(encoding="utf-8-sig"))
    filings = manifest["filings"]
    if not args.all:
        filings = [filing for filing in filings if filing["filing_id"] == args.filing]
    if not filings:
        parser.error("No filings matched the requested selection.")

    build_index(filings)


if __name__ == "__main__":
    main()