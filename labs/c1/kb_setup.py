"""
Build a ChromaDB knowledge-base collection from markdown IT-issue articles
and run sample queries against it.

Requirements:
    pip install chromadb

Usage:
    python kb_setup.py

Expects markdown files in ./data/kb/*.md. Each file may start with a
top-level "# Title" and contain one or more "## Heading" sections. The
script splits every file at its "## " headings into separate chunks,
stores them in a ChromaDB collection called "isdo_kb", then runs four
sample queries and prints the best-matching article + confidence score
for each.
"""

import re
from pathlib import Path

import chromadb

KB_DIR = Path("data/kb")
DB_DIR = Path("chroma_db")          # persisted on disk so you can re-query later
COLLECTION_NAME = "isdo_kb"

HEADING_RE = re.compile(r"^##\s+(.*)$", re.MULTILINE)


def split_into_chunks(text: str):
    """Split a markdown article into (heading, chunk_text) pairs at '## ' headings."""
    matches = list(HEADING_RE.finditer(text))
    chunks = []

    # Anything before the first "## " heading (e.g. the "# Title" + intro)
    intro_end = matches[0].start() if matches else len(text)
    intro = text[:intro_end].strip()
    if intro:
        title_match = re.search(r"^#\s+(.*)$", intro, re.MULTILINE)
        heading = title_match.group(1).strip() if title_match else "Introduction"
        chunks.append((heading, intro))

    # Each "## " section
    for i, m in enumerate(matches):
        heading = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        chunk_text = f"## {heading}\n\n{content}" if content else f"## {heading}"
        chunks.append((heading, chunk_text))

    return chunks


def load_chunks():
    """Read every .md file in KB_DIR and return a flat list of chunk records."""
    all_chunks = []
    md_files = sorted(KB_DIR.glob("*.md"))

    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8")
        for idx, (heading, chunk_text) in enumerate(split_into_chunks(text)):
            all_chunks.append(
                {
                    "id": f"{md_file.stem}__{idx}",
                    "document": chunk_text,
                    "metadata": {"source": md_file.name, "heading": heading},
                }
            )

    return all_chunks, md_files


def build_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))

    # Start fresh each run so re-running the script doesn't duplicate chunks
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(COLLECTION_NAME)

    chunks, md_files = load_chunks()
    if not chunks:
        raise SystemExit(f"No markdown files found in {KB_DIR.resolve()}")

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["document"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )

    print(
        f"Indexed {len(chunks)} chunks from {len(md_files)} articles "
        f"into collection '{COLLECTION_NAME}' (stored in ./{DB_DIR}/).\n"
    )
    return collection


# Adjust these to match the actual topics covered by your 5 articles.
SAMPLE_QUERIES = [
    "How do I fix a printer that won't print?",
    "My VPN keeps disconnecting, what should I do?",
    "Computer is running very slow, how do I speed it up?",
    "I forgot my password and got locked out of my account",
]


def run_queries(collection):
    print("Sample query results:\n")
    for query in SAMPLE_QUERIES:
        result = collection.query(query_texts=[query], n_results=1)
        distance = result["distances"][0][0]
        metadata = result["metadatas"][0][0]
        # Chroma's default embedding uses cosine distance (0 = identical).
        # Convert to a 0-1 confidence score for readability.
        confidence = 1 / (1 + distance)

        print(f"Query: {query}")
        print(f"  Best match : {metadata['source']}  (section: {metadata['heading']})")
        print(f"  Confidence : {confidence:.4f}  (distance: {distance:.4f})")
        print()


if __name__ == "__main__":
    collection = build_collection()
    run_queries(collection)
