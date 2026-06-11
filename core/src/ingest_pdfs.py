import os
import hashlib
import datetime
import uuid
from pathlib import Path
from pypdf import PdfReader

import sys

# Allow running as a script: make core/src importable without requiring package __init__.py files
CORE_SRC_DIR = Path(__file__).resolve().parent
if str(CORE_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_SRC_DIR))

from db_manager import get_db_connection, initialize_db

from html.parser import HTMLParser
from typing import Optional
import zipfile
import tempfile

# Configuration
COPILOT_FOLDERS = {
    "eng": "eng-copilot",
    "fin": "fin-copilot",
    "math": "math-copilot",
    "research": "research-copilot",
}

CHUNK_SIZE_CHARS = 1200
CHUNK_OVERLAP_CHARS = 200


def get_phoenix_root() -> Path:
    """Resolve Phoenix root by walking up from this file."""
    here = Path(__file__).resolve()
    for parent in [here.parent] + list(here.parents):
        if (parent / "core").is_dir() and (parent / "eng-copilot").is_dir():
            return parent
    raise RuntimeError("Could not locate Phoenix root (expected folders: core/ and eng-copilot/).")


def calculate_file_hash(file_path):
    """Calculates the SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        # Read and update hash string in blocks of 4K
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if data:
            self._parts.append(data)

    def get_text(self) -> str:
        # Collapse whitespace a bit
        return " ".join(" ".join(self._parts).split())


def html_to_text(html: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(html)
    return parser.get_text()


def calculate_dir_hash(dir_path: str) -> tuple[str, int, int]:
    """Return (sha256, total_size_bytes, max_mtime_ns) for a directory by hashing relpaths + bytes in sorted order."""
    base = Path(dir_path)
    sha256_hash = hashlib.sha256()
    total_size = 0
    max_mtime_ns = 0

    files: list[Path] = [p for p in base.rglob('*') if p.is_file()]
    files.sort(key=lambda p: str(p.relative_to(base)).lower())

    for p in files:
        try:
            rel = str(p.relative_to(base)).encode('utf-8', errors='ignore')
            sha256_hash.update(rel)
            sha256_hash.update(b'\n')
            st = p.stat()
            total_size += st.st_size
            if st.st_mtime_ns > max_mtime_ns:
                max_mtime_ns = st.st_mtime_ns
            with open(p, 'rb') as f:
                for byte_block in iter(lambda: f.read(4096), b''):
                    sha256_hash.update(byte_block)
        except Exception:
            # If one file can't be read, keep going; hash will reflect whatever was readable.
            continue

    return sha256_hash.hexdigest(), total_size, max_mtime_ns


def extract_text_from_pdf(pdf_path: str) -> list[tuple[int, str]] | None:
    """Extract text from a PDF file, returning a list of (page_num, page_text)."""
    pages: list[tuple[int, str]] = []
    try:
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            pages.append((page_num, page_text))
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {e}")
        return None
    return pages


def extract_text_from_epub_dir(epub_dir: str) -> list[tuple[str, str]] | None:
    """Extract text from an expanded EPUB directory. Returns a list of (section_id, text)."""
    base = Path(epub_dir)
    if not base.is_dir():
        return None

    # Prefer XHTML/HTML content
    candidates: list[Path] = []
    for ext in ('.xhtml', '.html', '.htm'):
        candidates.extend(list(base.rglob(f'*{ext}')))

    candidates = [p for p in candidates if p.is_file()]
    candidates.sort(key=lambda p: str(p.relative_to(base)).lower())

    sections: list[tuple[str, str]] = []
    for p in candidates:
        try:
            raw = p.read_text(encoding='utf-8', errors='ignore')
            txt = html_to_text(raw)
            if txt.strip():
                sections.append((str(p.relative_to(base)), txt))
        except Exception:
            continue

    return sections


def extract_text_from_epub_file(epub_path: str) -> list[tuple[str, str]] | None:
    """Extract text from a .epub file by unzipping to a temp dir, then parsing HTML/XHTML."""
    p = Path(epub_path)
    if not p.is_file():
        return None

    try:
        with tempfile.TemporaryDirectory(prefix='phi_epub_') as td:
            with zipfile.ZipFile(str(p), 'r') as z:
                z.extractall(td)
            return extract_text_from_epub_dir(td)
    except Exception as e:
        print(f"Error extracting text from {epub_path}: {e}")
        return None


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[tuple[str, int, int]]:
    """Chunk text by characters, returning (chunk, char_start, char_end)."""
    if not text:
        return []

    text_len = len(text)
    chunks: list[tuple[str, int, int]] = []
    start = 0

    # Defensive: ensure sensible overlap
    overlap = max(0, min(overlap, chunk_size - 1))

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end]
        chunks.append((chunk, start, end))
        if end == text_len:
            break
        start = end - overlap

    return chunks


def ingest_pdf(copilot_name: str, file_path: str, run_id: str, con) -> None:
    """Ingest a single PDF file into the database and the copilot KB."""
    try:
        phoenix_root = get_phoenix_root()
        current_time = datetime.datetime.now()

        file_stats = os.stat(file_path)
        sha256 = calculate_file_hash(file_path)
        sha8 = sha256[:8]
        file_mtime_ns = file_stats.st_mtime_ns
        file_size_bytes = file_stats.st_size
        file_name = os.path.basename(file_path)
        file_title = os.path.splitext(file_name)[0]
        file_type = "pdf"

        # If exact (path, sha256) already exists, skip.
        existing = con.execute(
            "SELECT doc_id FROM documents WHERE path = ? AND sha256 = ?",
            [file_path, sha256],
        ).fetchone()
        if existing:
            print(f"Skipping {file_path}: already ingested with same SHA256.")
            con.execute(
                "INSERT INTO ingest_events VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, file_path, sha256, "skipped", None, current_time),
            )
            return

        # If this path existed before with different sha, version the stored path to avoid uniqueness issues.
        prior_path = con.execute(
            "SELECT doc_id, sha256 FROM documents WHERE path = ? ORDER BY ingested_at DESC LIMIT 1",
            [file_path],
        ).fetchone()
        stored_path = file_path
        if prior_path and prior_path[1] != sha256:
            stored_path = f"{file_path}::sha256:{sha8}"

        # Insert new document row and get doc_id (DuckDB-safe).
        doc_id = con.execute(
            """
            INSERT INTO documents (copilot, path, sha256, mtime_ns, size_bytes, title, file_type, ingested_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING doc_id
            """,
            (copilot_name, stored_path, sha256, file_mtime_ns, file_size_bytes, file_title, file_type, current_time),
        ).fetchone()[0]

        print(f"Inserted document {file_path} (doc_id: {doc_id})")

        # Extract text per page
        pages = extract_text_from_pdf(file_path)
        if pages is None:
            con.execute(
                "INSERT INTO ingest_events VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, file_path, sha256, "failed", "Text extraction failed", current_time),
            )
            return

        # Save extracted text to KB (create-only, never overwrite)
        copilot_root = phoenix_root / f"{copilot_name}-copilot"
        kb_extracted_dir = copilot_root / "kb" / "extracted"
        kb_extracted_dir.mkdir(parents=True, exist_ok=True)
        kb_extracted_file_path = kb_extracted_dir / f"{file_title}__sha256_{sha8}.md"

        extracted_md = [f"# Source: {Path(file_path).resolve()}\n", f"# SHA256: {sha256}\n\n"]
        for page_num, page_text in pages:
            if not (page_text or "").strip():
                continue
            extracted_md.append(f"## Page {page_num}\n\n{page_text}\n\n")

        try:
            with open(kb_extracted_file_path, "x", encoding="utf-8") as f:
                f.write("".join(extracted_md))
            print(f"Extracted text saved to {kb_extracted_file_path}")
        except FileExistsError:
            # Already extracted for this exact content; keep DB versioning but do not overwrite the file.
            pass

        # Chunk per page and insert into chunks table with page numbers + offsets
        chunk_count = 0
        for page_num, page_text in pages:
            if not (page_text or "").strip():
                continue
            page_chunks = chunk_text(page_text)
            for i, (chunk_content, char_start, char_end) in enumerate(page_chunks):
                chunk_id = str(uuid.uuid4())
                con.execute(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text, char_start, char_end, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (chunk_id, doc_id, copilot_name, page_num, i, chunk_content, char_start, char_end, current_time),
                )
                chunk_count += 1

        print(f"Inserted {chunk_count} chunks for {file_name}")

        con.execute("INSERT INTO ingest_events VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, file_path, sha256, "ingested", None, current_time))

    except Exception as e:
        print(f"Error ingesting {file_path}: {e}")
        con.execute("INSERT INTO ingest_events VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, file_path, sha256, "failed", str(e), current_time))
        # Important: re-raise the exception to ensure the run status can be marked as 'error'
        # in the main function's outer try-except block.
        raise


def ingest_epub(copilot_name: str, file_path: str, run_id: str, con) -> None:
    """Ingest an EPUB (.epub file or expanded .epub directory) into the database and the copilot KB."""
    try:
        phoenix_root = get_phoenix_root()
        current_time = datetime.datetime.now()

        p = Path(file_path)
        file_type = "epub"

        if p.is_dir() and p.name.lower().endswith('.epub'):
            sha256, total_size_bytes, file_mtime_ns = calculate_dir_hash(str(p))
            title = p.stem
            sections = extract_text_from_epub_dir(str(p))
        elif p.is_file() and p.suffix.lower() == '.epub':
            # Hash the epub file bytes
            sha256 = calculate_file_hash(str(p))
            st = p.stat()
            total_size_bytes = st.st_size
            file_mtime_ns = st.st_mtime_ns
            title = p.stem
            sections = extract_text_from_epub_file(str(p))
        else:
            return

        sha8 = sha256[:8]

        # Skip if exact (path, sha256) already exists
        existing = con.execute(
            "SELECT doc_id FROM documents WHERE path = ? AND sha256 = ?",
            [str(p), sha256],
        ).fetchone()
        if existing:
            print(f"Skipping {p}: already ingested with same SHA256.")
            con.execute(
                "INSERT INTO ingest_events VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, str(p), sha256, "skipped", None, current_time),
            )
            return

        # Version stored path if same path was previously ingested with different sha
        prior_path = con.execute(
            "SELECT doc_id, sha256 FROM documents WHERE path = ? ORDER BY ingested_at DESC LIMIT 1",
            [str(p)],
        ).fetchone()
        stored_path = str(p)
        if prior_path and prior_path[1] != sha256:
            stored_path = f"{str(p)}::sha256:{sha8}"

        doc_id = con.execute(
            """
            INSERT INTO documents (copilot, path, sha256, mtime_ns, size_bytes, title, file_type, ingested_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING doc_id
            """,
            (copilot_name, stored_path, sha256, file_mtime_ns, total_size_bytes, title, file_type, current_time),
        ).fetchone()[0]

        print(f"Inserted document {p} (doc_id: {doc_id})")

        if not sections:
            con.execute(
                "INSERT INTO ingest_events VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, str(p), sha256, "failed", "EPUB extraction produced no text", current_time),
            )
            return

        # Save extracted text to KB (create-only)
        copilot_root = phoenix_root / f"{copilot_name}-copilot"
        kb_extracted_dir = copilot_root / "kb" / "extracted"
        kb_extracted_dir.mkdir(parents=True, exist_ok=True)
        kb_extracted_file_path = kb_extracted_dir / f"{title}__sha256_{sha8}.md"

        extracted_md = [f"# Source: {p.resolve()}\n", f"# SHA256: {sha256}\n\n"]
        for section_id, text in sections:
            if not text.strip():
                continue
            extracted_md.append(f"## {section_id}\n\n{text}\n\n")

        try:
            with open(kb_extracted_file_path, "x", encoding="utf-8") as f:
                f.write("".join(extracted_md))
            print(f"Extracted text saved to {kb_extracted_file_path}")
        except FileExistsError:
            pass

        # Chunk sections and insert into chunks table
        chunk_count = 0
        chunk_index = 0
        for section_id, text in sections:
            if not text.strip():
                continue
            section_chunks = chunk_text(text)
            for chunk_content, char_start, char_end in section_chunks:
                chunk_id = str(uuid.uuid4())
                con.execute(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text, char_start, char_end, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (chunk_id, doc_id, copilot_name, None, chunk_index, chunk_content, char_start, char_end, current_time),
                )
                chunk_count += 1
                chunk_index += 1

        print(f"Inserted {chunk_count} chunks for {p.name}")

        con.execute(
            "INSERT INTO ingest_events VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, str(p), sha256, "ingested", None, current_time),
        )

    except Exception as e:
        print(f"Error ingesting {file_path}: {e}")
        try:
            con.execute(
                "INSERT INTO ingest_events VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, str(file_path), None, "failed", str(e), datetime.datetime.now()),
            )
        except Exception:
            pass
        raise


def main():
    initialize_db() # Ensure DB is initialized

    run_id = str(uuid.uuid4())
    started_at = datetime.datetime.now()
    ingest_status = "ok"
    ingest_notes = "Ingestion started"

    with get_db_connection() as con:
        try:
            con.execute("INSERT INTO ingest_runs VALUES (?, ?, ?, ?, ?)",
                        (run_id, started_at, None, "running", ingest_notes))
            
            phoenix_root = get_phoenix_root()

            for copilot_prefix, folder_name in COPILOT_FOLDERS.items():
                inbox_dir = phoenix_root / folder_name / "inbox"

                if not inbox_dir.exists():
                    print(f"Inbox path not found: {inbox_dir}. Skipping.")
                    continue

                print(f"Scanning inbox: {inbox_dir} for copilot: {copilot_prefix}")
                for root, dirs, files in os.walk(str(inbox_dir)):
                    # Treat expanded EPUB directories as single documents and do not descend into them
                    for d in list(dirs):
                        if d.lower().endswith(".epub"):
                            epub_dir_path = os.path.join(root, d)
                            ingest_epub(copilot_prefix, epub_dir_path, run_id, con)
                            dirs.remove(d)

                    for file_name in files:
                        lower = file_name.lower()
                        full_file_path = os.path.join(root, file_name)
                        if lower.endswith(".pdf"):
                            ingest_pdf(copilot_prefix, full_file_path, run_id, con)
                        elif lower.endswith(".epub"):
                            ingest_epub(copilot_prefix, full_file_path, run_id, con)
            
            ended_at = datetime.datetime.now()
            con.execute("UPDATE ingest_runs SET ended_at = ?, status = ? WHERE run_id = ?",
                        (ended_at, ingest_status, run_id))
            print(f"Ingestion run {run_id} completed successfully.")

        except Exception as e:
            ingest_status = "error"
            ingest_notes = f"Ingestion failed: {str(e)}"
            print(f"Ingestion run {run_id} failed with error: {e}")
            ended_at = datetime.datetime.now()
            con.execute("UPDATE ingest_runs SET ended_at = ?, status = ?, notes = ? WHERE run_id = ?",
                        (ended_at, ingest_status, ingest_notes, run_id))

if __name__ == "__main__":
    main()in()