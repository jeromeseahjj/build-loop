import argparse
import hashlib
import os
from pathlib import Path

import lancedb
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from .sources import resolve_project_documents

TABLE_NAME = "project_chunks"
DATABASE_PATH = Path(__file__).resolve().parents[2] / ".data" / "lancedb"

MARKDOWN_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
        ("####", "h4"),
    ],
    strip_headers=True,
)

LONG_SECTION_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=120,
)


def _split_markdown(content: str) -> list[tuple[str, str]]:
    chunks = []

    for section in MARKDOWN_SPLITTER.split_text(content):
        heading_path = " > ".join(
            section.metadata[key]
            for key in ("h1", "h2", "h3", "h4")
            if key in section.metadata
        )
        body = section.page_content.strip()

        if not body:
            continue

        if len(body) > 900:
            section_chunks = LONG_SECTION_SPLITTER.split_text(body)
        else:
            section_chunks = [body]

        for text in section_chunks:
            if heading_path:
                text = f"{heading_path}\n\n{text}"

            chunks.append((heading_path, text))

    return chunks


def _sql_literal(value: str) -> str:
    """Escape a value used inside a LanceDB SQL filter."""
    return "'" + value.replace("'", "''") + "'"


def _get_existing_hashes(table, project: str) -> dict[str, str]:
    """Return each indexed source path and its content hash for this project."""
    project_filter = f"project = {_sql_literal(project)}"

    rows = (
        table.search()
        .where(project_filter)
        .select(["source_path", "content_hash"])
        .to_list()
    )

    return {row["source_path"]: row["content_hash"] for row in rows}


def index_project(
    project: str,
    database_path: Path = DATABASE_PATH,
) -> int:
    """Index new or changed Markdown chunks and remove stale chunks."""
    load_dotenv()

    documents = resolve_project_documents(project)

    db = lancedb.connect(str(database_path))
    table = None
    existing_hashes: dict[str, str] = {}

    if TABLE_NAME in db.table_names():
        table = db.open_table(TABLE_NAME)
        existing_hashes = _get_existing_hashes(table, project)

    current_documents = {}
    for document in documents:
        content_hash = hashlib.sha256(document.content.encode("utf-8")).hexdigest()
        current_documents[document.source_path] = (document, content_hash)

    changed_paths = {
        path
        for path, (_, content_hash) in current_documents.items()
        if existing_hashes.get(path) != content_hash
    }
    deleted_paths = set(existing_hashes) - set(current_documents)
    paths_to_remove = changed_paths | deleted_paths

    chunks = []
    for source_path in sorted(changed_paths):
        document, content_hash = current_documents[source_path]

        for chunk_number, (heading_path, text) in enumerate(
            _split_markdown(document.content)
        ):
            chunks.append((document, content_hash, chunk_number, heading_path, text))

    if chunks:
        embeddings = OllamaEmbeddings(
            model=os.getenv(
                "OLLAMA_EMBEDDING_MODEL",
                "nomic-embed-text",
            ),
            base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434",
            ),
        )

        vectors = embeddings.embed_documents([chunk[4] for chunk in chunks])

        records = []
        for chunk, vector in zip(chunks, vectors):
            document, content_hash, chunk_number, heading_path, text = chunk
            chunk_id = hashlib.sha256(
                (
                    f"{project}\0{document.source_path}\0"
                    f"{content_hash}\0{chunk_number}"
                ).encode("utf-8")
            ).hexdigest()

            records.append(
                {
                    "id": chunk_id,
                    "project": document.project,
                    "heading_path": heading_path,
                    "document_type": document.document_type,
                    "source_path": document.source_path,
                    "content_hash": content_hash,
                    "chunk_number": chunk_number,
                    "text": text,
                    "vector": vector,
                }
            )
    else:
        records = []

    if table is None:
        if records:
            db.create_table(TABLE_NAME, data=records)
        return len(records)

    for source_path in sorted(paths_to_remove):
        table.delete(
            f"project = {_sql_literal(project)} "
            f"AND source_path = {_sql_literal(source_path)}"
        )

    if records:
        table.add(records)

    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project", help="Project folder slug, such as build-loop")
    args = parser.parse_args()

    count = index_project(args.project)
    print(f"Indexed {count} chunks for {args.project}.")


if __name__ == "__main__":
    main()
