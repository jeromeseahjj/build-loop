import argparse
import os
from dataclasses import dataclass

import lancedb
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings

from .indexer import DATABASE_PATH, TABLE_NAME
from .sources import PROJECT_SLUG


@dataclass(frozen=True)
class RetrievedChunk:
    source_id: str
    source_path: str
    document_type: str
    heading_path: str
    text: str
    distance: float | None


def retrieve_context(
    requirement: str,
    project: str,
    limit: int = 5,
) -> list[RetrievedChunk]:
    """Find the most relevant chunks belonging to one project."""
    if not requirement.strip():
        raise ValueError("Requirement cannot be empty.")

    if not PROJECT_SLUG.fullmatch(project):
        raise ValueError(f"Invalid project slug: {project!r}")

    if limit < 1:
        raise ValueError("Limit must be at least 1.")

    load_dotenv()

    db = lancedb.connect(str(DATABASE_PATH))
    if TABLE_NAME not in db:
        return []

    table = db.open_table(TABLE_NAME)

    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    query_vector = embeddings.embed_query(requirement)

    columns = [
        "project",
        "source_path",
        "document_type",
        "heading_path",
        "text",
        "_distance",
    ]
    available_columns = set(table.schema.names)
    selected_columns = [
        column for column in columns if column in available_columns
    ]
    selected_columns.append("_distance")
    rows = (
        table.search(query_vector)
        .where(f"project = '{project}'")
        .limit(limit)
        .select(selected_columns)
        .to_list()
    )

    source_ids: dict[str, str] = {}
    results = []

    for row in rows:
        # Keep a second check so unexpected cross-project rows never escape.
        if row["project"] != project:
            continue

        source_path = row["source_path"]
        if source_path not in source_ids:
            source_ids[source_path] = f"DOC-{len(source_ids) + 1:03d}"

        results.append(
            RetrievedChunk(
                source_id=source_ids[source_path],
                source_path=source_path,
                document_type=row["document_type"],
                heading_path=row.get("heading_path", ""),
                text=row["text"],
                distance=row.get("_distance"),
            )
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project", help="Project slug, such as my-project")
    parser.add_argument("requirement", help="Requirement to search for")
    args = parser.parse_args()

    chunks = retrieve_context(args.requirement, args.project)

    if not chunks:
        print("No matching chunks found.")
        return

    for chunk in chunks:
        print(f"[{chunk.source_id}] {chunk.source_path}")
        if chunk.heading_path:
            print(f"Heading: {chunk.heading_path}")
        print(chunk.text)
        print()


if __name__ == "__main__":
    main()