import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from app.knowledge_base.retriever import retrieve_context
from app.knowledge_base.sources import PROJECT_SLUG
from app.schemas.build_project_architecture import ProjectArchitecture


PROJECTS_ROOT = Path(__file__).resolve().parents[1] / "docs" / "projects"

ARCHITECTURE_QUERY = (
    "project technology stack architecture components integrations "
    "data persistence implementation conventions and constraints"
)


def get_project_architecture_path(project: str) -> Path:
    if not PROJECT_SLUG.fullmatch(project):
        raise ValueError(f"Invalid project slug: {project!r}")

    projects_root = PROJECTS_ROOT.resolve()
    project_dir = projects_root / project

    if project_dir.is_symlink():
        raise ValueError("Project folder cannot be a symlink.")

    if not project_dir.is_dir():
        raise FileNotFoundError(f"Project folder not found: {project_dir}")

    if project_dir.resolve().parent != projects_root:
        raise ValueError("Project must be a direct child of projects/.")

    return project_dir / "project_architecture.json"


def save_project_architecture(
    project: str,
    architecture: ProjectArchitecture,
) -> Path:
    if architecture.project != project:
        raise ValueError(
            f"Architecture belongs to {architecture.project!r}; "
            f"expected {project!r}."
        )

    path = get_project_architecture_path(project)
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(
        architecture.model_dump_json(indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)
    return path


def generate_project_architecture(project: str) -> ProjectArchitecture:
    if not PROJECT_SLUG.fullmatch(project):
        raise ValueError(f"Invalid project slug: {project!r}")

    load_dotenv()
    chunks = retrieve_context(ARCHITECTURE_QUERY, project)

    source_catalog = {}
    for chunk in chunks:
        title = Path(chunk.source_path).stem.replace("-", " ").replace("_", " ").title()
        source_catalog.setdefault(
            chunk.source_id,
            {"title": title, "path": chunk.source_path},
        )

    context = "\n\n".join(
        f"[{chunk.source_id}] {chunk.source_path}\n"
        f"{chunk.heading_path}\n{chunk.text}"
        for chunk in chunks
    )

    prompt = f"""
Create a source-grounded architecture profile for project "{project}".

Use only the retrieved project context as evidence. Do not invent technologies,
components, integrations, platforms, or project conventions. Mark a technology
or component as "existing" only when the context supports that. Use "recommended"
only when the context explicitly recommends it. Use "unknown" when its status
cannot be determined.

If a section has no supported information, return an empty list. If the context
contains no useful architecture information, say so briefly in the summary.

For source references:
- Use only source IDs from the allowed source list.
- Copy each source title and path exactly.
- Include only sources that support information in the architecture.

Set the project field to exactly "{project}".

<retrieved_project_context>
{context or "No project documents were retrieved."}
</retrieved_project_context>

<allowed_sources>
{json.dumps(source_catalog, indent=2)}
</allowed_sources>
"""

    model = ChatOllama(
        model=os.environ["OLLAMA_MODEL"],
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "32768")),
        temperature=0,
        reasoning=False,
    )

    structured_model = model.with_structured_output(
        ProjectArchitecture,
        method="json_schema",
    )

    architecture = structured_model.invoke(prompt)

    if architecture.project != project:
        raise ValueError(
            f"Model returned project {architecture.project!r}; "
            f"expected {project!r}."
        )

    seen_source_ids = set()
    for reference in architecture.source_references:
        if reference.source_id in seen_source_ids:
            raise ValueError(
                f"Duplicate source reference: {reference.source_id}"
            )
        seen_source_ids.add(reference.source_id)

        expected = source_catalog.get(reference.source_id)
        if expected is None:
            raise ValueError(
                f"Architecture used an unretrieved source ID: "
                f"{reference.source_id}"
            )

        if reference.path != expected["path"] or reference.title != expected["title"]:
            raise ValueError(
                f"Architecture changed the title or path for "
                f"{reference.source_id}"
            )

    save_project_architecture(project, architecture)
    return architecture


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project", help="Project slug, such as clippy")
    args = parser.parse_args()

    architecture = generate_project_architecture(args.project)
    path = get_project_architecture_path(args.project)
    print(f"Saved project architecture to {path}")
    print(architecture.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
