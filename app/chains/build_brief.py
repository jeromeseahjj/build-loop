import argparse
import hashlib
import json
import math
import os
import re

from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from app.chains.build_backlog import load_backlog, save_backlog
from app.knowledge_base.retriever import retrieve_context
from app.knowledge_base.sources import PROJECT_SLUG
from app.schemas.build_backlog import BacklogItem
from app.schemas.build_brief import BuildBrief

PROJECTS_ROOT = Path(__file__).resolve().parents[1] / "docs" / "projects"


def create_build_brief(requirement: str, project: str) -> BuildBrief:
    load_dotenv()

    chunks = retrieve_context(requirement, project)

    source_catalog = {}
    for chunk in chunks:
        title = Path(chunk.source_path).stem.replace("-", " ").replace("_", " ").title()
        source_catalog.setdefault(
            chunk.source_id,
            {"title": title, "path": chunk.source_path},
        )

    context = "\n\n".join(
        f"[{chunk.source_id}] {chunk.source_path}\n{chunk.text}" for chunk in chunks
    )

    prompt = f"""
Create a source-grounded BuildBrief for project "{project}".

Use the user's requirement as the requested work. Treat retrieved project
documents as relevant constraints and guidance. Do not invent project facts.
If an important decision cannot be inferred, add a blocking question.

ID rules:
- Functional requirements use IDs like FR-001.
- User stories use IDs like US-001. Their requirement_ids must reference existing FR IDs only.
- Acceptance criteria use IDs like AC-001. Their requirement_ids must reference existing FR IDs.
- Functional requirements' acceptance_criterion_ids must reference existing AC IDs.
- Never use REQ-... IDs.

For source references:
- Use only the IDs in the allowed source list.
- Copy each source title and path exactly from that list.
- Cite only sources that support the brief.
- For each functional requirement and acceptance criterion supported by retrieved
  documents, include the exact supporting IDs in source_ids.
- For every item with a source_ids field that is supported by retrieved documents, include the exact supporting IDs. Leave it empty only when no retrieved document supports that item.
- Include in source_references only documents cited by at least one item.

<user_requirement>
{requirement}
</user_requirement>

<retrieved_context>
{context or "No project documents were retrieved."}
</retrieved_context>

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
        BuildBrief,
        method="json_schema",
        include_raw=True,
    )

    # Ollama reports its exact token count after generation. Before the call,
    # estimate from the prompt text only (roughly 4 characters per token).
    estimated_input_tokens = math.ceil(len(prompt) / 4)
    start_timestamp = datetime.now(timezone.utc).isoformat()
    print(f"start_timestamp={start_timestamp}", flush=True)
    print(f"estimated_input_tokens={estimated_input_tokens}", flush=True)

    input_tokens = "unavailable"
    output_tokens = "unavailable"
    try:
        result = structured_model.invoke(prompt)
        raw_response = result["raw"]
        usage = raw_response.usage_metadata or {}
        response_metadata = raw_response.response_metadata or {}
        input_tokens = usage.get(
            "input_tokens",
            response_metadata.get("prompt_eval_count", "unavailable"),
        )
        output_tokens = usage.get(
            "output_tokens",
            response_metadata.get("eval_count", "unavailable"),
        )

        if result["parsing_error"] is not None:
            raise result["parsing_error"]
        brief = result["parsed"]
    finally:
        end_timestamp = datetime.now(timezone.utc).isoformat()
        print(f"start_timestamp={start_timestamp}")
        print(f"end_timestamp={end_timestamp}")
        print(f"input_token={input_tokens}")
        print(f"output_token={output_tokens}")

    for reference in brief.source_references:
        expected = source_catalog.get(reference.source_id)
        if expected is None:
            raise ValueError(
                f"BuildBrief used an unretrieved source ID: {reference.source_id}"
            )
        if reference.path != expected["path"] or reference.title != expected["title"]:
            raise ValueError(
                f"BuildBrief changed the title or path for {reference.source_id}"
            )

    return brief


def load_or_create_build_brief(
    project: str, item: BacklogItem
) -> tuple[BuildBrief, str]:
    if not PROJECT_SLUG.fullmatch(project):
        raise ValueError(f"Invalid project slug: {project!r}")

    # The backlog ID becomes part of a filename, so check the full ID format.
    if not re.fullmatch(r"BL-\d{3,}", item.backlog_id):
        raise ValueError(f"Invalid backlog ID: {item.backlog_id!r}")

    projects_root = PROJECTS_ROOT.resolve()
    project_dir = projects_root / project

    if project_dir.is_symlink() or not project_dir.is_dir():
        raise FileNotFoundError(f"Invalid project folder: {project_dir}")

    if project_dir.resolve().parent != projects_root:
        raise ValueError("Project must be a direct child of projects/.")

    archive_dir = project_dir / "BuildBriefs"
    archive_dir.mkdir(exist_ok=True)
    archive_path = archive_dir / f"{item.backlog_id}.json"
    relative_path = archive_path.relative_to(project_dir).as_posix()
    requirement_hash = hashlib.sha256(item.requirement.encode("utf-8")).hexdigest()

    if archive_path.exists():
        saved_record = json.loads(
            archive_path.read_text(encoding="utf-8")
        )

        # Ensuring that the backlog_id inside the previously saved record
        # matches the saved_record file name.
        if saved_record["backlog_id"] != item.backlog_id:
            raise ValueError("Archived BuildBrief has the wrong backlog ID.")

        if saved_record["requirement_sha256"] != requirement_hash:
            raise ValueError(
                "The backlog requirement changed after this BuildBrief "
                "was generated. Create a new backlog ID to preserve both."
            )

        brief = BuildBrief.model_validate(saved_record["brief"])
        item.buildbrief_path = relative_path
        return brief, relative_path

    # If it doesn't exist we create it
    brief = create_build_brief(item.requirement, project)
    saved_record = {
        "backlog_id": item.backlog_id,
        "requirement_sha256": requirement_hash,
        "brief": brief.model_dump(mode="json")
    }

    temporary_path = archive_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(saved_record, indent=2),
        encoding="utf-8"
    )
    temporary_path.replace(archive_path)
    item.buildbrief_path = relative_path
    return brief, relative_path



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project", help="Project slug, such as clippy")
    parser.add_argument("backlog_id", help="Backlog item ID, such as BL-001")
    args = parser.parse_args()

    backlog = load_backlog(args.project)
    item = next(
        (item for item in backlog.backlog_items
         if item.backlog_id == args.backlog_id),
        None,
    )

    if item is None:
        parser.error(f"Backlog item {args.backlog_id!r} was not found.")

    brief, brief_path = load_or_create_build_brief(args.project, item)
    save_backlog(args.project, backlog)

    print(f"BuildBrief saved or loaded from {brief_path}")
    print(brief.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
