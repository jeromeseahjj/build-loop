import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from app.knowledge_base.retriever import retrieve_context
from app.knowledge_base.sources import PROJECT_SLUG
from app.schemas.build_backlog import BuildBacklog

PROJECTS_ROOT = Path(__file__).resolve().parents[1] / "docs" / "projects"


def get_backlog_path(project: str) -> Path:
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

    return project_dir / "backlog.json"


def save_backlog(project: str, backlog: BuildBacklog) -> Path:
    path = get_backlog_path(project)
    temporary_path = path.with_suffix(".json.tmp")

    temporary_path.write_text(backlog.model_dump_json(indent=2), encoding="utf-8")

    temporary_path.replace(path)

    return path


def load_backlog(project: str) -> BuildBacklog:
    path = get_backlog_path(project)
    return BuildBacklog.model_validate_json(path.read_text(encoding="utf-8"))


def validate_dependency_cycles(backlog: BuildBacklog) -> None:
    dependencies = {
        item.backlog_id: set(item.depends_on) for item in backlog.backlog_items
    }

    visiting = set()
    visited = set()

    def visit(backlog_id: str) -> None:
        if backlog_id in visiting:
            raise ValueError(f"Dependency cycle found involving {backlog_id}.")

        if backlog_id in visited:
            return

        visiting.add(backlog_id)

        for dependency_id in dependencies[backlog_id]:
            visit(dependency_id)

        visiting.remove(backlog_id)
        visited.add(backlog_id)

    for backlog_id in dependencies:
        visit(backlog_id)


def generate_build_backlog(requirement: str, project: str) -> BuildBacklog:
    load_dotenv()
    path = get_backlog_path(project)
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. Load and update the saved backlog "
            "instead of generating a replacement."
        )

    chunks = retrieve_context(requirement, project)
    context = "\n\n".join(f"[{chunk.source_path}]\n{chunk.text}" for chunk in chunks)

    prompt = f"""
        Create an implementation backlog for project "{project}".

        Use the user's requirement as the overall product goal. Use the retrieved
        project documents as constraints and design guidance. Do not invent project
        facts.

        Create a prioritized list of coherent user-facing features. Do not create
        one item per code function. Each item's requirement must contain enough
        detail to pass to the BuildBrief chain.

        Use backlog IDs such as BL-001, BL-002, and so on.
        Use only dependencies that refer to another item in this backlog.
        Do not create dependency cycles.
        Set every new item's status to "pending".
        Set every new item's buildbrief_path to null.
        Set the project field to exactly "{project}".

        <user_requirement>
        {requirement}
        </user_requirement>

        <retrieved_project_guidance>
        {context or "No project guidance was retrieved."}
        </retrieved_project_guidance>
    """

    model = ChatOllama(
        model=os.environ["OLLAMA_MODEL"],
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "32768")),
        temperature=0,
        reasoning=False
    )

    structured_model = model.with_structured_output(
        BuildBacklog,
        method="json_schema"
    )

    backlog = structured_model.invoke(prompt)

    if backlog.project != project:
        raise ValueError(
            f"Model returned project {backlog.project!r}; "
            f"expected {project!r}."
        )

    validate_dependency_cycles(backlog)

    # This is a new backlog, so initialize its workflow state in code.
    for item in backlog.backlog_items:
        item.status = "pending"
        item.buildbrief_path = None

    save_backlog(project, backlog)
    return backlog

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project", help="Project slug, such as clippy")
    parser.add_argument("requirement", help="Overall project requirement")
    args = parser.parse_args()

    backlog = generate_build_backlog(args.requirement, args.project)
    path = get_backlog_path(args.project)

    print(f"Saved {len(backlog.backlog_items)} items to {path}")

if __name__ == "__main__":
    main()