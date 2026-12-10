import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from app.chains.build_backlog import load_backlog
from app.knowledge_base.sources import PROJECT_SLUG
from app.schemas.build_brief import BuildBrief
from app.schemas.build_implementation_plan import BuildImplementationPlan
from app.schemas.build_project_architecture import ProjectArchitecture

PROJECTS_ROOT = Path(__file__).resolve().parents[1] / "docs" / "projects"


def get_project_dir(project: str) -> Path:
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

    return project_dir


def get_implementation_plan_path(project: str, backlog_id: str) -> Path:
    if not re.fullmatch(r"BL-\d{3,}", backlog_id):
        raise ValueError(f"Invalid backlog ID: {backlog_id!r}")

    project_dir = get_project_dir(project)
    plan_dir = project_dir / "ImplementationPlans"
    if plan_dir.is_symlink():
        raise ValueError("ImplementationPlans folder cannot be a symlink.")

    return plan_dir / f"{backlog_id}.json"


def load_plan_inputs(
    project: str,
    backlog_id: str,
) -> tuple[BuildBrief, ProjectArchitecture]:
    if not re.fullmatch(r"BL-\d{3,}", backlog_id):
        raise ValueError(f"Invalid backlog ID: {backlog_id!r}")

    project_dir = get_project_dir(project)
    backlog = load_backlog(project)

    if backlog.project != project:
        raise ValueError(
            f"Backlog belongs to {backlog.project!r}; expected {project!r}."
        )

    item = next(
        (item for item in backlog.backlog_items if item.backlog_id == backlog_id),
        None,
    )
    if item is None:
        raise ValueError(f"Backlog item {backlog_id!r} was not found.")
    if item.buildbrief_path is None:
        raise FileNotFoundError(
            f"{backlog_id} has no saved BuildBrief. Generate its BuildBrief first."
        )

    brief_path = project_dir / item.buildbrief_path
    if brief_path.is_symlink():
        raise ValueError("BuildBrief file cannot be a symlink.")

    resolved_project_dir = project_dir.resolve()
    resolved_brief_path = brief_path.resolve()
    try:
        resolved_brief_path.relative_to(resolved_project_dir)
    except ValueError as error:
        raise ValueError("BuildBrief path must stay inside the project folder.") from error

    saved_record = json.loads(resolved_brief_path.read_text(encoding="utf-8"))
    if saved_record.get("backlog_id") != backlog_id:
        raise ValueError("Archived BuildBrief has the wrong backlog ID.")

    requirement_hash = hashlib.sha256(item.requirement.encode("utf-8")).hexdigest()
    if saved_record.get("requirement_sha256") != requirement_hash:
        raise ValueError(
            "The backlog requirement changed after this BuildBrief was generated. "
            "Regenerate the BuildBrief before creating an implementation plan."
        )

    brief = BuildBrief.model_validate(saved_record["brief"])

    architecture_path = project_dir / "project_architecture.json"
    if architecture_path.is_symlink():
        raise ValueError("Project architecture file cannot be a symlink.")
    if not architecture_path.is_file():
        raise FileNotFoundError(
            f"Project architecture not found: {architecture_path}. "
            "Generate the project architecture first."
        )

    architecture = ProjectArchitecture.model_validate_json(
        architecture_path.read_text(encoding="utf-8")
    )
    if architecture.project != project:
        raise ValueError(
            f"Architecture belongs to {architecture.project!r}; expected {project!r}."
        )

    return brief, architecture


def save_implementation_plan(
    project: str,
    plan: BuildImplementationPlan,
) -> Path:
    if plan.project != project:
        raise ValueError(f"Plan belongs to {plan.project!r}; expected {project!r}.")

    path = get_implementation_plan_path(project, plan.backlog_id)
    path.parent.mkdir(exist_ok=True)

    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    temporary_path.replace(path)
    return path


def generate_implementation_plan(
    project: str,
    backlog_id: str,
) -> BuildImplementationPlan:
    load_dotenv()
    brief, architecture = load_plan_inputs(project, backlog_id)

    prompt = f"""
Create a practical implementation plan for backlog item "{backlog_id}" in
project "{project}".

Use the BuildBrief as the feature requirements and acceptance criteria. Use the
ProjectArchitecture to follow existing technologies, components, paths, and
constraints. Do not invent repository paths or replace existing architecture
without support from the inputs. Keep each step small enough to implement and
verify. Order prerequisites with depends_on. Every acceptance criterion must be
covered by at least one step. Include concrete verification instructions for
each step, but do not claim that checks have already been run.

Use unique step IDs such as STEP-001. The plan's acceptance_criterion_ids must
contain every acceptance criterion ID from the BuildBrief. Each step's
acceptance_criterion_ids must refer only to those IDs.
Set project to exactly "{project}" and backlog_id to exactly "{backlog_id}".

<build_brief>
{brief.model_dump_json(indent=2)}
</build_brief>

<project_architecture>
{architecture.model_dump_json(indent=2)}
</project_architecture>
"""

    model = ChatOllama(
        model=os.environ["OLLAMA_MODEL"],
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "32768")),
        temperature=0,
        reasoning=False,
    )
    structured_model = model.with_structured_output(
        BuildImplementationPlan,
        method="json_schema",
    )
    plan = structured_model.invoke(prompt)

    if plan.project != project:
        raise ValueError(f"Model returned project {plan.project!r}; expected {project!r}.")
    if plan.backlog_id != backlog_id:
        raise ValueError(
            f"Model returned backlog ID {plan.backlog_id!r}; expected {backlog_id!r}."
        )

    expected_criterion_ids = {
        criterion.id for criterion in brief.acceptance_criteria
    }
    if set(plan.acceptance_criterion_ids) != expected_criterion_ids:
        raise ValueError(
            "Plan acceptance_criterion_ids must exactly match the BuildBrief."
        )

    save_implementation_plan(project, plan)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project", help="Project slug, such as clippy")
    parser.add_argument("backlog_id", help="Backlog item ID, such as BL-001")
    args = parser.parse_args()

    plan = generate_implementation_plan(args.project, args.backlog_id)
    path = get_implementation_plan_path(args.project, args.backlog_id)
    print(f"Saved implementation plan to {path}")
    print(plan.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
