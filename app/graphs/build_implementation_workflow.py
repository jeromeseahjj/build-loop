import argparse
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.chains.build_backlog import load_backlog, save_backlog
from app.chains.build_brief import load_or_create_build_brief
from app.chains.build_implementation_plan import (
    generate_implementation_plan,
    get_implementation_plan_path,
)
from app.chains.build_project_architecture import (
    generate_project_architecture,
    get_project_architecture_path,
)
from app.knowledge_base.sources import PROJECT_SLUG
from app.schemas.build_project_architecture import ProjectArchitecture


class ImplementationWorkflowState(TypedDict, total=False):
    project: str
    backlog_id: str
    buildbrief_path: str
    project_architecture_path: str
    implementation_plan_path: str


def ensure_build_brief(state: ImplementationWorkflowState) -> dict[str, str]:
    project = state["project"]
    backlog_id = state["backlog_id"]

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

    _, relative_path = load_or_create_build_brief(project, item)
    save_backlog(project, backlog)

    return {"buildbrief_path": relative_path}


def ensure_project_architecture(
    state: ImplementationWorkflowState,
) -> dict[str, str]:
    project = state["project"]
    if not PROJECT_SLUG.fullmatch(project):
        raise ValueError(f"Invalid project slug: {project!r}")

    path = get_project_architecture_path(project)
    if path.is_symlink():
        raise ValueError("Project architecture file cannot be a symlink.")

    if path.is_file():
        architecture = ProjectArchitecture.model_validate_json(
            path.read_text(encoding="utf-8")
        )
        if architecture.project != project:
            raise ValueError(
                f"Architecture belongs to {architecture.project!r}; "
                f"expected {project!r}."
            )
    else:
        generate_project_architecture(project)

    return {"project_architecture_path": str(path)}


def create_implementation_plan(
    state: ImplementationWorkflowState,
) -> dict[str, str]:
    project = state["project"]
    backlog_id = state["backlog_id"]
    generate_implementation_plan(project, backlog_id)
    path = get_implementation_plan_path(project, backlog_id)
    return {"implementation_plan_path": str(path)}


def build_implementation_graph():
    workflow = StateGraph(ImplementationWorkflowState)
    workflow.add_node("ensure_build_brief", ensure_build_brief)
    workflow.add_node("ensure_project_architecture", ensure_project_architecture)
    workflow.add_node("create_implementation_plan", create_implementation_plan)

    workflow.add_edge(START, "ensure_build_brief")
    workflow.add_edge("ensure_build_brief", "ensure_project_architecture")
    workflow.add_edge("ensure_project_architecture", "create_implementation_plan")
    workflow.add_edge("create_implementation_plan", END)

    return workflow.compile()


implementation_graph = build_implementation_graph()


def run_implementation_workflow(
    project: str,
    backlog_id: str,
) -> ImplementationWorkflowState:
    return implementation_graph.invoke(
        {"project": project, "backlog_id": backlog_id}
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project", help="Project slug, such as clippy")
    parser.add_argument("backlog_id", help="Backlog item ID, such as BL-001")
    args = parser.parse_args()

    result = run_implementation_workflow(args.project, args.backlog_id)
    print(f"BuildBrief: {result['buildbrief_path']}")
    print(f"Project architecture: {result['project_architecture_path']}")
    print(f"Implementation plan: {result['implementation_plan_path']}")


if __name__ == "__main__":
    main()
