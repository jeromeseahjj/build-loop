import argparse
from typing import TypedDict
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from app.chains.build_backlog import load_backlog, save_backlog
from app.chains.build_brief import load_or_create_build_brief
from app.ai.coding_agents.factory import get_coding_agent
from app.config import get_graph_settings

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
    working_directory: str
    buildbrief_path: str
    project_architecture_path: str
    implementation_plan_path: str
    implementation_output: str
    implementation_error_output: str
    implementation_exit_code: str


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

def run_task(
    state: ImplementationWorkflowState
) -> dict[str, str]:
    working_directory = Path(state["working_directory"])
    implementation_plan = Path(state["implementation_plan_path"])
    plan_text = implementation_plan.read_text(encoding="utf-8")
    provider, model_name = get_graph_settings("build_implementation_workflow")
    coding_agent = get_coding_agent(provider=provider, model_name=model_name)

    prompt = f"""
        Implement the task strictly according to the implementation plan below.

        Before editing, discover the repository:
        - Inspect the repository structure and applicable AGENTS.md guidance.
        - Use the plan's target paths as starting points, then identify any other areas the task may affect.
        - Review the relevant files across all affected areas before making changes.
        - Do not start editing until discovery is complete.

        Then implement the plan across the affected areas. Follow repository guidance and do not claim checks passed unless you ran them.

        <implementation_plan>
        {plan_text}
        </implementation_plan>
    """
    result = coding_agent.run_task(prompt, working_directory)

    return {
        "implementation_output": result.output,
        "implementation_error_output": result.error_output,
        "implementation_exit_code": str(result.exit_code),
    }

def build_implementation_graph():
    workflow = StateGraph(ImplementationWorkflowState)
    workflow.add_node("ensure_build_brief", ensure_build_brief)
    workflow.add_node("ensure_project_architecture", ensure_project_architecture)
    workflow.add_node("create_implementation_plan", create_implementation_plan)
    workflow.add_node("run_coding_task", run_task)

    workflow.add_edge(START, "ensure_build_brief")
    workflow.add_edge("ensure_build_brief", "ensure_project_architecture")
    workflow.add_edge("ensure_project_architecture", "create_implementation_plan")
    workflow.add_edge("create_implementation_plan", "run_coding_task")
    workflow.add_edge("run_coding_task", END)

    return workflow.compile()


implementation_graph = build_implementation_graph()


def run_implementation_workflow(
    project: str,
    backlog_id: str,
    working_directory: str,
) -> ImplementationWorkflowState:
    return implementation_graph.invoke(
        {"project": project, "backlog_id": backlog_id, "working_directory": working_directory}
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project", help="Project slug, such as clippy")
    parser.add_argument("backlog_id", help="Backlog item ID, such as BL-001")
    parser.add_argument("working_directory", help="Working directory for the coding agent to work in")
    args = parser.parse_args()

    result = run_implementation_workflow(args.project, args.backlog_id, args.working_directory)
    print(f"BuildBrief: {result['buildbrief_path']}")
    print(f"Project architecture: {result['project_architecture_path']}")
    print(f"Implementation plan: {result['implementation_plan_path']}")
    print(f"Implementation output: {result['implementation_output']}")


if __name__ == "__main__":
    main()
