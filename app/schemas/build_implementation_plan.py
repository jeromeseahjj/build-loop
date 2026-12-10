"""Validated implementation steps for one backlog feature."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ImplementationPlanModel(BaseModel):
    """Shared strict settings for implementation plan data."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ImplementationStep(ImplementationPlanModel):
    """One ordered, verifiable unit of implementation work."""

    id: str = Field(
        pattern=r"^STEP-\d{3,}$",
        description="Unique step ID, such as STEP-001.",
    )
    title: str = Field(min_length=1, description="Short name for this work step.")
    objective: str = Field(
        min_length=1,
        description="The result this step should achieve.",
    )
    actions: list[str] = Field(
        min_length=1,
        description="Concrete changes to make during this step.",
    )
    target_paths: list[str] = Field(
        default_factory=list,
        description="Relevant repository-relative files or folders, when known.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="IDs of plan steps that must be completed first.",
    )
    acceptance_criterion_ids: list[str] = Field(
        min_length=1,
        description="BuildBrief acceptance criterion IDs this step helps satisfy.",
    )
    verification: list[str] = Field(
        min_length=1,
        description="Checks or observations that show this step is complete.",
    )


class BuildImplementationPlan(ImplementationPlanModel):
    """Implementation plan grounded in a BuildBrief and project architecture."""

    project: str = Field(min_length=1, description="Project slug this plan belongs to.")
    backlog_id: str = Field(
        pattern=r"^BL-\d{3,}$",
        description="Backlog item ID this plan implements, such as BL-001.",
    )
    title: str = Field(min_length=1, description="Short title for the implementation plan.")
    summary: str = Field(
        min_length=1,
        description="Brief overview of the implementation approach.",
    )
    acceptance_criterion_ids: list[str] = Field(
        min_length=1,
        description="All acceptance criterion IDs from the BuildBrief for this feature.",
    )
    steps: list[ImplementationStep] = Field(
        min_length=1,
        description="Ordered implementation steps with dependencies and verification.",
    )

    @model_validator(mode="after")
    def validate_steps(self) -> "BuildImplementationPlan":
        step_ids = [step.id for step in self.steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("Implementation step IDs must be unique.")

        criterion_ids = set(self.acceptance_criterion_ids)
        if len(criterion_ids) != len(self.acceptance_criterion_ids):
            raise ValueError("Acceptance criterion IDs must be unique.")

        known_step_ids = set(step_ids)
        covered_criterion_ids: set[str] = set()
        dependencies: dict[str, set[str]] = {}

        for step in self.steps:
            step_dependencies = set(step.depends_on)
            if step.id in step_dependencies:
                raise ValueError(f"{step.id} cannot depend on itself.")

            missing_steps = step_dependencies - known_step_ids
            if missing_steps:
                raise ValueError(
                    f"{step.id} references unknown steps: {sorted(missing_steps)}"
                )

            missing_criteria = set(step.acceptance_criterion_ids) - criterion_ids
            if missing_criteria:
                raise ValueError(
                    f"{step.id} references unknown acceptance criteria: "
                    f"{sorted(missing_criteria)}"
                )

            covered_criterion_ids.update(step.acceptance_criterion_ids)
            dependencies[step.id] = step_dependencies

        uncovered_criteria = criterion_ids - covered_criterion_ids
        if uncovered_criteria:
            raise ValueError(
                "No implementation step covers acceptance criteria: "
                f"{sorted(uncovered_criteria)}"
            )

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(step_id: str) -> None:
            if step_id in visiting:
                raise ValueError(f"Dependency cycle found involving {step_id}.")
            if step_id in visited:
                return

            visiting.add(step_id)
            for dependency_id in dependencies[step_id]:
                visit(dependency_id)
            visiting.remove(step_id)
            visited.add(step_id)

        for step_id in dependencies:
            visit(step_id)

        return self
