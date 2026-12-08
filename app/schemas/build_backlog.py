from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

class BacklogModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

class BacklogItem(BacklogModel):
    backlog_id: str = Field(
        pattern=r"^BL-\d{3,}$",
        description="Stable ID, for example BL-001."
    )
    title: str = Field(
        min_length=1,
        description="Short name for this feature"
    )
    requirement: str = Field(
        min_length=1,
        description="Detailed feature request to pass to the BuildBrief chain."
    )
    priority: Literal["P1", "P2", "P3"]
    status: Literal["pending", "in-progress", "completed", "blocked"] = "pending"
    depends_on: list[str] = Field(default_factory=list)
    buildbrief_path: str | None = None
 
class BuildBacklog(BacklogModel):
    project: str = Field(
        min_length=1,
        description="Project that this backlog belongs to."
    )
    backlog_items: list[BacklogItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_backlog_items(self) -> "BuildBacklog":
        ids = [item.backlog_id for item in self.backlog_items]

        if len(ids) != len(set(ids)):
            raise ValueError("Backlog IDs must be unique")

        known_ids = set(ids)

        for item in self.backlog_items:
            if item.backlog_id in item.depends_on:
                raise ValueError(f"{item.backlog_id} cannot depend on itself.")

            missing_ids = set(item.depends_on) - known_ids
            if missing_ids:
                raise ValueError(
                    f"{item.backlog_id} depends on unknown backlog IDs: "
                    f"{sorted(missing_ids)}"
                )
        return self