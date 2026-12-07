from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

class BacklogModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

class BacklogItem(BacklogModel):
    backlog_id: str = Field(
        description="Generated Backlog ID to identify this backlog item"
    )
    backlog_item: str = Field(
        description="Generated Backlog item required to complete"
    )
    status: Literal["in-progress", "failed", "success"] = Field(
        default="in-progress",
        description="status of the backlog item"
    )
    buildbrief_path: str = Field(
        description="Generated BuildBrief for this backlog item if any."
    )

class BuildBacklog(BacklogModel):
    project: str = Field(
        description="Project that this backlog belongs to."
    )
    backlog_items: list[BacklogItem] = Field(default_factory=list)