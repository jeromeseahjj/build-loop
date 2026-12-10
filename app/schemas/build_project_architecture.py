from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.build_brief import SourceReference

class ArchitectureModel(BaseModel):
    """Shared strict settings for model-generated architectural data."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

class Technology(ArchitectureModel):
    name: str = Field(
        min_length=1,
        description="Name of programming language, framework, library, runtime, " \
        "database, or other technology used or recommended for the project."
    )

    category: Literal[
        "language", "framework", "library", "runtime", "database", "storage",
        "hosting", "build_tool", "package_manager", "testing", "ci_cd",
        "observability", "other"] = Field(
            description="Type of technology. Choose the category that best describes the technology"
        )

    version: str | None = Field(
        default=None,
        description="Known version of the technology, or null if its version is not specified."
    )

    status: Literal["existing", "recommended", "unknown"] = Field(
        description="Whether the technology is already used by the project, is recommended, " \
        "or cannot be determined from the available information."
    )

class ArchitectureComponent(ArchitectureModel):
    name: str = Field(
        min_length=1,
        description="Name of a major application component, service, or module."
    )

    responsibility: str = Field(
        min_length=1,
        description="What this component does and how it fits into the project."
    )

    paths: list[str] = Field(
        default_factory=list,
        description="Repository-relative files or directories that implement this component. Use an empty list if no relevant paths were identified."
    )

    status: Literal["existing", "recommended", "unknown"] = Field(
        description="Whether this component exists in the project, is recommended, or cannot be determined from the available information."
    )

class ProjectArchitecture(ArchitectureModel):
    project: str = Field(
        min_length=1,
        description="Project identifier this architecture describes."
    )

    summary: str = Field(
        min_length=1,
        description="Brief overview of the project's structure and how its major parts fit together."
    )

    supported_platforms: list[str] = Field(
        default_factory=list,
        description="Platforms the project runs on or targets, such as web, iOS and Android. Use an empty list if none were identified."
    )
    technologies: list[Technology] = Field(
        default_factory=list,
        description="Technologies used by the project or recommended for it. Use an empty list if none were identified."
    )
    components: list[ArchitectureComponent] = Field(
        default_factory=list,
        description="Major components that make up the project. Use an empty list if none were identified."
    )
    integrations: list[str] = Field(
        default_factory=list,
        description="External services, APIs, or systems the project connects to, and their purpose. Use an empty list if none were identified."
    )
    data_and_persistence: list[str] = Field(
        default_factory=list,
        description="Where project data comes from, how it moves, and where it is stored. Use an empty list if none were identified."
    )
    conventions: list[str] = Field(
        default_factory=list,
        description="Established repository patterns or practices that implementation work should follow. Use an empty list if none were identified."
    )
    constraints: list[str] = Field(
        default_factory=list,
        description="Technical or project limits that implementation work must respect. Use an empty list if none were identified."
    )
    source_references: list[SourceReference] = Field(
        default_factory=list,
        description="Retrieved project documents that support information in this architecture. Copy their titles and paths from the supplied context."
    )