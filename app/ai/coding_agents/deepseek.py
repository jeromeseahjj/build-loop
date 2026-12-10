import json
import os
import subprocess
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from app.ai.coding_agents.base import CodingAgent, CodingAgentResult
from app.ai.models import get_chat_model

class DeepSeekCodingAgent(CodingAgent):
    """A small tool-using coding agent backed directly by DeepSeek."""

    def __init__(
        self,
        timeout_seconds: int = 1000,
        max_iterations: int = 20,
        max_command_timeout_seconds: int = 120,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_iterations = max_iterations
        self.max_command_timeout_seconds = max_command_timeout_seconds

    def _resolve_workspace_path(self, workspace: Path, relative_path: str) -> Path:
        requested = Path(relative_path)
        if requested.is_absolute():
            raise ValueError("Use a path relative to the project directory.")

        candidate = workspace / requested
        current = workspace
        for part in requested.parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise ValueError("Paths cannot leave the project directory.")
            current = current / part
            if current.is_symlink():
                raise ValueError("Workspace tools cannot follow symlinks.")
        resolved = candidate.resolve()
        try:
            # Checks if a path is relative to another path. A.K.A has same base folder
            # Else it throws a ValueError
            resolved.relative_to(workspace)
        except ValueError as error:
            raise ValueError("Path must stay inside the project directory.") from error
        return resolved

    @staticmethod
    def _is_sensitive_file(path: Path) -> bool:
        name = path.name.lower()
        return (
            (name.startswith(".env") and name not in {".env.example", ".env.template"})
            or name in {"credentials", "id_rsa", "id_ed25519"}
            or name.endswith((".pem", ".key", ".p12", ".pfx"))
        )

    def _create_tools(self, workspace: Path) -> list[Any]:
        @tool
        def list_files(directory: str = ".", offset: int = 0, limit: int = 100) -> str:
            """List one page of project files; use next_offset to continue discovery."""
            root = self._resolve_workspace_path(workspace, directory)
            if not root.is_dir():
                return f"Not a directory: {directory}"
            if offset < 0:
                return "offset must be zero or greater."
            if limit < 1:
                return "limit must be at least 1."

            ignored = {".git", ".venv", "__pycache__", "node_modules", ".mypy_cache", ".pytest_cache"}
            files: list[str] = []
            page_limit = min(limit, 200)
            skipped = 0
            for current, directories, filenames in os.walk(root, followlinks=False):
                directories[:] = sorted(
                    name
                    for name in directories
                    if name not in ignored
                    and not (Path(current) / name).is_symlink()
                )
                for filename in sorted(filenames):
                    path = Path(current) / filename
                    if (
                        path.is_symlink()
                        or not path.is_file()
                        or self._is_sensitive_file(path)
                    ):
                        continue
                    if skipped < offset:
                        skipped += 1
                        continue
                    if len(files) == page_limit:
                        return json.dumps(
                            {
                                "files": files,
                                "next_offset": offset + len(files),
                                "has_more": True,
                            }
                        )
                    files.append(path.relative_to(workspace).as_posix())

            return json.dumps(
                {
                    "files": files,
                    "next_offset": None,
                    "has_more": False,
                }
            )

        @tool
        def read_file(path: str, offset: int = 0, max_chars: int = 50_000) -> str:
            """Read a UTF-8 file chunk by character offset; continue at next_offset when has_more is true."""
            file_path = self._resolve_workspace_path(workspace, path)
            if self._is_sensitive_file(file_path):
                return "Reading credential or environment files is disabled."
            if not file_path.is_file():
                return f"Not a file: {path}"
            if offset < 0:
                return "offset must be zero or greater."
            if max_chars < 1:
                return "max_chars must be at least 1."

            chunk_limit = min(max_chars, 100_000)
            with file_path.open("r", encoding="utf-8", newline="") as source:
                remaining = offset
                while remaining:
                    skipped = source.read(min(remaining, 8192))
                    if not skipped:
                        return json.dumps(
                            {"content": "", "next_offset": None, "has_more": False}
                        )
                    remaining -= len(skipped)
                content = source.read(chunk_limit + 1)

            has_more = len(content) > chunk_limit
            content = content[:chunk_limit]
            return json.dumps(
                {
                    "content": content,
                    "next_offset": offset + len(content) if has_more else None,
                    "has_more": has_more,
                },
                ensure_ascii=False,
            )

        @tool
        def write_file(path: str, content: str) -> str:
            """Create or replace a UTF-8 text file inside the project directory."""
            file_path = self._resolve_workspace_path(workspace, path)
            if self._is_sensitive_file(file_path):
                return "Writing credential or environment files is disabled."
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} characters to {file_path.relative_to(workspace)}."

        @tool
        def edit_file(path: str, old_text: str, new_text: str) -> str:
            """Replace one exact, unique text section in a project file, preserving the rest."""
            if not old_text:
                return "old_text cannot be empty."
            file_path = self._resolve_workspace_path(workspace, path)
            if self._is_sensitive_file(file_path):
                return "Editing credential or environment files is disabled."
            if not file_path.is_file():
                return f"Not a file: {path}"
            content = file_path.read_text(encoding="utf-8")
            matches = content.count(old_text)
            if matches != 1:
                return f"Expected old_text to match exactly once; found {matches} matches."
            file_path.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
            return f"Updated one section in {file_path.relative_to(workspace)}."

        @tool
        def run_command(arguments: list[str], directory: str = ".") -> str:
            """Launch a program from a project directory with an argument list and no shell expansion."""
            if not arguments or not all(isinstance(value, str) for value in arguments):
                return "arguments must be a non-empty list of strings."
            command_directory = self._resolve_workspace_path(workspace, directory)
            if not command_directory.is_dir():
                return f"Not a directory: {directory}"

            try:
                completed = subprocess.run(
                    arguments,
                    cwd=command_directory,
                    capture_output=True,
                    text=True,
                    timeout=self.max_command_timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return f"Command exceeded {self.max_command_timeout_seconds} seconds."
            except OSError as error:
                return f"Could not start command: {error}"

            return json.dumps(
                {
                    "exit_code": completed.returncode,
                    "stdout": completed.stdout[-20_000:],
                    "stderr": completed.stderr[-20_000:],
                },
                ensure_ascii=False,
            )

        return [list_files, read_file, write_file, edit_file, run_command]

    def run_task(
            self,
            prompt: str,
            working_directory: Path,
        ) -> CodingAgentResult:
            if not working_directory.is_dir():
                raise FileNotFoundError(f"Project directory not found: {working_directory}")
            if self.max_iterations < 1:
                raise ValueError("max_iterations must be at least 1.")

            workspace = working_directory.resolve()
            load_dotenv()
            model = get_chat_model(
                "deepseek",
                os.getenv("DEEPSEEK_CODING_MODEL"),
                timeout_seconds=self.timeout_seconds,
            )
            
            tools = self._create_tools(workspace)
            tools_by_name = {available_tool.name: available_tool for available_tool in tools}
            agent_model = model.bind_tools(tools)

            messages = [
                SystemMessage(
                    content=(
                        "You are a coding agent working in the user's project directory. "
                    "Start by discovering the repository with list_files. Follow its "
                    "next_offset pages as needed. If the task includes a plan, use it "
                    "with the repository structure to identify every likely affected "
                    "area before editing. "
                    "Inspect applicable AGENTS.md guidance and read large files in "
                    "chunks using next_offset. Prefer edit_file for targeted changes "
                    "to large files; write_file replaces the entire file. Make the "
                    "requested changes, "
                        "and run appropriate verification commands when asked or useful. "
                        "Use only relative paths with file tools. Do not claim a command or "
                        "change succeeded unless the tool result confirms it. Commands run "
                        "with the permissions of this application, so keep them relevant "
                        "to the requested project task. Finish with a concise summary of "
                        "changes and checks."
                    )
                ),
                HumanMessage(content=prompt),
            ]

            for _ in range(self.max_iterations):
                response = agent_model.invoke(messages)
                messages.append(response)
                tool_calls = getattr(response, "tool_calls", [])
                if not tool_calls:
                    output = response.content
                    if isinstance(output, list):
                        output = "\n".join(
                            str(block.get("text", "")) if isinstance(block, dict) else str(block)
                            for block in output
                        )
                    return CodingAgentResult(
                        provider="deepseek",
                        output=str(output).strip(),
                        error_output="",
                        exit_code=0,
                    )

                for call in tool_calls:
                    name = call.get("name", "")
                    tool_call_id = call.get("id", "")
                    try:
                        selected_tool = tools_by_name[name]
                        result = selected_tool.invoke(call.get("args", {}))
                        content = str(result)
                    except Exception as error:
                        content = f"Tool error: {error}"
                    messages.append(
                        ToolMessage(content=content, tool_call_id=tool_call_id)
                    )

            return CodingAgentResult(
                provider="deepseek",
                output="",
                error_output=f"Agent stopped after {self.max_iterations} model turns without a final response.",
                exit_code=1,
            )
