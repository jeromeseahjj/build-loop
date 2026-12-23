import shutil
import subprocess
from pathlib import Path

from app.ai.coding_agents.base import CodingAgent, CodingAgentResult
from app.ai.coding_agents.streaming import run_streaming_command

class CodexCodingAgent(CodingAgent):
    def __init__(
            self,
            timeout_seconds: int = 1000,
            profile: str | None = None,
            model_name: str | None = None,
            result_provider: str = "codex",
            ) -> None:
        self.timeout_seconds = timeout_seconds
        self.profile = profile
        self.model_name = model_name
        self.result_provider = result_provider

    def run_task(
        self,
        prompt: str,
        working_directory: Path
    ) -> CodingAgentResult:
        if not working_directory.is_dir():
            raise FileNotFoundError(
                f"Project directory not found: {working_directory}"
            )

        codex_path = shutil.which("codex")
        if codex_path is None:
            raise FileNotFoundError(
                "Codex CLI was not found on PATH."
            )

        try:
            command = [codex_path, "exec"]

            if self.profile:
                command.extend(["--profile", self.profile])

            if self.model_name:
                command.extend(["--model", self.model_name])

            command.extend(["--sandbox", "workspace-write", prompt])
            completed = run_streaming_command(
                command=command,
                working_directory=working_directory,
                timeout_seconds=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(
                f"Codex exceeded the {self.timeout_seconds}-second timeout."
            ) from error

        return CodingAgentResult(
            provider=self.result_provider,
            output=completed.stdout.strip(),
            error_output=completed.stderr.strip(),
            exit_code=completed.returncode,
        )
