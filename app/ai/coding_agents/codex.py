import shutil
import subprocess
from pathlib import Path

from app.ai.coding_agents.base import CodingAgent, CodingAgentResult

class CodexCodingAgent(CodingAgent):
    def __init__(self, timeout_seconds: int = 1000) -> None:
        self.timeout_seconds = timeout_seconds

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
            completed = subprocess.run(
                [
                    codex_path,
                    "exec",
                    "--sandbox",
                    "workspace-write",
                    prompt
                ],
                cwd=working_directory,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False
            )
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(
                f"Codex exceeded the {self.timeout_seconds}-second timeout."
            ) from error

        return CodingAgentResult(
            provider="codex",
            output=completed.stdout.strip(),
            error_output=completed.stderr.strip(),
            exit_code=completed.returncode,
        )