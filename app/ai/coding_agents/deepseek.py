import os
import json
import shutil
import tempfile
import subprocess
from pathlib import Path

from dotenv import dotenv_values

from app.ai.coding_agents.base import CodingAgent, CodingAgentResult

class DeepSeekCodingAgent(CodingAgent):
    def __init__(
        self,
        timeout_seconds: int = 1000,
        model_name: str | None = None,
        dsh_home: Path | None = None
    ) -> None:
        default_home = Path.home() / ".local" / "share" / "build-loop" / "dsh"
        configured_home = dsh_home or os.environ.get("DSH_HOME") or default_home

        self.model_name = model_name
        self.dsh_home = Path(configured_home).expanduser().resolve()
        self.timeout_seconds = timeout_seconds

    def run_task(
        self,
        prompt: str,
        working_directory: Path,
    ) -> CodingAgentResult:
        workspace = working_directory.expanduser().resolve()
        if not workspace.is_dir():
            raise FileNotFoundError(f"Project directory not found: {workspace}")

        if not prompt.strip():
            raise ValueError("The coding task prompt cannot be empty.")

        dsh_path = shutil.which("dsh")
        if dsh_path is None:
            raise FileNotFoundError(
                "DeepSeek Harness CLI was not found on PATH. "
                "Install it with python -m pip install deepseek-harness-runtime-bin"
            )

        self.dsh_home.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["DSH_HOME"] = str(self.dsh_home)

        # The target checkout can differ from the repo holding BuildLoop's .env.
        if not env.get("DEEPSEEK_API_KEY"):
            env.pop("DEEPSEEK_API_KEY", None)
            buildloop_root = Path(__file__).resolve().parents[3]
            api_key = dotenv_values(buildloop_root / ".env").get("DEEPSEEK_API_KEY")
            if api_key:
                env["DEEPSEEK_API_KEY"] = api_key

        command = [
            dsh_path,
            "--profile",
            "headless",
            "--permission-mode",
            "workspace-write",
            "--approval-policy",
            "never",
        ]

        try:
            # Creates a temporary yaml file that can overwrite what model to use on the deepseek harness
            with tempfile.TemporaryDirectory(prefix="buildloop-dsh-") as temp_dir:
                if self.model_name is not None:
                    patch_path = Path(temp_dir) / "model.patch.yml"
                    patch_path.write_text(
                        "- id: agent-default-model\n"
                        "  config:\n"
                        "    provider: deepseek-official\n"
                        f"    model: {json.dumps(self.model_name)}\n",
                        encoding="utf-8",
                    )
                    command.extend(["--patch", str(patch_path)])

                completed = subprocess.run(
                    [*command, "-"],
                    input=prompt,
                    cwd=workspace,
                    env=env,
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_seconds,
                    check=False,
                )
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(
                f"DeepSeek Harness exceeded the {self.timeout_seconds}-second timeout."
            ) from error

        return CodingAgentResult(
            provider="deepseek",
            output=completed.stdout.strip(),
            error_output=completed.stderr.strip(),
            exit_code=completed.returncode,
        )