import subprocess
import sys
import tempfile

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TextIO

def read_stream(stream: TextIO) -> str:
    lines = []

    for line in stream:
        print(line, end="", file=sys.stderr, flush=True)
        lines.append(line)

    return "".join(lines)

def run_streaming_command(
        command: list[str],
        working_directory: Path,
        timeout_seconds: int,
        env: dict[str, str] | None = None,
        input_text: str = "",
) -> subprocess.CompletedProcess[str]:

    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stdin:
        stdin.write(input_text)
        stdin.seek(0)

        with subprocess.Popen(
            command,
            cwd=working_directory,
            env=env,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process:

            with ThreadPoolExecutor(max_workers=2) as executor:
                stdout_future = executor.submit(read_stream, process.stdout)
                stderr_future = executor.submit(read_stream, process.stderr)

                try:
                    exit_code = process.wait(timeout=timeout_seconds)
                except BaseException:
                    process.kill()
                    process.wait()
                    raise

                return subprocess.CompletedProcess(
                    args=command,
                    returncode=exit_code,
                    stdout=stdout_future.result(),
                    stderr=stderr_future.result(),
                )