from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class CodingAgentResult:
    provider: str
    output: str
    error_output: str
    exit_code: int

    @property
    def succeeded(self) -> bool:
        return self.exit_code == 0

class CodingAgent(ABC):
    @abstractmethod
    def run_task(
        self,
        prompt: str,
        working_directory: Path
    ) -> CodingAgentResult:
        """Run a coding task in the given project directory."""
        raise NotImplementedError