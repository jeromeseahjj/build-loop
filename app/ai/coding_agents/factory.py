from app.ai.coding_agents.base import CodingAgent
from app.ai.coding_agents.codex import CodexCodingAgent

def get_coding_agent(provider: str = "codex") -> CodingAgent:
    match provider:
        case "codex":
            return CodexCodingAgent()
        case _:
            raise ValueError(f"Unknown coding agent: {provider}")