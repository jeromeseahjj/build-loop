from app.ai.coding_agents.base import CodingAgent
from app.ai.coding_agents.codex import CodexCodingAgent
from app.ai.coding_agents.deepseek import DeepSeekCodingAgent

def get_coding_agent(provider: str = "codex") -> CodingAgent:
    match provider:
        case "codex":
            return CodexCodingAgent()
        case "deepseek":
            return DeepSeekCodingAgent()
        case _:
            raise ValueError(f"Unknown coding agent: {provider}")