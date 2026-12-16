from app.ai.coding_agents.base import CodingAgent
from app.ai.coding_agents.codex import CodexCodingAgent
from app.ai.coding_agents.deepseek import DeepSeekCodingAgent

def get_coding_agent(
    provider: str = "codex",
    model_name: str | None = None,
    profile: str | None = None,
) -> CodingAgent:
    match provider:
        case "codex":
            return CodexCodingAgent(model_name=model_name, profile=profile)
        case "deepseek":
            return DeepSeekCodingAgent(model_name=model_name)
        case _:
            raise ValueError(f"Unknown coding agent: {provider}")