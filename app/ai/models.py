import os

from langchain_core.language_models import BaseChatModel

from app.ai.model_providers.ollama import (
    create_chat_model as create_ollama_chat_model,
)
from app.ai.model_providers.deepseek import (
    create_chat_model as create_deepseek_chat_model,
)

def get_chat_model(
    provider: str = "ollama",
    model_name: str | None = None,
    timeout_seconds: int | None = None,
) -> BaseChatModel:
    match provider:
        case "ollama":
            return create_ollama_chat_model(model_name)
        case "deepseek":
            return create_deepseek_chat_model(model_name, timeout_seconds)
        case _:
            raise ValueError(f"Unknown provider: {provider}")
