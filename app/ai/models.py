import os

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.ai.model_providers.ollama import (
    create_chat_model as create_ollama_chat_model,
)
from app.ai.model_providers.deepseek import (
    create_chat_model as create_deepseek_chat_model,
)

from app.config import get_chain_model_settings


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


def get_structured_chain_model(
    chain_name: str,
    schema: type[BaseModel],
    *,
    include_raw: bool = False,
):
    provider, model_name, method = get_chain_model_settings(chain_name)
    model = get_chat_model(provider=provider, model_name=model_name)

    return model.with_structured_output(
        schema,
        method=method,
        include_raw=include_raw,
    )
