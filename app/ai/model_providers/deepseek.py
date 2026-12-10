import os

from langchain_core.language_models import BaseChatModel
from langchain_deepseek import ChatDeepSeek


def create_chat_model(model_name: str | None = None) -> BaseChatModel:
    return ChatDeepSeek(
        model=model_name or os.environ["DEEPSEEK_MODEL"],
        temperature=0,
        max_retries=2,
    )