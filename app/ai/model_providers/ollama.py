import os

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama


def create_chat_model(model_name: str | None = None) -> BaseChatModel:
    return ChatOllama(
        model=model_name or os.environ["OLLAMA_MODEL"],
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "32768")),
        temperature=0,
        reasoning=False,
    )