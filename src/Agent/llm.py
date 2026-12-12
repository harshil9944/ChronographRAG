"""The agent's chat model: AGENT_LLM if set, else GRAPH_LLM, else llama3.2:3b."""

from __future__ import annotations

import os


def agent_model_name() -> str:
    return os.getenv("AGENT_LLM") or os.getenv("GRAPH_LLM", "llama3.2:3b")


def agent_chat():
    """Ollama chat model for planning, relevance checks, rewriting and answers.

    AGENT_NO_THINK=1 turns off thinking for reasoning models such as qwen3.5,
    so replies are direct and faster.
    """
    from langchain_ollama import ChatOllama

    extra = {"reasoning": False} if os.getenv("AGENT_NO_THINK") == "1" else {}
    if os.getenv("AGENT_NUM_CTX"):
        extra["num_ctx"] = int(os.environ["AGENT_NUM_CTX"])  # room for 8 paragraph-size passages
    return ChatOllama(model=agent_model_name(), temperature=0, **extra)
