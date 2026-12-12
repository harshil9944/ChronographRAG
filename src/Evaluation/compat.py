"""Let Ragas import on current LangChain.

Ragas 0.4 still imports ``ChatVertexAI`` from ``langchain_community.chat_models.vertexai``.
That module was removed. ChronoGraph-RAG never calls Vertex, so a stand-in class is enough
for the import to succeed.
"""

from __future__ import annotations

import sys
import types


def install_ragas_import_shims() -> None:
    name = "langchain_community.chat_models.vertexai"
    if name in sys.modules:
        return
    try:
        __import__(name)
    except ModuleNotFoundError:
        module = types.ModuleType(name)

        class ChatVertexAI:
            """Import stand-in. Ragas 0.4.3 still imports this removed class."""

            def __init__(self, *args: object, **kwargs: object) -> None:
                del args, kwargs
                raise RuntimeError("ChronoGraph-RAG does not call Vertex AI.")

        module.ChatVertexAI = ChatVertexAI
        sys.modules[name] = module
