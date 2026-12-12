"""LCEL answer chain that must cite source, version, and line."""

from __future__ import annotations

from collections.abc import AsyncIterator

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from src.Compression.compress import cited_context

_SYSTEM = """Answer the question using only the retrieved documents.
Every claim must end with an inline citation that names the source, the page, the line number, and the version.
Use the citation already attached to the document the claim comes from. Do not invent a source, page, line or version.
The citation names the source document. When the documents come from different versions or dates,
say which version each claim comes from, and do not mix them.
If the documents answer only part of the question, answer that part and say plainly what is not covered.
Do not add facts, steps or requirements that the documents do not state.
"""


def citation_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", _SYSTEM),
            ("human", "Question:\n{question}\n\nDocuments:\n{context}"),
        ]
    )


def build_citation_chain(llm: Runnable) -> Runnable:
    """Prompt, model, then plain text. Stream it with `async for chunk in chain.astream(...)`."""
    return citation_prompt() | llm | StrOutputParser()


async def stream_cited_answer(
    chain: Runnable,
    question: str,
    docs: list,
) -> AsyncIterator[str]:
    payload = {"question": question, "context": cited_context(docs)}
    async for chunk in chain.astream(payload):
        text = chunk if isinstance(chunk, str) else str(getattr(chunk, "content", chunk))
        if text:
            yield text
