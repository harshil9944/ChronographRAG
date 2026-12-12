"""CLI query session: one question, then sub-queries, evidence, and the answer."""

from __future__ import annotations

import asyncio
import io
import unittest

from langchain_core.documents import Document
from rich.console import Console

from src.Query.console import paint, read_questions, run_session
from src.Query.view import hit_rows


def _doc() -> Document:
    return Document(
        page_content="LegacyReporter violates CBDT-2025 via schema transfers_v1.",
        metadata={
            "source": "neo4j",
            "page": 4,
            "line_number": 13,
            "version": "v2.1",
            "rerank_score": 0.91,
            "policy": "CBDT-2025",
            "service": "LegacyReporter",
            "schema_names": ["transfers_v1"],
            "valid_from": "2024-01-01",
            "valid_to": "2024-12-31",
        },
    )


class _Retriever:
    async def ainvoke(self, query: str, *args: object, **kwargs: object) -> list[Document]:
        del query, args, kwargs
        return [_doc()]


class ViewTests(unittest.TestCase):
    def test_hit_row_uses_the_citation_anchor_and_rerank_score(self) -> None:
        rows = hit_rows([_doc()])
        self.assertEqual(len(rows), 1)
        self.assertIn("Page 4", rows[0].citation)
        self.assertIn("Line 13", rows[0].citation)
        self.assertIn("version v2.1", rows[0].citation)
        self.assertEqual(rows[0].score, "0.9100")
        self.assertIn("LegacyReporter", rows[0].preview)


class SessionTests(unittest.TestCase):
    def test_prompt_stops_on_quit_and_skips_blank_lines(self) -> None:
        answers = iter(["", "  quit  "])
        self.assertEqual(list(read_questions(lambda _prompt: next(answers))), [])

    def test_one_shot_question_does_not_prompt_again(self) -> None:
        self.assertEqual(list(read_questions(lambda _prompt: "ignored", once="  policy?  ")), ["policy?"])

    def test_session_paints_the_agent_answer_and_the_evidence(self) -> None:
        buffer = io.StringIO()
        console = Console(file=buffer, force_terminal=False, width=100, no_color=True)
        states = asyncio.run(run_session(_Retriever(), ["Which microservice violates CBDT-2025?"], console))
        text = buffer.getvalue()
        self.assertIn("LegacyReporter violates CBDT-2025", states[0]["final_answer"])
        self.assertIn("Sub-queries", text)
        self.assertIn("Page 4", text)
        self.assertIn("Line 13", text)
        self.assertIn("accepted", text)
        self.assertIn(states[0]["final_answer"], text)

    def test_paint_shows_insufficient_when_nothing_is_retrieved(self) -> None:
        buffer = io.StringIO()
        console = Console(file=buffer, force_terminal=False, width=80, no_color=True)
        paint(
            console,
            {
                "query": "empty",
                "sub_queries": [],
                "retrieved_docs": [],
                "is_context_valid": False,
                "retry_count": 2,
                "final_answer": "The context was insufficient to answer the question.",
            },
            12.4,
        )
        text = buffer.getvalue()
        self.assertIn("insufficient", text)
        self.assertIn("retries 2", text)
        self.assertIn("The context was insufficient", text)


if __name__ == "__main__":
    unittest.main()
