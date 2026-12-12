"""Phase 1 parser, chunker, and Qdrant id tests. No live Qdrant or embedder."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pymupdf as fitz
from langchain_core.documents import Document
from PIL import Image

from scripts.make_sample_pdfs import SAMPLES, build_sample

from src.Ingestion.chunker import SemanticEntropyChunker, find_split_indices, split_sentences
from src.Ingestion.embeddings import _load_embedder, get_embedder
from src.Ingestion.models import LayoutBlock, LayoutLabel
from src.Ingestion.parser import (
    _doc_id_for,
    _pixmap_to_pil,
    blocks_to_section_documents,
    drawing_cluster_bboxes,
    parse_pdf,
    reading_order,
)
from src.Ingestion.pipeline import ingest_pdf
from src.Ingestion import qdrant_ingest
from src.Ingestion.qdrant_ingest import (
    _payload_from_document,
    get_qdrant_client,
    point_id_for,
    resolve_qdrant_location,
    upsert_documents,
    vector_size_of,
)
from src.Ingestion.vision import _client_for_host, describe_image_safe


def _block(text: str, bbox: list[float]) -> LayoutBlock:
    return LayoutBlock(text=text, label=LayoutLabel.PARAGRAPH, bbox=bbox, page=1)


class ChunkerTests(unittest.TestCase):
    def test_small_distance_bump_does_not_split(self) -> None:
        distances = np.asarray([0.05, 0.08, 0.2], dtype=np.float32)
        self.assertEqual(find_split_indices(distances, 0.35), [])

    def test_distance_at_threshold_splits(self) -> None:
        distances = np.asarray([0.05, 0.25, 0.1], dtype=np.float32)
        self.assertEqual(find_split_indices(distances, 0.25), [2])

    def test_one_sentence_threshold_split_stays(self) -> None:
        chunker = SemanticEntropyChunker(distance_threshold=0.35)
        vectors = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        with patch("src.Ingestion.chunker.embed_texts", return_value=vectors):
            pieces = chunker._chunk_text("Only one. Second sentence. Third.")
        self.assertEqual(pieces[0], "Only one.")
        self.assertEqual(len(pieces), 2)

    def test_abbreviations_stay_inside_the_sentence(self) -> None:
        self.assertEqual(
            split_sentences("Fig. 1 shows the gateway. U.S. policy applies here."),
            ["Fig. 1 shows the gateway.", "U.S. policy applies here."],
        )
        self.assertEqual(
            split_sentences("The policy ended. The next one began."),
            ["The policy ended.", "The next one began."],
        )


class EmbedderCacheTests(unittest.TestCase):
    def test_model_name_is_read_when_the_embedder_is_requested(self) -> None:
        self.assertGreaterEqual(_load_embedder.cache_info().maxsize, 4)
        with patch.dict(os.environ, {"EMBEDDING_MODEL": "BAAI/bge-m3"}):
            with patch("src.Ingestion.embeddings._load_embedder", return_value=object()) as load:
                get_embedder(None)
                get_embedder("other-model")
        load.assert_any_call("BAAI/bge-m3")
        load.assert_any_call("other-model")


class ReadingOrderTests(unittest.TestCase):
    def test_columns_are_read_one_at_a_time(self) -> None:
        ordered = reading_order(
            [
                _block("RIGHT one", [320, 80, 500, 100]),
                _block("LEFT two", [40, 120, 200, 140]),
                _block("RIGHT two", [320, 120, 500, 140]),
                _block("LEFT one", [40, 80, 200, 100]),
            ],
            page_width=600,
        )
        self.assertEqual(
            [block.text for block in ordered],
            ["LEFT one", "LEFT two", "RIGHT one", "RIGHT two"],
        )

    def test_full_width_band_stays_in_vertical_place(self) -> None:
        ordered = reading_order(
            [
                _block("RIGHT one", [320, 80, 500, 100]),
                _block("TITLE", [40, 30, 560, 50]),
                _block("LEFT one", [40, 80, 200, 100]),
            ],
            page_width=600,
        )
        self.assertEqual([block.text for block in ordered], ["TITLE", "LEFT one", "RIGHT one"])

    def test_bridge_does_not_interleave_the_columns(self) -> None:
        ordered = reading_order(
            [
                _block("RIGHT one", [320, 80, 500, 100]),
                _block("LEFT two", [40, 140, 200, 160]),
                _block("BRIDGE", [40, 110, 500, 130]),
                _block("RIGHT two", [320, 160, 500, 180]),
                _block("LEFT one", [40, 80, 200, 100]),
            ],
            page_width=600,
        )
        self.assertEqual(
            [block.text for block in ordered],
            ["LEFT one", "RIGHT one", "BRIDGE", "LEFT two", "RIGHT two"],
        )


class ParserTests(unittest.TestCase):
    def _sample_pdf(self, directory: Path, name: str = "sample.pdf") -> Path:
        path = directory / name
        build_sample(path, SAMPLES["arch_europe_microservices.pdf"])
        doc = fitz.open(path)
        doc.set_metadata(
            {
                "creationDate": "D:20240115103000",
                "modDate": "D:20240115103000",
            }
        )
        dated = directory / f"dated-{name}"
        doc.save(dated)
        doc.close()
        return dated

    def test_table_cells_are_not_also_stored_as_prose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._sample_pdf(Path(tmp))
            result = parse_pdf(path, include_images=False)
        prose = [block.text for block in result.blocks if block.label != LayoutLabel.TABLE]
        tables = [block.table_markdown or "" for block in result.blocks if block.label == LayoutLabel.TABLE]
        self.assertEqual(len(tables), 1)
        self.assertIn("CBDT-2025", tables[0])
        self.assertFalse(any("CBDT-2025" in text for text in prose))
        self.assertTrue(any("pins CBDT-2023" in text for text in prose))

    def test_body_text_near_the_top_is_not_a_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = parse_pdf(self._sample_pdf(Path(tmp)), include_images=False)
        title = next(block for block in result.blocks if block.text.startswith("European Microservice"))
        body = next(block for block in result.blocks if block.text.startswith("This document describes"))
        self.assertEqual(title.label, LayoutLabel.HEADER)
        self.assertEqual(body.label, LayoutLabel.PARAGRAPH)

    def test_sample_pdf_carries_its_document_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "arch.pdf"
            build_sample(path, SAMPLES["arch_europe_microservices.pdf"])
            result = parse_pdf(path, include_images=False)
        self.assertEqual(result.timestamp, "2025-09-30")

    def test_disabled_vision_is_not_indexed_as_placeholder_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.pdf"
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((50, 40), "Caption beside the figure.", fontsize=11)
            pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 8, 8), 0)
            page.insert_image(fitz.Rect(50, 80, 150, 180), pixmap=pixmap)
            doc.save(path)
            doc.close()
            result = parse_pdf(path, enable_vlm=False)
        searchable = "\n".join(block.to_page_content() for block in result.blocks)
        self.assertNotIn("Architectural/visual figure", searchable)
        self.assertIn("Caption beside the figure.", searchable)

    def test_doc_id_follows_bytes_not_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = self._sample_pdf(root, "moved.pdf")
            copied = root / "renamed" / "other.pdf"
            copied.parent.mkdir()
            copied.write_bytes(original.read_bytes())
            changed = root / "changed.pdf"
            changed.write_bytes(original.read_bytes() + b" ")
            self.assertEqual(parse_pdf(original).doc_id, parse_pdf(copied).doc_id)
            self.assertEqual(_doc_id_for(original), _doc_id_for(copied))
            self.assertNotEqual(_doc_id_for(original), _doc_id_for(changed))

    def test_timestamp_comes_from_pdf_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = parse_pdf(self._sample_pdf(Path(tmp)), include_images=False)
        self.assertEqual(result.timestamp, "2024-01-15")
        self.assertTrue(result.blocks)
        docs = blocks_to_section_documents(result)
        self.assertTrue(all(doc.metadata["timestamp"] == "2024-01-15" for doc in docs))

    def test_section_keeps_labels_and_block_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = parse_pdf(self._sample_pdf(Path(tmp)), include_images=False)
        docs = blocks_to_section_documents(result)
        prose = [doc for doc in docs if doc.metadata["label"] != "table"]
        self.assertTrue(prose)
        self.assertNotEqual(prose[0].metadata["label"], "section")
        self.assertIsInstance(prose[0].metadata["block_indices"], list)
        self.assertTrue(prose[0].metadata["labels"])

    def test_drawing_cluster_excludes_the_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._sample_pdf(Path(tmp))
            with fitz.open(path) as doc:
                page = doc[0]
                tables = getattr(page.find_tables(), "tables", []) or []
                exclude = [[float(value) for value in table.bbox] for table in tables]
                clusters = drawing_cluster_bboxes(page.get_drawings(), exclude=exclude)
        self.assertEqual(len(clusters), 1)
        self.assertGreater(clusters[0][1], exclude[0][3] - 1)

    def test_line_box_forms_one_figure(self) -> None:
        drawings = [
            {"rect": fitz.Rect(10, 10, 120, 10)},
            {"rect": fitz.Rect(10, 90, 120, 90)},
            {"rect": fitz.Rect(10, 10, 10, 90)},
            {"rect": fitz.Rect(120, 10, 120, 90)},
        ]
        clusters = drawing_cluster_bboxes(drawings, exclude=[])
        self.assertEqual(len(clusters), 1)
        self.assertGreaterEqual(clusters[0][2] - clusters[0][0], 40)
        self.assertGreaterEqual(clusters[0][3] - clusters[0][1], 40)

    def test_dump_json_uses_the_same_parse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self._sample_pdf(root)
            dump = root / "out.json"
            with patch("src.Ingestion.pipeline.parse_pdf", wraps=parse_pdf) as spy:
                ingest_pdf(path, skip_qdrant=True, dump_json=dump)
            self.assertEqual(spy.call_count, 1)
            self.assertIn("2024-01-15", dump.read_text(encoding="utf-8"))

    def test_cmyk_pixmap_becomes_rgb(self) -> None:
        pix = fitz.Pixmap(fitz.csCMYK, fitz.IRect(0, 0, 4, 4), 0)
        image = _pixmap_to_pil(pix)
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (4, 4))


class VisionTests(unittest.TestCase):
    def test_vlm_failure_is_not_searchable_text(self) -> None:
        with patch(
            "src.Ingestion.vision.describe_image",
            side_effect=RuntimeError(r"D:\secret\model-missing"),
        ):
            text = describe_image_safe(Image.new("RGB", (8, 8)), enable_vlm=True)
        self.assertNotIn("secret", text)
        self.assertNotIn("vlm_error", text)
        self.assertIn("8x8", text)

    def test_vision_off_returns_empty_text(self) -> None:
        text = describe_image_safe(Image.new("RGB", (8, 8)), enable_vlm=False)
        self.assertEqual(text, "")

    def test_ollama_client_follows_the_host(self) -> None:
        _client_for_host.cache_clear()
        with patch("ollama.Client", return_value=object()) as ctor:
            with patch.dict(os.environ, {"OLLAMA_HOST": "http://host-a:11434"}):
                from src.Ingestion.vision import _client

                _client()
                _client()
            with patch.dict(os.environ, {"OLLAMA_HOST": "http://host-b:11434"}):
                from src.Ingestion.vision import _client as client_again

                client_again()
        self.assertEqual(ctor.call_count, 2)
        ctor.assert_any_call(host="http://host-a:11434")
        ctor.assert_any_call(host="http://host-b:11434")
        _client_for_host.cache_clear()


class QdrantIdTests(unittest.TestCase):
    def test_shared_prefix_on_two_pages_does_not_collide(self) -> None:
        prefix = "A" * 80
        first = Document(
            page_content=prefix + " page one",
            metadata={"doc_id": "doc", "page": 1, "chunk_index": 0, "block_indices": [0]},
        )
        second = Document(
            page_content=prefix + " page two",
            metadata={"doc_id": "doc", "page": 2, "chunk_index": 0, "block_indices": [1]},
        )
        self.assertNotEqual(point_id_for(first), point_id_for(second))
        self.assertEqual(point_id_for(first), point_id_for(first))

    def test_payload_keeps_block_indices(self) -> None:
        payload = _payload_from_document(
            Document(
                page_content="hello",
                metadata={"doc_id": "doc", "block_indices": [1, 2], "labels": ["paragraph"]},
            )
        )
        self.assertEqual(payload["block_indices"], [1, 2])
        self.assertEqual(payload["labels"], ["paragraph"])

    def test_named_vector_size_is_read(self) -> None:
        vectors = {"body": SimpleNamespace(size=384)}
        self.assertEqual(vector_size_of(vectors), 384)

    def test_url_wins_over_path(self) -> None:
        with patch.dict(
            os.environ,
            {"QDRANT_URL": "http://localhost:6333", "QDRANT_PATH": "data/qdrant_local"},
        ):
            self.assertEqual(
                resolve_qdrant_location(),
                ("url", "http://localhost:6333"),
            )
        with patch.dict(os.environ, {"QDRANT_URL": "", "QDRANT_PATH": "data/qdrant_local"}):
            self.assertEqual(resolve_qdrant_location(), ("path", "data/qdrant_local"))
        with patch.dict(
            os.environ,
            {"QDRANT_URL": "local", "QDRANT_PATH": "data/embedded"},
        ):
            self.assertEqual(resolve_qdrant_location(), ("path", "data/embedded"))

    def test_unreachable_url_is_not_a_silent_local_write(self) -> None:
        created: list[dict] = []

        class Boom:
            def __init__(self, **kwargs: object) -> None:
                created.append(kwargs)

            def get_collections(self) -> None:
                raise OSError("down")

        with patch.dict(
            os.environ,
            {"QDRANT_URL": "http://localhost:6333", "QDRANT_PATH": "data/qdrant_local"},
        ):
            qdrant_ingest._clients.clear()
            with patch("src.Ingestion.qdrant_ingest.QdrantClient", Boom):
                with self.assertRaises(ConnectionError):
                    get_qdrant_client()
        self.assertEqual(created, [{"url": "http://localhost:6333", "prefer_grpc": False}])

    def test_same_location_reuses_one_client(self) -> None:
        qdrant_ingest._clients.clear()
        sentinel = object()
        with patch("src.Ingestion.qdrant_ingest.QdrantClient", return_value=sentinel) as ctor:
            first = get_qdrant_client(path="data/unit-qdrant")
            second = get_qdrant_client(path="data/unit-qdrant")
        self.assertIs(first, second)
        self.assertEqual(ctor.call_count, 1)
        qdrant_ingest._clients.clear()

    def _fake_client(self, *, size: int) -> Any:
        class FakeClient:
            def __init__(self) -> None:
                self.existing: int | None = size
                self.removed: str | None = None
                self.created: int | None = None
                self.deleted_doc = None
                self.points: list = []
                self.events: list[str] = []

            def get_collections(self) -> SimpleNamespace:
                names = [] if self.existing is None else [SimpleNamespace(name="chunks")]
                return SimpleNamespace(collections=names)

            def get_collection(self, collection_name: str) -> SimpleNamespace:
                return SimpleNamespace(
                    config=SimpleNamespace(
                        params=SimpleNamespace(vectors=SimpleNamespace(size=self.existing))
                    )
                )

            def delete_collection(self, collection_name: str) -> None:
                self.removed = collection_name
                self.events.append("drop-collection")

            def create_collection(self, collection_name: str, vectors_config: object) -> None:
                self.created = int(getattr(vectors_config, "size"))
                self.existing = self.created
                self.events.append("create")

            def delete(self, collection_name: str, points_selector: object) -> None:
                self.deleted_doc = points_selector
                self.events.append("delete")

            def upsert(self, collection_name: str, points: list) -> None:
                self.points = points
                self.events.append("upsert")

        return FakeClient()

    def test_vector_size_mismatch_does_not_delete_the_collection(self) -> None:
        client = self._fake_client(size=8)
        docs = [
            Document(
                page_content="policy text",
                metadata={"doc_id": "doc-1", "page": 1, "chunk_index": 0, "block_indices": [0]},
            )
        ]
        with patch(
            "src.Ingestion.qdrant_ingest.embed_texts",
            return_value=np.ones((1, 4), dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                upsert_documents(docs, client=client, collection="chunks", replace_document=True)
        self.assertIsNone(client.removed)
        self.assertEqual(client.points, [])
        self.assertNotIn("delete", client.events)

    def test_replace_deletes_stale_points_only_after_upsert(self) -> None:
        client = self._fake_client(size=4)
        docs = [
            Document(
                page_content="policy text",
                metadata={"doc_id": "doc-1", "page": 1, "chunk_index": 0, "block_indices": [0]},
            )
        ]
        with patch(
            "src.Ingestion.qdrant_ingest.embed_texts",
            return_value=np.ones((1, 4), dtype=np.float32),
        ):
            written = upsert_documents(
                docs, client=client, collection="chunks", replace_document=True
            )
        self.assertEqual(written, 1)
        self.assertEqual(client.events, ["upsert", "delete"])
        self.assertIsNone(client.removed)
        self.assertEqual(client.points[0].payload["block_indices"], [0])

    def test_partial_upsert_leaves_other_chunks(self) -> None:
        client = self._fake_client(size=4)
        docs = [
            Document(
                page_content="one chunk",
                metadata={"doc_id": "doc-1", "page": 1, "chunk_index": 0, "block_indices": [0]},
            )
        ]
        with patch(
            "src.Ingestion.qdrant_ingest.embed_texts",
            return_value=np.ones((1, 4), dtype=np.float32),
        ):
            upsert_documents(docs, client=client, collection="chunks", replace_document=False)
        self.assertEqual(client.events, ["upsert"])
        self.assertIsNone(client.deleted_doc)

    def test_failed_upsert_does_not_delete_existing_points(self) -> None:
        client = self._fake_client(size=4)

        def fail_upsert(collection_name: str, points: list) -> None:
            raise RuntimeError("write failed")

        client.upsert = fail_upsert  # type: ignore[method-assign]
        docs = [
            Document(
                page_content="policy text",
                metadata={"doc_id": "doc-1", "page": 1, "chunk_index": 0, "block_indices": [0]},
            )
        ]
        with patch(
            "src.Ingestion.qdrant_ingest.embed_texts",
            return_value=np.ones((1, 4), dtype=np.float32),
        ):
            with self.assertRaises(RuntimeError):
                upsert_documents(docs, client=client, collection="chunks", replace_document=True)
        self.assertIsNone(client.deleted_doc)


if __name__ == "__main__":
    unittest.main()
