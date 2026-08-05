import hashlib
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vanilla_rag.memory_store import (
    MemoryMessage,
    RequestConflictError,
    SQLiteMemoryStore,
    split_memory_text,
)


class DeterministicEmbedder:
    dimension = 64

    def _encode(self, texts):
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                vectors[row, int.from_bytes(digest[:2], "big") % self.dimension] += 1
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors

    def encode_documents(self, texts):
        return self._encode(texts)

    def encode_queries(self, texts):
        return self._encode(texts)


class MisleadingEmbedder:
    dimension = 2

    def encode_documents(self, texts):
        return np.asarray(
            [[0.0, 1.0] if "PROJECT_ZEPHYR" in text else [1.0, 0.0] for text in texts],
            dtype=np.float32,
        )

    def encode_queries(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


class RecordingEmbedder(DeterministicEmbedder):
    def __init__(self):
        self.document_batches = []
        self.query_batches = []

    def encode_documents(self, texts):
        self.document_batches.append(list(texts))
        return super().encode_documents(texts)

    def encode_queries(self, texts):
        self.query_batches.append(list(texts))
        return super().encode_queries(texts)


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "memory.db"
        self.store = SQLiteMemoryStore(self.path, DeterministicEmbedder(), chunk_tokens=20, overlap_tokens=2)

    def tearDown(self):
        self.directory.cleanup()

    def test_add_is_idempotent_and_persistent(self):
        messages = [MemoryMessage("user", "Ada Lovelace wrote analytical engine notes", 1704067200000)]
        first = self.store.add("r1", "u1", "s1", messages)
        second = self.store.add("r1", "u1", "s1", messages)
        self.assertEqual(first, second)
        reopened = SQLiteMemoryStore(self.path, DeterministicEmbedder())
        self.assertEqual(reopened.stats(), {"requests": 1, "memories": 1, "users": 1})
        self.assertIn("Ada Lovelace", reopened.search("u1", "Ada Lovelace", 5)[0].content)

    def test_user_isolation(self):
        self.store.add("r1", "u1", "s1", [MemoryMessage("user", "alpha private fact")])
        self.store.add("r2", "u2", "s2", [MemoryMessage("user", "beta private marker")])
        self.assertTrue(self.store.search("u1", "beta", 10))
        self.assertTrue(all("beta private marker" not in hit.content for hit in self.store.search("u1", "beta", 10)))
        self.assertEqual(self.store.search("missing", "anything", 10), [])

    def test_conflicting_request_id_is_rejected(self):
        self.store.add("r1", "u1", "s1", [MemoryMessage("user", "original")])
        with self.assertRaises(RequestConflictError):
            self.store.add("r1", "u1", "s1", [MemoryMessage("user", "changed")])

    def test_concurrent_idempotent_add(self):
        messages = [MemoryMessage("user", "the same retry payload")]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.store.add("retry", "u1", "s1", messages), range(4)))
        self.assertEqual(results, [1, 1, 1, 1])
        self.assertEqual(self.store.stats(), {"requests": 1, "memories": 1, "users": 1})

    def test_chunking_preserves_original_cjk_text(self):
        chunks = split_memory_text("北京搬到上海以后喜欢喝咖啡。", chunk_tokens=6, overlap_tokens=2)
        self.assertGreater(len(chunks), 1)
        self.assertNotIn("北 京", chunks[0])

    def test_hybrid_search_recovers_exact_lexical_match(self):
        path = Path(self.directory.name) / "hybrid.db"
        dense_store = SQLiteMemoryStore(path, MisleadingEmbedder(), retrieval_mode="dense")
        dense_store.add(
            "hybrid-r1",
            "u1",
            "s1",
            [
                MemoryMessage("user", "PROJECT_ZEPHYR launch code is 7319"),
                MemoryMessage("user", "The weekly status meeting moved to Tuesday"),
            ],
        )
        self.assertNotIn("PROJECT_ZEPHYR", dense_store.search("u1", "PROJECT_ZEPHYR", 1)[0].content)

        hybrid_store = SQLiteMemoryStore(path, MisleadingEmbedder(), retrieval_mode="hybrid")
        self.assertIn("PROJECT_ZEPHYR", hybrid_store.search("u1", "PROJECT_ZEPHYR", 1)[0].content)

    def test_contextual_embeddings_include_neighboring_messages(self):
        path = Path(self.directory.name) / "context.db"
        embedder = RecordingEmbedder()
        store = SQLiteMemoryStore(path, embedder, context_messages=1)
        store.add(
            "context-r1",
            "u1",
            "s1",
            [
                MemoryMessage("user", "The launch code is 7319"),
                MemoryMessage("assistant", "I will remember that code"),
            ],
        )

        self.assertEqual(
            embedder.document_batches[0],
            [
                "user: The launch code is 7319\nNext assistant: I will remember that code",
                "assistant: I will remember that code\nPrevious user: The launch code is 7319",
            ],
        )
        returned = [hit.content.lower() for hit in store.search("u1", "remember", 2)]
        self.assertTrue(any("launch code" in content for content in returned))
        self.assertTrue(any("remember that code" in content for content in returned))
        self.assertTrue(all("\nassistant:" not in content for content in returned))
        with self.assertRaisesRegex(ValueError, "embedding model does not match"):
            SQLiteMemoryStore(path, RecordingEmbedder(), context_messages=0)

    def test_enhanced_search_encodes_options_as_separate_views(self):
        path = Path(self.directory.name) / "multi-view.db"
        embedder = RecordingEmbedder()
        store = SQLiteMemoryStore(
            path,
            embedder,
            retrieval_mode="enhanced",
            lexical_weight=0,
            option_view_weight=0.2,
        )
        store.add("multi-r1", "u1", "s1", [MemoryMessage("user", "Ada wrote the notes")])
        store.search(
            "u1",
            "Who wrote the notes?",
            1,
            ["A. Ada Lovelace", "B. Grace Hopper"],
        )

        self.assertEqual(
            embedder.query_batches[-1],
            [
                "Who wrote the notes?",
                "Who wrote the notes?\nCandidate answer: A. Ada Lovelace",
                "Who wrote the notes?\nCandidate answer: B. Grace Hopper",
            ],
        )

    def test_enhanced_search_recovers_exact_lexical_match(self):
        path = Path(self.directory.name) / "enhanced.db"
        store = SQLiteMemoryStore(
            path,
            MisleadingEmbedder(),
            retrieval_mode="enhanced",
            lexical_weight=0.25,
        )
        store.add(
            "enhanced-r1",
            "u1",
            "s1",
            [
                MemoryMessage("user", "PROJECT_ZEPHYR launch code is 7319"),
                MemoryMessage("user", "The weekly status meeting moved to Tuesday"),
            ],
        )

        self.assertIn("PROJECT_ZEPHYR", store.search("u1", "PROJECT_ZEPHYR", 1)[0].content)


if __name__ == "__main__":
    unittest.main()
