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


if __name__ == "__main__":
    unittest.main()
