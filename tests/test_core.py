"""Verification tests for Acoustic-RAG mathematical invariants."""

from __future__ import annotations

import unittest

import numpy as np

from soundlab_sdk import AcousticRAGEngine


class TestAcousticRAG(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = AcousticRAGEngine(sample_rate=40000, num_bins=2000)

    def test_token_shape(self) -> None:
        audio = np.random.randn(40000).astype(np.float32)
        tokens = self.engine.extract_tokens(audio)
        self.assertEqual(tokens.shape[1], 2000)
        self.assertEqual(tokens.dtype, np.int16)

    def test_aggregate_states_shape(self) -> None:
        frames = np.random.randint(0, 120, size=(3000, 2000)).astype(np.int16)
        settled = self.engine.aggregate_states(frames)
        self.assertEqual(settled.shape, (1500, 2000))

    def test_zero_input_yields_zero_tokens(self) -> None:
        audio = np.zeros(40000, dtype=np.float32)
        tokens = self.engine.extract_tokens(audio)
        self.assertTrue(np.all(tokens == 0))


if __name__ == "__main__":
    unittest.main()
