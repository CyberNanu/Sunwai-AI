import unittest
from unittest.mock import patch

import ai_engine


class EmbedTests(unittest.TestCase):
    def test_empty_input_returns_empty_matrix_for_hashing_fallback(self):
        with patch("ai_engine._encoder", return_value=None):
            embeddings = ai_engine.embed([])

        self.assertEqual(embeddings.shape, (0, 384))

    def test_empty_input_uses_encoder_embedding_dimension(self):
        class Encoder:
            @staticmethod
            def get_sentence_embedding_dimension():
                return 7

        with patch("ai_engine._encoder", return_value=Encoder()):
            embeddings = ai_engine.embed([])

        self.assertEqual(embeddings.shape, (0, 7))


if __name__ == "__main__":
    unittest.main()
