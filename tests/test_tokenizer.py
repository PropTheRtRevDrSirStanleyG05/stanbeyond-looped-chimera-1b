import os
import unittest

from chimera1b.tokenizer import (SPECIAL_TOKENS, VOCAB_SIZE, ByteHexTokenizer,
                                 LATENT_STEPS)


class TestTokenizer(unittest.TestCase):
    def setUp(self):
        self.tok = ByteHexTokenizer()

    def test_all_256_bytes_roundtrip(self):
        data = bytes(range(256))
        ids = self.tok.encode_bytes(data)
        self.assertEqual(ids, list(range(256)))
        self.assertEqual(self.tok.decode_bytes(ids), data)

    def test_arbitrary_binary_roundtrip(self):
        for _ in range(50):
            data = os.urandom(512)
            self.assertEqual(
                self.tok.decode_bytes(self.tok.encode_bytes(data)), data)

    def test_text_roundtrip_unicode(self):
        text = "Hello, 世界! Emoji: 🧠\nTabs\tand\x00nul"
        self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_special_tokens(self):
        for name in ("<think>", "</think>", "<calc>", "</calc>", "<solve>",
                     "<verify>", "<cite>", "<fim_prefix>", "<fim_middle>",
                     "<fim_suffix>"):
            self.assertIn(name, SPECIAL_TOKENS)
        ids = self.tok.encode("a<calc>1+2</calc>b")
        self.assertIn(SPECIAL_TOKENS["<calc>"], ids)
        self.assertEqual(self.tok.decode(ids), "a<calc>1+2</calc>b")

    def test_specials_can_be_disabled(self):
        ids = self.tok.encode("<calc>", allow_specials=False)
        self.assertNotIn(SPECIAL_TOKENS["<calc>"], ids)
        self.assertEqual(self.tok.decode(ids), "<calc>")

    def test_hex_tokens(self):
        data = bytes([0x00, 0xAB, 0xFF, 0x10])
        ids = self.tok.encode_hex(data)
        self.assertEqual(self.tok.decode(ids), "00abff10")
        self.assertEqual(self.tok.decode_bytes(ids), data)

    def test_latent_steps(self):
        self.assertEqual(len(LATENT_STEPS), 4)
        for tid in LATENT_STEPS:
            self.assertLess(tid, VOCAB_SIZE)

    def test_vocab_size_matches_config(self):
        from chimera1b.config import ChimeraConfig
        self.assertEqual(VOCAB_SIZE, ChimeraConfig().vocab_size)
        self.assertLessEqual(max(SPECIAL_TOKENS.values()), VOCAB_SIZE - 1)

    def test_out_of_vocab_rejected(self):
        with self.assertRaises(ValueError):
            self.tok.decode([VOCAB_SIZE + 5])


if __name__ == "__main__":
    unittest.main()
