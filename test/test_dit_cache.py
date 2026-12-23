import unittest
from unittest.mock import patch

import torch

from f5_tts.model import CFM, DiT


class TestDiTTextCache(unittest.TestCase):
    def test_text_embedding_is_reused_per_sampling_call(self):
        dit = DiT(dim=32, depth=1, heads=1, dim_head=32, text_dim=16, text_num_embeds=8)
        model = CFM(transformer=dit)
        cond = torch.randn(1, 4, 100)
        text = torch.tensor([[1, 2, 3]])

        with patch.object(dit.text_embed, "forward", wraps=dit.text_embed.forward) as embed:
            for strength, expected_calls in [(0.0, 1), (2.0, 2)]:
                with self.subTest(cfg_strength=strength):
                    embed.reset_mock()
                    model.sample(cond, text, duration=8, steps=4, cfg_strength=strength, use_epss=False)
                    self.assertEqual(embed.call_count, expected_calls)
                    self.assertIsNone(dit.text_cond)
                    self.assertIsNone(dit.text_uncond)

    def test_cache_disabled_ignores_existing_embedding(self):
        dit = DiT(dim=32, depth=1, heads=1, dim_head=32, text_dim=16, text_num_embeds=8)
        x = torch.randn(1, 4, 100)
        text = torch.tensor([[1, 2, 3]])

        dit.get_input_embed(x, x, text, cache=True)
        cached = dit.text_cond
        with patch.object(dit.text_embed, "forward", wraps=dit.text_embed.forward) as embed:
            dit.get_input_embed(x, x, text.flip(1), cache=False)
            embed.assert_called_once()
        self.assertIs(dit.text_cond, cached)
