"""CPU tests for ekido_models.vocab using a tiny randomly initialized Qwen2 model.

Skips cleanly when torch, transformers, or tokenizers are not installed (CI has only stdlib).
No model or dataset downloads are performed.
"""
from __future__ import annotations

import json
import math
import unittest

from ekido_models.vocab import bits_per_char, chunk_texts, classify_script, split_by_script

try:
    import torch
    from tokenizers import Tokenizer, Regex, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    HAS_ML = True
except ImportError:
    HAS_ML = False


def _make_tiny_bpe_tokenizer(corpus: list[str], extra_special: list[str] | None = None) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(
            Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
            behavior="isolated",
        ),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    backend.decoder = decoders.ByteLevel()
    specials = extra_special or ["<|endoftext|>"]
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        min_frequency=1,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(corpus, trainer=trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=specials[0],
        pad_token=specials[0],
    )


def _make_tiny_qwen2(vocab_size: int, *, tie_word_embeddings: bool = True) -> Qwen2ForCausalLM:
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


class PureStdlibVocabTests(unittest.TestCase):
    def test_bits_per_char(self):
        # NLL of ln(2) per char == 1.0 bit per char.
        self.assertAlmostEqual(bits_per_char(math.log(2) * 10, 10), 1.0, places=6)
        with self.assertRaises(ValueError):
            bits_per_char(1.0, 0)

    def test_classify_and_split_by_script(self):
        texts = [
            "Yeh product bahut accha hai",
            "यह उत्पाद बहुत अच्छा है",
            "12345 !!!",
            "Mixed उत्पाद with more English words here",
        ]
        self.assertEqual(classify_script(texts[0]), "latin")
        self.assertEqual(classify_script(texts[1]), "devanagari")
        self.assertEqual(classify_script(texts[2]), "other")
        self.assertEqual(classify_script(texts[3]), "latin")
        buckets = split_by_script(texts)
        self.assertEqual(len(buckets["latin"]), 2)
        self.assertEqual(len(buckets["devanagari"]), 1)
        self.assertEqual(len(buckets["other"]), 1)

    def test_chunk_texts(self):
        long_text = "Yeh pehla vakya hai. Yeh dusra vakya hai. Yeh teesra vakya hai. Yeh chautha vakya hai."
        chunks = chunk_texts([long_text, "short"], max_chars=45, min_chars=10)
        self.assertTrue(len(chunks) >= 2)
        self.assertTrue(all(10 <= len(c) <= 45 for c in chunks))
        self.assertNotIn("short", chunks)


@unittest.skipUnless(HAS_ML, "requires torch, transformers, and tokenizers")
class VocabExpansionTests(unittest.TestCase):
    def setUp(self):
        self.base_corpus = [
            "Hello world this is English text.",
            "Quick brown fox jumps over the lazy dog.",
            "Testing old tokenizer stability and ids.",
        ]
        self.target_corpus = [
            "bahut accha product hai delivery fast tha",
            "bahut accha phone hai battery bhi accha hai",
            "yeh product bahut accha hai paisa vasool",
            "नमस्ते दोस्त यह उत्पाद बहुत अच्छा है",
            "नमस्ते दुनिया यह फोन बहुत अच्छा है",
            "डिलीवरी बहुत तेज और पैकिंग अच्छी थी",
        ] * 4
        self.base_tok = _make_tiny_bpe_tokenizer(self.base_corpus)
        self.old_vocab_size = len(self.base_tok)

    def test_old_ids_unchanged_and_old_only_text_identical(self):
        from ekido_models.vocab import expand_tokenizer, tokens_per_100_chars

        old_tok_json = json.loads(self.base_tok.backend_tokenizer.to_str())
        old_vocab = old_tok_json["model"]["vocab"]
        old_merges = old_tok_json["model"]["merges"]

        res = expand_tokenizer(self.base_tok, self.target_corpus, num_new_tokens=20, min_frequency=2)
        self.assertGreater(len(res.new_tokens), 0)
        self.assertLessEqual(len(res.new_tokens), 20)
        self.assertEqual(res.old_vocab_size, self.old_vocab_size)
        self.assertEqual(res.new_vocab_size, self.old_vocab_size + len(res.new_tokens))

        new_tok_json = json.loads(res.tokenizer.backend_tokenizer.to_str())
        new_vocab = new_tok_json["model"]["vocab"]
        new_merges = new_tok_json["model"]["merges"]

        # Every existing token keeps its exact id, and every existing merge stays at its exact rank.
        for tok_str, tid in old_vocab.items():
            self.assertEqual(new_vocab[tok_str], tid)
        self.assertEqual(new_merges[: len(old_merges)], old_merges)
        self.assertTrue(all(tid >= self.old_vocab_size for _, tid in res.new_tokens))

        # Any text containing no new token must tokenize identically to the base tokenizer.
        probe_texts = [
            "Quick brown fox",
            "Testing old",
            "Hello 123!",
            "xyzzy",
            "Q",
        ]
        found_old_only = 0
        for text in probe_texts:
            old_ids = self.base_tok(text, add_special_tokens=False)["input_ids"]
            new_ids = res.tokenizer(text, add_special_tokens=False)["input_ids"]
            if all(tid < self.old_vocab_size for tid in new_ids):
                self.assertEqual(new_ids, old_ids, f"Old-only text changed tokenization: {text!r}")
                found_old_only += 1
        self.assertGreater(found_old_only, 0, "Expected at least one old-only probe text")

        # Target text should become strictly shorter after continued BPE.
        old_rate = tokens_per_100_chars(self.base_tok, self.target_corpus[:6])
        new_rate = tokens_per_100_chars(res.tokenizer, self.target_corpus[:6])
        self.assertLess(new_rate, old_rate)

        # Save and reload round-trip preserves ids on target text.
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=".") as tmp:
            res.tokenizer.save_pretrained(tmp)
            reloaded = PreTrainedTokenizerFast.from_pretrained(tmp)
            sample = self.target_corpus[0]
            self.assertEqual(
                reloaded(sample, add_special_tokens=False)["input_ids"],
                res.tokenizer(sample, add_special_tokens=False)["input_ids"],
            )

    def test_zero_new_tokens_is_exact_noop(self):
        from ekido_models.vocab import expand_tokenizer, resize_and_init_embeddings

        res = expand_tokenizer(self.base_tok, self.target_corpus, num_new_tokens=0)
        self.assertEqual(len(res.new_tokens), 0)
        model = _make_tiny_qwen2(self.old_vocab_size, tie_word_embeddings=True)
        before = model.get_input_embeddings().weight.detach().clone()
        info = resize_and_init_embeddings(model, res)
        self.assertEqual(info["initialized_rows"], 0)
        self.assertEqual(info["new_num_embeddings"], self.old_vocab_size)
        self.assertTrue(torch.equal(model.get_input_embeddings().weight, before))

    def test_new_row_equals_mean_of_pieces_and_old_output_unchanged_tied(self):
        self._check_resize_and_logits(tie_word_embeddings=True)

    def test_new_row_equals_mean_of_pieces_and_old_output_unchanged_untied(self):
        self._check_resize_and_logits(tie_word_embeddings=False)

    def _check_resize_and_logits(self, *, tie_word_embeddings: bool):
        from ekido_models.vocab import expand_tokenizer, resize_and_init_embeddings

        res = expand_tokenizer(self.base_tok, self.target_corpus, num_new_tokens=16, min_frequency=2)
        self.assertGreater(len(res.new_tokens), 0)

        model = _make_tiny_qwen2(self.old_vocab_size, tie_word_embeddings=tie_word_embeddings)
        old_in = model.get_input_embeddings().weight.detach().clone()
        old_out = model.get_output_embeddings().weight.detach().clone()

        # Pick an old-only text (no new token ids).
        old_text = "Q 123!"
        old_ids = self.base_tok(old_text, add_special_tokens=False)["input_ids"]
        new_ids = res.tokenizer(old_text, add_special_tokens=False)["input_ids"]
        self.assertEqual(old_ids, new_ids)
        input_tensor = torch.tensor([old_ids], dtype=torch.long)

        with torch.no_grad():
            logits_before = model(input_ids=input_tensor).logits.clone()

        info = resize_and_init_embeddings(model, res)
        self.assertEqual(info["tied"], tie_word_embeddings)
        self.assertEqual(info["still_tied"], tie_word_embeddings)
        self.assertEqual(model.config.vocab_size, res.new_vocab_size)
        self.assertEqual(model.get_input_embeddings().num_embeddings, res.new_vocab_size)
        self.assertEqual(model.get_output_embeddings().weight.size(0), res.new_vocab_size)

        new_in = model.get_input_embeddings().weight
        new_out = model.get_output_embeddings().weight

        # Existing rows stay bit-for-bit identical.
        self.assertTrue(torch.equal(new_in[: self.old_vocab_size], old_in))
        self.assertTrue(torch.equal(new_out[: self.old_vocab_size], old_out))

        # Every new row equals the mean of the old rows of its pieces.
        for _, new_id in res.new_tokens:
            pieces = res.piece_ids[new_id]
            self.assertGreaterEqual(len(pieces), 2)
            expected_in = old_in[pieces].float().mean(dim=0).to(old_in.dtype)
            self.assertTrue(torch.allclose(new_in[new_id], expected_in, atol=1e-6, rtol=1e-6))
            expected_out = old_out[pieces].float().mean(dim=0).to(old_out.dtype)
            self.assertTrue(torch.allclose(new_out[new_id], expected_out, atol=1e-6, rtol=1e-6))

        # Model output (logits) on old-only text is unchanged on all old vocab columns right after resizing.
        with torch.no_grad():
            logits_after = model(input_ids=input_tensor).logits
        self.assertTrue(torch.allclose(logits_after[..., : self.old_vocab_size], logits_before, atol=1e-5, rtol=1e-5))

    def test_new_row_grad_mask_freezes_old_rows(self):
        from ekido_models.vocab import expand_tokenizer, install_new_row_grad_mask, resize_and_init_embeddings

        res = expand_tokenizer(self.base_tok, self.target_corpus, num_new_tokens=10, min_frequency=2)
        model = _make_tiny_qwen2(self.old_vocab_size, tie_word_embeddings=True)
        resize_and_init_embeddings(model, res)
        model.train()

        # Freeze everything except embeddings (simulate Stage 2 new-row training).
        for p in model.parameters():
            p.requires_grad_(False)
        handles = install_new_row_grad_mask(model, self.old_vocab_size)
        self.assertEqual(len(handles), 1)

        emb_w = model.get_input_embeddings().weight
        before = emb_w.detach().clone()
        opt = torch.optim.AdamW([emb_w], lr=1e-2, weight_decay=0.0)

        ids = res.tokenizer(self.target_corpus[0], add_special_tokens=False)["input_ids"]
        self.assertTrue(any(tid >= self.old_vocab_size for tid in ids))
        x = torch.tensor([ids], dtype=torch.long)
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        self.assertEqual(float(emb_w.grad[: self.old_vocab_size].abs().max()), 0.0)
        self.assertGreater(float(emb_w.grad[self.old_vocab_size :].abs().max()), 0.0)
        opt.step()

        self.assertTrue(torch.equal(emb_w[: self.old_vocab_size], before[: self.old_vocab_size]))
        self.assertFalse(torch.equal(emb_w[self.old_vocab_size :], before[self.old_vocab_size :]))

        for h in handles:
            h.remove()


if __name__ == "__main__":
    unittest.main()
