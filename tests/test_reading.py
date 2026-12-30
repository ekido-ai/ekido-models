"""Tests for ekido_models/reading.py.

Pure-Python tests always run (CI has only the standard library).
PyTorch/transformers/peft tests build a tiny random Qwen2ForCausalLM in memory (no download)
and skip cleanly when torch/transformers/peft are missing.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from ekido_models import reading

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    HAS_ML = True
except ImportError:
    HAS_ML = False

try:
    from peft import LoraConfig, get_peft_model

    HAS_PEFT = HAS_ML
except ImportError:
    HAS_PEFT = False


def _write_gzip_shard(path: Path, docs: list[dict]) -> dict:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
    data = path.read_bytes()
    return {
        "file": path.name,
        "part": docs[0]["part"],
        "docs": len(docs),
        "chars": sum(len(d["text"]) for d in docs),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _make_tiny_qwen2(num_layers: int = 2, hidden_size: int = 32, vocab_size: int = 64, seed: int = 7):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


class _FakeTokenizer:
    """Tiny char-level tokenizer for CPU BPC tests (no downloads)."""

    def __init__(self, vocab_size: int = 64):
        self.vocab_size = vocab_size

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = [(ord(ch) % (self.vocab_size - 2)) + 1 for ch in text]
        return {"input_ids": ids}


class PureReadingTests(unittest.TestCase):
    def test_find_and_verify_step1a_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            step1a = root / "ekido-step1a-data" / "results" / "step1a_data"
            step1a.mkdir(parents=True)
            s1 = _write_gzip_shard(
                step1a / "hindi_deva_0000.jsonl.gz",
                [{"text": f"नमस्ते दस्तावेज़ {i} यह हिंदी पाठ है।", "source": "s", "licence": "cc-by-4.0", "part": "hindi_deva"} for i in range(10)],
            )
            s2 = _write_gzip_shard(
                step1a / "english_0000.jsonl.gz",
                [{"text": f"Hello document {i} with some English text.", "source": "f", "licence": "odc-by", "part": "english"} for i in range(10)],
            )
            manifest = {
                "targets_chars": {"hindi_deva": 180, "english": 135, "hinglish": 45},
                "shards": [s1, s2],
                "parts": {"hindi_deva": {"chars_kept": s1["chars"]}, "english": {"chars_kept": s2["chars"]}},
            }
            (step1a / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            found = reading.find_step1a_dir(root)
            self.assertEqual(found.resolve(), step1a.resolve())
            loaded, checked = reading.load_and_verify_manifest(found, check_sha256=True)
            self.assertEqual(len(checked), 2)
            self.assertTrue(all(c["verified"] for c in checked))

            shares, source, info = reading.compute_part_shares(loaded)
            self.assertEqual(source, "manifest_targets_chars")
            self.assertEqual(info["missing_target_parts"], ["hinglish"])
            self.assertAlmostEqual(shares["hindi_deva"], 180 / 315, places=6)
            self.assertAlmostEqual(shares["english"], 135 / 315, places=6)

            # Corrupt a shard and ensure verification fails loudly.
            bad_path = step1a / "english_0000.jsonl.gz"
            bad_path.write_bytes(bad_path.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                reading.load_and_verify_manifest(found, check_sha256=True)

    def test_held_out_split_disjoint_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "hinglish_0000.jsonl.gz"
            docs = [
                {"text": f"Yeh review number {i} bahut accha hai bhai.", "source": "c", "licence": "cc-by-4.0", "part": "hinglish"}
                for i in range(200)
            ]
            _write_gzip_shard(shard, docs)

            eval_a, stats_a = reading.build_held_out_eval_slice(
                [shard], "hinglish", seed=42, held_out_fraction=0.15, max_eval_docs=50, max_eval_chars=10_000
            )
            eval_b, stats_b = reading.build_held_out_eval_slice(
                [shard], "hinglish", seed=42, held_out_fraction=0.15, max_eval_docs=50, max_eval_chars=10_000
            )
            self.assertEqual(eval_a, eval_b)
            self.assertEqual(stats_a["held_out_digest_sha256"], stats_b["held_out_digest_sha256"])
            self.assertGreater(stats_a["held_out_docs"], 0)
            self.assertGreater(stats_a["train_docs"], 0)
            self.assertEqual(stats_a["train_docs"] + stats_a["held_out_docs"], 200)

            cursor = reading.PartShardCursor("hinglish", [shard], seed=42, held_out_fraction=0.15)
            train_texts = []
            while True:
                t = cursor.next_doc()
                if t is None:
                    break
                train_texts.append(t)
            cursor.close()
            self.assertEqual(len(train_texts), stats_a["train_docs"])
            self.assertEqual(cursor.held_out_skipped, stats_a["held_out_docs"])
            # Zero overlap between train docs and held-out eval slice.
            self.assertFalse(set(train_texts).intersection(set(eval_a)))

    def test_token_packer_eos_and_exact_resume(self):
        docs = [
            ([1, 2, 3], "english"),
            ([4, 5, 6, 7], "hindi_deva"),
            ([8, 9], "hinglish"),
            ([10, 11, 12, 13, 14], "english"),
        ]
        eos = 99
        full_packer = reading.TokenPacker(seq_len=5, eos_token_id=eos)
        full_blocks = []
        for ids, part in docs:
            full_blocks.extend(full_packer.add_document(ids, part=part))

        # Expected flat stream: 1,2,3, EOS, 4,5,6,7, EOS, 8,9, EOS, 10,11,12,13,14
        expected_flat = [1, 2, 3, eos, 4, 5, 6, 7, eos, 8, 9, eos, 10, 11, 12, 13, 14]
        expected_blocks = [expected_flat[i : i + 5] for i in range(0, len(expected_flat) // 5 * 5, 5)]
        self.assertEqual(full_blocks, expected_blocks)
        self.assertEqual(full_packer.buffer, expected_flat[len(expected_blocks) * 5 :])

        # Split halfway, save state, resume in a fresh packer: identical output.
        p1 = reading.TokenPacker(seq_len=5, eos_token_id=eos)
        out = []
        for ids, part in docs[:2]:
            out.extend(p1.add_document(ids, part=part))
        saved = p1.get_state()

        p2 = reading.TokenPacker(seq_len=5, eos_token_id=eos, state=saved)
        for ids, part in docs[2:]:
            out.extend(p2.add_document(ids, part=part))
        self.assertEqual(out, full_blocks)
        self.assertEqual(p2.buffer, full_packer.buffer)
        self.assertEqual(p2.tokens_by_part, full_packer.tokens_by_part)

    def test_part_mix_scheduler_and_shortfall_recording(self):
        sched = reading.PartMixScheduler({"english": 0.3, "hindi_deva": 0.4, "hindi_latn": 0.2, "hinglish": 0.1})
        self.assertEqual(sched.pick_next_part(), "hindi_deva")
        for _ in range(100):
            p = sched.pick_next_part()
            if p == "hinglish" and sched.tokens_by_part["hinglish"] >= 40:
                sched.mark_exhausted("hinglish", round_target_tokens=1000)
                continue
            sched.record(p, 10)
        self.assertIn("hinglish", sched.exhausted)
        self.assertEqual(sched.exhausted["hinglish"]["estimated_shortfall_tokens"], 60)
        # Round-trip scheduler state.
        restored = reading.PartMixScheduler(sched.target_shares, state=sched.get_state())
        self.assertEqual(restored.exhausted, sched.exhausted)
        self.assertEqual(restored.tokens_by_part, sched.tokens_by_part)

    def test_resume_state_and_cursor_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "english_0000.jsonl.gz"
            docs = [{"text": f"Sentence number {i} for cursor test.", "source": "f", "licence": "odc-by", "part": "english"} for i in range(20)]
            _write_gzip_shard(shard, docs)

            c1 = reading.PartShardCursor("english", [shard], seed=9, held_out_fraction=0.0)
            first_half = [c1.next_doc() for _ in range(7)]
            cursor_state = c1.get_state()
            c1.close()

            adapter_dir = root / "adapter" / "latest"
            adapter_dir.mkdir(parents=True)
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            rs = reading.ResumeState(
                base_model="Qwen/Qwen3.5-2B",
                base_revision="abc123",
                round_name="A",
                round_tokens=10_000_000,
                seq_len=1024,
                seed=9,
                global_step=42,
                tokens_seen_total=42 * 16 * 1024,
                english_bpc_baseline=1.5,
                adapter_dir=str(adapter_dir),
                part_cursors={"english": cursor_state},
                timestamp_unix=123456.0,
            )
            reading.save_resume_state(adapter_dir / "resume_state.json", rs)

            found = reading.find_previous_checkpoint(root)
            self.assertIsNotNone(found)
            found_dir, loaded_rs = found
            self.assertEqual(found_dir.resolve(), adapter_dir.resolve())
            self.assertEqual(loaded_rs.global_step, 42)
            self.assertEqual(loaded_rs.english_bpc_baseline, 1.5)

            c2 = reading.PartShardCursor("english", [shard], seed=9, held_out_fraction=0.0, state=loaded_rs.part_cursors["english"])
            second_half = []
            while True:
                t = c2.next_doc()
                if t is None:
                    break
                second_half.append(t)
            c2.close()
            self.assertEqual(first_half + second_half, [d["text"] for d in docs])

    def test_english_stop_rule_and_cosine_lr(self):
        ok = reading.check_english_stop(2.0, 2.09, max_worse_pct=5.0)
        self.assertFalse(ok["stop"])
        self.assertAlmostEqual(ok["pct_change"], 4.5, places=6)

        bad = reading.check_english_stop(2.0, 2.11, max_worse_pct=5.0)
        self.assertTrue(bad["stop"])
        self.assertAlmostEqual(bad["pct_change"], 5.5, places=6)

        exact = reading.check_english_stop(2.0, 2.10, max_worse_pct=5.0)
        self.assertFalse(exact["stop"])  # "more than 5% worse"

        # Warmup -> peak -> cosine decay to min_lr_ratio.
        self.assertAlmostEqual(reading.cosine_lr(0, 100, 1e-4, warmup_steps=10, min_lr_ratio=0.1), 1e-5, places=9)
        self.assertAlmostEqual(reading.cosine_lr(9, 100, 1e-4, warmup_steps=10, min_lr_ratio=0.1), 1e-4, places=9)
        self.assertAlmostEqual(reading.cosine_lr(99, 100, 1e-4, warmup_steps=10, min_lr_ratio=0.1), 1e-5, places=9)
        self.assertGreater(
            reading.cosine_lr(30, 100, 1e-4, warmup_steps=10, min_lr_ratio=0.1),
            reading.cosine_lr(70, 100, 1e-4, warmup_steps=10, min_lr_ratio=0.1),
        )


@unittest.skipUnless(HAS_ML, "requires torch and transformers")
class TinyQwen2ReadingTests(unittest.TestCase):
    def test_select_lora_targets_and_bpc(self):
        model = _make_tiny_qwen2(num_layers=2, hidden_size=32, vocab_size=64)
        leaf_names, matched, skipped = reading.select_lora_targets(model)
        self.assertEqual(
            leaf_names,
            ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"],
        )
        self.assertEqual(len(matched), 2 * 7)
        self.assertTrue(any("lm_head" in s for s in skipped))
        self.assertFalse(any("embed_tokens" in m or "lm_head" in m for m in matched))

        tok = _FakeTokenizer(vocab_size=64)
        # Include one short text and one text longer than max_tokens to exercise windowing.
        texts = ["hello world", "a" * 30, "x"]
        stats = reading.compute_bpc_for_texts(model, tok, texts, max_tokens=12, stride=6, device="cpu")
        self.assertGreater(stats["bpc"], 0.0)
        self.assertTrue(math.isfinite(stats["bpc"]))
        self.assertEqual(stats["docs_scored"], 2)
        self.assertEqual(stats["docs_skipped_short"], 1)
        self.assertEqual(stats["windowed_docs"], 1)
        # Scored tokens == (len("hello world") - 1) + (30 - 1) = 10 + 29 = 39
        self.assertEqual(stats["total_scored_tokens"], 39)
        self.assertEqual(stats["total_chars"], 11 + 30)

    @unittest.skipUnless(HAS_PEFT, "requires peft")
    def test_lora_train_step_with_frozen_embeddings_and_packing(self):
        model = _make_tiny_qwen2(num_layers=2, hidden_size=32, vocab_size=64)
        leaf_names, matched, _ = reading.select_lora_targets(model)
        peft_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=leaf_names,
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model, peft_cfg)
        info = reading.freeze_embeddings_and_check(peft_model)
        self.assertTrue(info["embeddings_frozen"])
        self.assertGreater(info["lora_trainable_params"], 0)
        self.assertEqual(info["lora_trainable_params"], info["trainable_params"])

        emb_before = peft_model.get_input_embeddings().weight.detach().clone()
        packer = reading.TokenPacker(seq_len=16, eos_token_id=2)
        blocks = packer.add_document(list(range(3, 15)), part="english")
        blocks.extend(packer.add_document(list(range(15, 25)), part="hinglish"))
        self.assertEqual(len(blocks), 1)

        x = torch.tensor(blocks, dtype=torch.long)
        peft_model.train()
        opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=1e-2)
        loss1 = peft_model(input_ids=x, labels=x.clone(), use_cache=False).loss
        loss1.backward()
        opt.step()
        opt.zero_grad()
        loss2 = peft_model(input_ids=x, labels=x.clone(), use_cache=False).loss
        self.assertTrue(math.isfinite(float(loss1.item())))
        self.assertTrue(math.isfinite(float(loss2.item())))
        self.assertTrue(torch.equal(peft_model.get_input_embeddings().weight, emb_before))


if __name__ == "__main__":
    unittest.main()
