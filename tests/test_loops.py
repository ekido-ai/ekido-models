"""Tests for ekido_models/loops.py.

Pure-Python checks always run (CI has only the standard library).
Model checks build a tiny random Qwen2ForCausalLM in memory (no download) and skip
cleanly when torch or transformers is missing.
"""
from __future__ import annotations

import ast
import json
import math
import random
import unittest
from pathlib import Path

from ekido_models import loops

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


def make_tiny_qwen2(num_layers: int = 4, hidden_size: int = 32, seed: int = 123):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=64,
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


class PureLoopTests(unittest.TestCase):
    def test_notebook_embeds_tested_helpers(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "notebooks/research_a_loops.ipynb").read_text(encoding="utf-8"))
        sources = [
            ast.literal_eval(node.value)
            for cell in notebook["cells"] if cell["cell_type"] == "code"
            for node in ast.parse("".join(cell["source"])).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "loops_source"
        ]
        self.assertEqual(sources, [Path(loops.__file__).read_text(encoding="utf-8")])

    def test_one_loop_override_in_each_phase(self):
        class Deepest(random.Random):
            def choice(self, choices):
                return max(choices)

        # No incidental ones. Include short phases and incomplete groups of ten.
        for total in (1, 7, 37, 100, 188, 976):
            rng = Deepest(42)
            reading = [loops.sample_loops(i, total, rng, one_loop_override=True) for i in range(total)]
            task = [loops.sample_loops(i, total, rng, (), ((1, 2, 4),), one_loop_override=True)
                    for i in range(total)]
            a, b = math.ceil(total / 5), math.ceil(total / 2)
            for phase, depth in ((reading[:a], 1), (reading[a:b], 2), (reading[b:], 4), (task, 4)):
                self.assertGreaterEqual(phase.count(1) * 10, len(phase))
                self.assertEqual(phase, [1 if j % 10 == 0 else depth for j in range(len(phase))])
            self.assertEqual(loops.sample_loops(0, total, rng, (), ((1, 2, 4),)), 4)

    def test_backprop_mask(self):
        self.assertEqual(loops.backprop_mask(1, 2), (True,))
        self.assertEqual(loops.backprop_mask(2, 2), (True, True))
        self.assertEqual(loops.backprop_mask(4, 2), (False, False, True, True))
        self.assertEqual(loops.backprop_mask(4, None), (True,) * 4)
        self.assertEqual(loops.backprop_mask(32, 8), (False,) * 24 + (True,) * 8)
        for bad in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                loops.backprop_mask(4, bad)

    def test_default_loop_range(self):
        self.assertEqual(loops.default_loop_range(24), (6, 18))
        self.assertEqual(loops.default_loop_range(4), (1, 3))
        self.assertEqual(loops.default_loop_range(3), (1, 2))
        self.assertEqual(loops.default_loop_range(2), (0, 1))
        with self.assertRaises(ValueError):
            loops.default_loop_range(1)

    def test_config_validation(self):
        cfg = loops.LoopConfig(1, 3, loops=2)
        cfg.validate(4)
        self.assertEqual(cfg.block_len, 2)
        self.assertEqual(cfg.effective_layers(4), 6)
        for bad in (
            loops.LoopConfig(-1, 2, 1),
            loops.LoopConfig(2, 2, 1),
            loops.LoopConfig(1, 5, 1),
            loops.LoopConfig(1, 3, 0),
            loops.LoopConfig(1, 3, True),  # type: ignore[arg-type]
        ):
            with self.assertRaises(ValueError):
                bad.validate(4)

    def test_curriculum_stages_and_determinism(self):
        self.assertEqual(loops.curriculum_choices(0, 100), (1,))
        self.assertEqual(loops.curriculum_choices(19, 100), (1,))
        self.assertEqual(loops.curriculum_choices(20, 100), (1, 2))
        self.assertEqual(loops.curriculum_choices(49, 100), (1, 2))
        self.assertEqual(loops.curriculum_choices(50, 100), (1, 2, 4))
        self.assertEqual(loops.curriculum_choices(99, 100), (1, 2, 4))

        seq_a = [loops.sample_loops(s, 100, random.Random(42 + s)) for s in range(100)]
        seq_b = [loops.sample_loops(s, 100, random.Random(42 + s)) for s in range(100)]
        self.assertEqual(seq_a, seq_b)
        self.assertEqual(set(seq_a[:20]), {1})
        self.assertTrue(set(seq_a[20:50]).issubset({1, 2}))
        self.assertEqual(set(seq_a[50:]), {1, 2, 4})

    def test_bits_per_char(self):
        self.assertAlmostEqual(loops.bits_per_char(math.log(2.0) * 10, 10), 1.0, places=9)
        self.assertAlmostEqual(loops.bits_per_char(0.0, 5), 0.0, places=9)
        with self.assertRaises(ValueError):
            loops.bits_per_char(1.0, 0)
        with self.assertRaises(ValueError):
            loops.bits_per_char(-0.1, 5)

    def test_classify_script_group(self):
        self.assertEqual(loops.classify_script_group("ye product bahut achha hai"), "latin")
        self.assertEqual(loops.classify_script_group("यह प्रोडक्ट बहुत अच्छा है"), "devanagari")
        self.assertEqual(loops.classify_script_group("12345 !!!"), "other")

    def test_engine_work_note_is_honest_and_short(self):
        note = loops.ENGINE_WORK_NOTE
        self.assertIn("llama.cpp", note)
        self.assertIn("KV-cache", note)
        sentences = [s for s in note.split(".") if s.strip()]
        self.assertIn(len(sentences), (2, 3, 4))


@unittest.skipUnless(HAS_ML, "torch or transformers not installed")
class TinyQwen2LoopTests(unittest.TestCase):
    def test_truncation_respects_outer_no_grad(self):
        model = make_tiny_qwen2()
        loops.wrap_qwen2_loops(model, start=1, end=3, loops=4, backprop_loops=2)
        seen = []
        model.model.layers[1].register_forward_pre_hook(
            lambda module, args: seen.append(torch.is_grad_enabled())
        )
        ids = torch.tensor([[1, 2, 3]])
        model.train()
        model(input_ids=ids, use_cache=False)
        self.assertEqual(seen, [False, False, True, True])
        seen.clear()
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
        self.assertEqual(seen, [False] * 4)

    def test_k1_matches_original_exactly(self):
        model = make_tiny_qwen2(num_layers=4, hidden_size=32, seed=7)
        input_ids = torch.tensor([[1, 5, 9, 12, 3], [4, 7, 2, 8, 11]])
        with torch.no_grad():
            orig_logits = model(input_ids=input_ids, use_cache=False).logits
            orig_cached = model(input_ids=input_ids, use_cache=True).logits

        loops.wrap_qwen2_loops(model, start=1, end=3, loops=1)
        with torch.no_grad():
            wrapped_logits = model(input_ids=input_ids, use_cache=False).logits
            wrapped_cached = model(input_ids=input_ids, use_cache=True).logits

        self.assertEqual((orig_logits - wrapped_logits).abs().max().item(), 0.0)
        self.assertEqual((orig_cached - wrapped_cached).abs().max().item(), 0.0)

        # Mutating the bridge must not change k=1 at all.
        with torch.no_grad():
            model.model.loop_bridge.gate.fill_(1.5)
            after_gate = model(input_ids=input_ids, use_cache=False).logits
        self.assertEqual((orig_logits - after_gate).abs().max().item(), 0.0)

    def test_bridge_is_exact_noop_at_init_and_unrolls_faithfully(self):
        model = make_tiny_qwen2(num_layers=4, hidden_size=32, seed=11)
        input_ids = torch.tensor([[2, 6, 10, 14]])
        # Compute manual 2-loop reference directly from the unwrapped layers.
        with torch.no_grad():
            hidden = model.model.embed_tokens(input_ids)
            pos_ids = torch.arange(input_ids.shape[1]).unsqueeze(0)
            pos_emb = model.model.rotary_emb(hidden, pos_ids)
            for idx in (0, 1, 2, 1, 2, 3):
                hidden = model.model.layers[idx](
                    hidden, attention_mask=None, position_embeddings=pos_emb, position_ids=pos_ids, use_cache=False
                )
            ref_logits = model.lm_head(model.model.norm(hidden))

        loops.wrap_qwen2_loops(model, start=1, end=3, loops=2)
        h = torch.randn(2, 5, 32)
        p = torch.randn(2, 5, 32)
        with torch.no_grad():
            self.assertEqual((model.model.loop_bridge(h, p) - h).abs().max().item(), 0.0)
            got_logits = model(input_ids=input_ids, use_cache=False).logits
        self.assertLess((ref_logits - got_logits).abs().max().item(), 1e-6)

    def test_bridge_gradients_flow_without_deadlock(self):
        model = make_tiny_qwen2(num_layers=4, hidden_size=32, seed=19)
        loops.wrap_qwen2_loops(model, start=1, end=3, loops=2)
        model.train()
        opt = torch.optim.SGD(loops.bridge_parameters(model), lr=0.1)
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        labels = input_ids.clone()

        # Step 1: gate starts at 0, so gate.grad must be non-zero immediately.
        opt.zero_grad()
        loss1 = model(input_ids=input_ids, labels=labels, use_cache=False).loss
        loss1.backward()
        bridge = model.model.loop_bridge
        self.assertIsNotNone(bridge.gate.grad)
        self.assertGreater(bridge.gate.grad.abs().sum().item(), 0.0)
        opt.step()

        # Step 2: gate is now non-zero, so proj.grad must also be non-zero.
        opt.zero_grad()
        loss2 = model(input_ids=input_ids, labels=labels, use_cache=False).loss
        loss2.backward()
        self.assertIsNotNone(bridge.proj.weight.grad)
        self.assertGreater(bridge.proj.weight.grad.abs().sum().item(), 0.0)

    def test_loop_dial_and_kv_cache_match_uncached_for_k_1_2_4_6(self):
        model = make_tiny_qwen2(num_layers=4, hidden_size=32, seed=23)
        loops.wrap_qwen2_loops(model, start=1, end=3, loops=1)
        with torch.no_grad():
            model.model.loop_bridge.gate.fill_(0.5)

        prompt = torch.tensor([[3, 7, 11, 15]])
        outputs_by_k = {}
        for k in (1, 2, 4, 6):
            loops.set_loops(model, k)
            self.assertEqual(loops.get_loops(model), k)
            with torch.no_grad():
                # Full uncached forward on prompt + 3 generated tokens.
                gen_cached = model.generate(
                    prompt, max_new_tokens=3, do_sample=False, use_cache=True, pad_token_id=0
                )
                gen_uncached = model.generate(
                    prompt, max_new_tokens=3, do_sample=False, use_cache=False, pad_token_id=0
                )
                self.assertTrue(torch.equal(gen_cached, gen_uncached), f"cached != uncached for k={k}")

                # Check logits directly on the generated sequence with incremental cache.
                full_logits = model(input_ids=gen_cached, use_cache=False).logits
                prefill = model(input_ids=gen_cached[:, :4], use_cache=True)
                step_logits = [prefill.logits[:, -1:, :]]
                past = prefill.past_key_values
                for pos in range(4, gen_cached.shape[1]):
                    out = model(input_ids=gen_cached[:, pos : pos + 1], past_key_values=past, use_cache=True)
                    step_logits.append(out.logits)
                    past = out.past_key_values
                inc = torch.cat(step_logits, dim=1)
                diff = (full_logits[:, 3:, :] - inc).abs().max().item()
                self.assertLess(diff, 1e-4, f"KV cache logit diff too large for k={k}: {diff}")
                outputs_by_k[k] = full_logits

        # With non-zero gate, different k values produce distinct logits.
        self.assertGreater((outputs_by_k[1] - outputs_by_k[2]).abs().max().item(), 1e-4)
        self.assertGreater((outputs_by_k[2] - outputs_by_k[4]).abs().max().item(), 1e-4)
        self.assertGreater((outputs_by_k[4] - outputs_by_k[6]).abs().max().item(), 1e-4)

        with self.assertRaises(ValueError):
            loops.set_loops(model, 0)

    def test_start_zero_loop_with_cache(self):
        model = make_tiny_qwen2(num_layers=2, hidden_size=32, seed=29)
        loops.wrap_qwen2_loops(model, start=0, end=1, loops=3)
        with torch.no_grad():
            model.model.loop_bridge.gate.fill_(0.3)
            prompt = torch.tensor([[1, 4, 8]])
            a = model.generate(prompt, max_new_tokens=2, do_sample=False, use_cache=True, pad_token_id=0)
            b = model.generate(prompt, max_new_tokens=2, do_sample=False, use_cache=False, pad_token_id=0)
        self.assertTrue(torch.equal(a, b))

    def test_unwrap_double_wrap_and_bridge_state_roundtrip(self):
        model = make_tiny_qwen2(num_layers=4, hidden_size=32, seed=31)
        loops.wrap_qwen2_loops(model, start=1, end=3, loops=2)
        self.assertTrue(loops.is_loop_wrapped(model))
        with self.assertRaises(ValueError):
            loops.wrap_qwen2_loops(model, start=1, end=3, loops=2)
        with torch.no_grad():
            model.model.loop_bridge.gate.fill_(0.25)
        saved = loops.bridge_state_dict(model)
        with torch.no_grad():
            model.model.loop_bridge.gate.zero_()
        loops.load_bridge_state_dict(model, saved)
        self.assertTrue(torch.allclose(model.model.loop_bridge.gate, torch.full((32,), 0.25)))

        loops.unwrap_qwen2_loops(model)
        self.assertFalse(loops.is_loop_wrapped(model))

    def test_fp16_base_with_fp32_bridge(self):
        model = make_tiny_qwen2(num_layers=4, hidden_size=32, seed=37).to(torch.float16)
        input_ids = torch.tensor([[1, 3, 5, 7]])
        with torch.no_grad():
            orig = model(input_ids=input_ids, use_cache=False).logits
        loops.wrap_qwen2_loops(model, start=1, end=3, loops=1, bridge_dtype=torch.float32)
        self.assertEqual(model.model.loop_bridge.gate.dtype, torch.float32)
        with torch.no_grad():
            got_k1 = model(input_ids=input_ids, use_cache=False).logits
            loops.set_loops(model, 2)
            got_k2 = model(input_ids=input_ids, use_cache=False).logits
        self.assertEqual((orig - got_k1).abs().max().item(), 0.0)
        self.assertEqual(got_k2.dtype, torch.float16)

    def test_bridge_param_count_matches_qwen25_05b_scale(self):
        bridge = loops.build_reentry_bridge(hidden_size=896)
        count = sum(p.numel() for p in bridge.parameters())
        # norm_h (896) + norm_p (896) + proj (2*896*896) + gate (896) = 1,608,320 (~1.61M, arXiv:2608.11233)
        self.assertEqual(count, 1_608_320)

    @unittest.skipUnless(HAS_PEFT, "peft not installed")
    def test_peft_lora_plus_bridge_training_and_generate(self):
        model = make_tiny_qwen2(num_layers=4, hidden_size=32, seed=41)
        loops.wrap_qwen2_loops(model, start=1, end=3, loops=2)
        peft_model = get_peft_model(
            model,
            LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
        )
        bridge_n = loops.enable_bridge_training(peft_model)
        summary = loops.trainable_summary(peft_model)
        self.assertEqual(summary["by_group"]["bridge"], bridge_n)
        self.assertGreater(summary["by_group"]["lora"], 0)
        self.assertEqual(summary["by_group"]["other"], 0)

        input_ids = torch.tensor([[2, 4, 6, 8]])
        loss = peft_model(input_ids=input_ids, labels=input_ids.clone(), use_cache=False).loss
        loss.backward()
        self.assertGreater(model.model.loop_bridge.gate.grad.abs().sum().item(), 0.0)

        peft_model.eval()
        with torch.no_grad():
            loops.set_loops(peft_model, 4)
            out = peft_model.generate(input_ids, max_new_tokens=2, do_sample=False, use_cache=True, pad_token_id=0)
        self.assertEqual(out.shape, (1, 6))


if __name__ == "__main__":
    unittest.main()
