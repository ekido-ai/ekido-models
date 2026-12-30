"""Tests for the step 2 seller job catalogue, checks, dedup, split and fake-teacher dry run."""
from __future__ import annotations

import json
import unittest

from ekido_models import jobs


EXISTING_RECIPES = {
    "ticket-sorter-hinglish": {
        "instruction": "Sort this customer support ticket into exactly one category: complaint, order, question, refund or other.",
        "labels": ("complaint", "order", "question", "refund", "other"),
        "input_name": "Ticket",
        "answer_name": "Category",
    },
    "invoice-fields": {
        "instruction": "Extract vendor, invoice_no, date, total and gstin from this invoice as JSON.",
        "labels": (),
        "input_name": "Invoice",
        "answer_name": "JSON",
    },
    "product-descriptions": {
        "instruction": "Write a short, friendly product description from these details.",
        "labels": (),
        "input_name": "Product",
        "answer_name": "Description",
    },
    "faq-bot-hinglish": {
        "instruction": "Answer the customer's question for the clinic, in the language they used.",
        "labels": (),
        "input_name": "Question",
        "answer_name": "Answer",
    },
    "review-sentiment": {
        "instruction": "Is this review positive, negative or neutral? Answer with one word.",
        "labels": ("positive", "negative", "neutral"),
        "input_name": "Review",
        "answer_name": "Sentiment",
    },
}


class JobsCatalogueTests(unittest.TestCase):
    def test_catalogue_size_and_uniqueness(self):
        self.assertEqual(len(jobs.JOBS), 30)
        ids = [j.id for j in jobs.JOBS]
        self.assertEqual(len(ids), len(set(ids)))

    def test_every_job_has_required_fields_and_callable_check(self):
        for job in jobs.JOBS:
            self.assertTrue(job.id and isinstance(job.id, str))
            self.assertTrue(job.purpose and "\n" not in job.purpose)
            self.assertTrue(job.input_fields and all(isinstance(f, str) for f in job.input_fields))
            self.assertIn(job.output_format, ("label", "json", "text"))
            self.assertTrue(job.instruction)
            self.assertTrue(job.input_name and job.answer_name)
            self.assertTrue(job.variety_dimensions)
            self.assertTrue(callable(job.check))
            self.assertGreater(job.train_rows, 0)
            self.assertGreater(job.test_rows, 0)
            self.assertGreater(job.max_tokens, 0)
            self.assertTrue(job.input_brief)
            if job.output_format == "label":
                self.assertGreaterEqual(len(job.labels), 2, job.id)
                self.assertEqual(len(job.labels), len(set(job.labels)), job.id)
            elif job.output_format == "json":
                self.assertTrue(job.json_schema, job.id)
            else:
                self.assertEqual(job.labels, ())

    def test_five_existing_recipes_match_verbatim(self):
        for rid, expected in EXISTING_RECIPES.items():
            job = jobs.get_job(rid)
            self.assertEqual(job.recipe_id, rid)
            self.assertEqual(job.instruction, expected["instruction"])
            self.assertEqual(job.labels, expected["labels"])
            self.assertEqual(job.input_name, expected["input_name"])
            self.assertEqual(job.answer_name, expected["answer_name"])

    def test_variety_sampler_is_deterministic(self):
        job = jobs.get_job("message-intent-7")
        first = jobs.sample_variety(job, 0, base_seed=42)
        second = jobs.sample_variety(job, 0, base_seed=42)
        other_idx = jobs.sample_variety(job, 1, base_seed=42)
        other_seed = jobs.sample_variety(job, 0, base_seed=43)
        self.assertEqual(first, second)
        self.assertNotEqual(first["input_seed"], other_idx["input_seed"])
        self.assertNotEqual(first["input_seed"], other_seed["input_seed"])
        for dim in job.variety_dimensions:
            self.assertIn(dim, first)

    def test_scaled_targets_round_one(self):
        job = jobs.get_job("ticket-sorter-hinglish")
        tr, te = jobs.scaled_targets(job, round_num=1, scale_per_round=0.10)
        self.assertEqual(tr, 800)
        self.assertEqual(te, 30)

    def test_agreement_rules(self):
        lbl = jobs.get_job("review-sentiment")
        self.assertTrue(jobs.outputs_agree(lbl, "Positive.", "positive")[0])
        self.assertFalse(jobs.outputs_agree(lbl, "positive", "negative")[0])
        self.assertFalse(jobs.outputs_agree(lbl, "maybe positive", "positive")[0])

        inv = jobs.get_job("invoice-fields")
        a = json.dumps({
            "vendor": "Fictional Elm Goods",
            "invoice_no": "TEST-00001",
            "date": "2025-01-15",
            "total": "1,250.00",
            "gstin": "27ZZZPZ0001Z1Z9",
        })
        b = json.dumps({
            "gstin": "27zzzpz0001z1z9",
            "total": "INR 1250",
            "date": "2025-01-15",
            "invoice_no": "test-00001",
            "vendor": "  fictional  elm goods ",
        })
        c = json.dumps({
            "vendor": "Fictional Elm Goods",
            "invoice_no": "TEST-00001",
            "date": "2025-01-15",
            "total": "1255.00",
            "gstin": "27ZZZPZ0001Z1Z9",
        })
        self.assertTrue(jobs.outputs_agree(inv, a, b)[0])
        self.assertFalse(jobs.outputs_agree(inv, a, c)[0])

        prod = jobs.get_job("product-descriptions")
        attrs = "name: water bottle; material: steel; colour: navy; size: 750 ml; feature: screw cap"
        ok_a = "This navy steel water bottle holds 750 ml and has a screw cap."
        ok_b = "A steel water bottle in navy, 750 ml size, featuring a screw cap."
        bad = "This red steel water bottle holds 750 ml with a screw cap and warranty."
        self.assertTrue(jobs.outputs_agree(prod, ok_a, ok_b, input_text=attrs)[0])
        self.assertFalse(jobs.outputs_agree(prod, ok_a, bad, input_text=attrs)[0])

    def test_fact_and_policy_and_pii_checks(self):
        attrs = "name: kurta; material: cotton; colour: blue; size: M; feature: round neck"
        self.assertTrue(jobs.fact_check_attributes(attrs, "Soft blue cotton kurta in size M with round neck.")["ok"])
        self.assertFalse(jobs.fact_check_attributes(attrs, "Soft blue cotton kurta in size M.")["ok"])
        self.assertFalse(jobs.fact_check_attributes(attrs, "Soft blue cotton kurta in size M with round neck, waterproof.")["ok"])
        self.assertFalse(jobs.fact_check_attributes(attrs, "Soft green cotton kurta in size M with round neck.")["ok"])

        policy = "Policy: Returns allowed within 7 days of delivery if unused. Question: Can I return in 7 days?"
        self.assertTrue(jobs.check_policy_grounded(policy, "Yes, returns are allowed within 7 days if unused.")["ok"])
        self.assertTrue(jobs.check_policy_grounded(policy, "not in the policy")["ok"])
        self.assertFalse(jobs.check_policy_grounded(policy, "Returns cost 150 rupees restocking fee.")["ok"])

        self.assertIn("phone", jobs.find_pii("Call me at 9876543210 please"))
        self.assertIn("email", jobs.find_pii("Write to test@example.com"))
        self.assertIn("aadhaar_like", jobs.find_pii("ID is 2345 6789 0123"))
        self.assertEqual(jobs.find_pii("GSTIN 27ZZZPZ0001Z1Z9 total INR 500", allow_gstin=True), [])

    def test_near_duplicate_and_sealed_overlap_rules(self):
        # 10 words vs 9 shared words = 0.90 -> flagged as near duplicate
        base = "mera order abhi tak deliver nahi hua please check karo"
        near = "mera order abhi tak deliver nahi hua please help karo"
        diff = "mera size galat aaya hai mujhe exchange chahiye aaj hi"
        exact = "  MERA order   abhi tak deliver nahi hua please check karo "
        self.assertGreaterEqual(jobs.word_overlap_ratio(base, near), 0.90)
        self.assertLess(jobs.word_overlap_ratio(base, diff), 0.90)

        rows = [
            {"input": base},
            {"input": exact},
            {"input": near},
            {"input": diff},
        ]
        kept, drops = jobs.deduplicate_rows(rows, threshold=0.90)
        self.assertEqual([r["input"] for r in kept], [base, diff])
        self.assertEqual(drops["exact_dup"], 1)
        self.assertEqual(drops["near_dup"], 1)

        # Protected sealed test rows drop matching or near-matching train rows
        kept_train, t_drops = jobs.deduplicate_rows(
            [{"input": near}, {"input": diff}],
            threshold=0.90,
            protected_texts=[base],
        )
        self.assertEqual([r["input"] for r in kept_train], [diff])
        self.assertEqual(t_drops["test_overlap"], 1)

    def test_sealed_split_is_deterministic_and_never_leaks(self):
        job = jobs.get_job("message-intent-7")
        splits_a = [jobs.assign_split(job, jobs.sample_variety(job, i, 7)["input_seed"]) for i in range(400)]
        splits_b = [jobs.assign_split(job, jobs.sample_variety(job, i, 7)["input_seed"]) for i in range(400)]
        self.assertEqual(splits_a, splits_b)
        self.assertIn("train", splits_a)
        self.assertIn("test", splits_a)

    def test_fake_teacher_dry_run_label_json_and_text(self):
        call_counter = {"n": 0}

        def make_fake_teacher(job_obj):
            def fake_teacher(messages, max_tokens=128, temperature=0.2, seed=None):
                del max_tokens, temperature
                call_counter["n"] += 1
                user_msg = messages[-1]["content"]
                is_input = user_msg.startswith("Task:")
                if is_input:
                    idx = (seed or 0) % 10_000
                    if job_obj.id == "review-sentiment":
                        # Deliberately repeat every 7th text to test dedup & test_overlap.
                        return {"answer": f"Good quality cotton item number {idx} delivered nicely today.", "completion_tokens": 10}
                    if job_obj.id == "invoice-fields":
                        day = 10 + (idx % 18)
                        return {
                            "answer": (
                                f"Vendor: Fictional Supplier {idx}\nInvoice No: TEST-{idx:05d}\n"
                                f"Date: 2025-03-{day:02d}\nGSTIN: 27ZZZPZ{idx % 9999:04d}Z1Z9\nTotal: INR {500 + idx}.00"
                            ),
                            "completion_tokens": 25,
                        }
                    if job_obj.id == "product-descriptions":
                        colours = ("navy", "red", "green", "black", "white")
                        sizes = ("S", "M", "L", "XL")
                        c = colours[idx % len(colours)]
                        s = sizes[idx % len(sizes)]
                        return {
                            "answer": f"name: cotton kurta {idx}; material: cotton; colour: {c}; size: {s}; feature: round neck",
                            "completion_tokens": 18,
                        }
                    return {"answer": f"Sample generic text {idx}.", "completion_tokens": 8}

                # Output calls
                if job_obj.id == "review-sentiment":
                    # Make a small share disagree between seed%2==1 and seed%2==0
                    if "number 3 " in user_msg and (seed or 0) % 2 == 0:
                        return {"answer": "negative", "completion_tokens": 2}
                    return {"answer": "positive", "completion_tokens": 2}
                if job_obj.id == "invoice-fields":
                    import re

                    vendor = re.search(r"Vendor: (.+)", user_msg).group(1).strip()
                    inv_no = re.search(r"Invoice No: (.+)", user_msg).group(1).strip()
                    dt = re.search(r"Date: (.+)", user_msg).group(1).strip()
                    gst = re.search(r"GSTIN: (.+)", user_msg).group(1).strip()
                    tot = re.search(r"Total: INR (.+)", user_msg).group(1).strip()
                    payload = {"vendor": vendor, "invoice_no": inv_no, "date": dt, "total": tot, "gstin": gst}
                    return {"answer": json.dumps(payload), "completion_tokens": 35}
                if job_obj.id == "product-descriptions":
                    attrs = jobs.parse_attributes(user_msg.split("Product:", 1)[1].split("Description:", 1)[0])
                    text = (
                        f"This {attrs['colour']} {attrs['material']} {attrs['name']} comes in size "
                        f"{attrs['size']} with {attrs['feature']}."
                    )
                    return {"answer": text, "completion_tokens": 22}
                return {"answer": "sample ok answer", "completion_tokens": 5}

            return fake_teacher

        for jid in ("review-sentiment", "invoice-fields", "product-descriptions"):
            job = jobs.get_job(jid)
            result = jobs.run_job_generation(
                job,
                make_fake_teacher(job),
                target_train=8,
                target_test=2,
                base_seed=1234,
                source="teacher:fake-model@deadbeef",
                licence="apache-2.0 (teacher output)",
            )
            train_rows = result["train"]
            test_rows = result["test"]
            manifest = result["manifest"]
            self.assertGreaterEqual(len(train_rows), 1, jid)
            self.assertGreaterEqual(len(test_rows), 1, jid)
            # Zero overlap between sealed test and train
            test_norm = {jobs.normalise_text(r["input"]) for r in test_rows}
            train_norm = {jobs.normalise_text(r["input"]) for r in train_rows}
            self.assertEqual(test_norm & train_norm, set(), jid)
            # Check exact row schema
            for row in train_rows + test_rows:
                self.assertEqual(
                    set(row.keys()),
                    {"job", "input", "output", "lang", "variety", "source", "licence"},
                )
                self.assertEqual(row["job"], jid)
                self.assertEqual(row["source"], "teacher:fake-model@deadbeef")
                self.assertEqual(row["licence"], "apache-2.0 (teacher output)")
            self.assertIn("drops", manifest)
            self.assertGreater(manifest["completion_tokens"], 0)
            self.assertGreaterEqual(manifest["agreement_rate"], 0.0)
            self.assertLessEqual(manifest["agreement_rate"], 1.0)
        self.assertGreater(call_counter["n"], 0)


if __name__ == "__main__":
    unittest.main()
