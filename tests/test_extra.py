import ast
import gzip
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from ekido_models import extra, reading, sources


def notebook(name):
    path = Path(__file__).resolve().parents[1] / "notebooks" / (name + ".ipynb")
    return ["".join(cell["source"]) for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]]


class ExtraTests(unittest.TestCase):
    def test_human_columns_only(self):
        for name, data, expected in [
            ("PHINC", "Sentence,English_Translation\nkeep,skip\n", ["keep"]),
            ("HinGE", 'WAC,Human-generated Hinglish,PAC\nskip,"[\'a\', \'b\']",skip\n', ["a", "b"]),
            ("Dakshina", "prompt\tromanized\n", ["romanized"]),
            ("Hinglish-TOP", "en_query\tcs_query\tcs_parse\nskip\tkeep\tskip\n", ["keep"]),
        ]:
            self.assertEqual(list(extra.human_sentences(name, io.StringIO(data))), expected)
        for data in ["WAC,PAC\nx,y", "Human-generated Hinglish\n'not a list'"]:
            with self.assertRaises(ValueError):
                list(extra.human_sentences("HinGE", io.StringIO(data)))

    def test_notebook_pins_and_helpers(self):
        cells = notebook("step1a_extra")
        original = notebook("step1a_data")
        self.assertEqual(cells[4], Path(extra.__file__).read_text(encoding="utf-8"))
        self.assertIn(original[3].split("contamination = attempt")[0], cells[2])
        self.assertIn(original[4].split("class ShardWriter")[0], cells[3])
        self.assertIn(original[4][original[4].index("def process_doc"):].strip(), cells[3])
        pins = ast.literal_eval(cells[1].split("SOURCES = ")[1].split("\n\nMIN_CHARS")[0])
        self.assertEqual(set(pins), {"PHINC", "HinGE", "Dakshina", "Hinglish-TOP"})
        for s in sources.SOURCES:
            if s.name in pins:
                info = pins[s.name]
                self.assertEqual((info["revision"], info["licence"], info["url"]), (s.revision, s.licence, s.url))
                for item in info["files"]:
                    self.assertIn(s.revision, item["url"])
                    self.assertRegex(item["sha256"], "^[0-9a-f]{64}$")
        for item in pins["Hinglish-TOP"]["files"]:
            self.assertIn("/Human%20Annotated%20Data/", item["url"])
        embedded = notebook("step1b_read")[2].split("embedded_files = ")[1].split("\nsettings[")[0]
        self.assertEqual(ast.literal_eval(embedded)["reading.py"], Path(reading.__file__).read_text(encoding="utf-8"))

    def test_filter_and_write_with_existing_part(self):
        cells = notebook("step1a_extra")
        ns = dict(vars(extra), io=io, MIN_CHARS=50, MAX_CHARS=20000)
        exec("import re, unicodedata\nfrom collections import Counter", ns)
        exec(cells[2].split("contamination = build_contamination()")[0], ns)
        exec(cells[3], ns)
        exec(cells[5], ns)
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp) / "hinglish_0000.jsonl.gz"
            with gzip.open(path, "wt") as f:
                f.write(json.dumps({"text": "OLD   " * 20}))
            seen, checked = extra.existing_hashes(tmp, ns["normalize_text"], ns["sha256_file"])
            self.assertEqual(len(checked), 1)
            stats = ns["new_stats"]()
            index = ns["ContaminationIndex"]({"sealed_300": ["a sealed sentence"]})
            out = io.StringIO()
            writer = ns["ExtraWriter"](out, "PHINC", "cc-by-4.0")
            good = "kept " * 15
            for text in ["short", "中" * 60, "old " * 20, good + "9876543210", good + "a sealed sentence", good]:
                ns["process_doc"]("hinglish", text, stats, seen, index, writer)
            for key in ["short", "script", "duplicate", "pii", "contamination"]:
                self.assertEqual(stats["dropped_" + key], 1)
            self.assertEqual(json.loads(out.getvalue()), dict(text=good.strip(), part="hinglish",
                                                             source="PHINC", licence="cc-by-4.0"))
        data = b"Sentence,English_Translation\nkeep,skip"
        ns["fetch_bytes"] = lambda url: data
        item = {"url": "fixture", "sha256": hashlib.sha256(data).hexdigest()}
        self.assertEqual(list(ns["source_texts"]("PHINC", {"files": [item]})), ["keep"])
        item["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            list(ns["source_texts"]("PHINC", {"files": [item]}))

    def test_optional_shard_verification_and_split(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp)
            base = root / "z-base"
            base.mkdir()
            (base / "manifest.json").write_text('{"name":"step1a_data"}')
            grouped = {"hinglish": []}
            self.assertIsNone(reading.add_step1a_extra(root, grouped))
            path = root / "a-extra" / "hinglish_extra_0000.jsonl.gz"
            path.parent.mkdir()
            with gzip.open(path, "wt") as f:
                for i in range(100):
                    f.write(json.dumps({"text": f"sample document for held out split {i}", "part": "hinglish"}) + "\n")
            entry = dict(file=path.name, part="hinglish", sha256=reading.sha256_file(path))
            manifest = dict(name="step1a_extra", shards=[entry])
            (path.parent / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(reading.find_step1a_dir(root), base)
            info = reading.add_step1a_extra(root, grouped)
            self.assertTrue(info["verified_shards"][0]["verified"])
            self.assertEqual(grouped["hinglish"], [path])
            texts, _ = reading.build_held_out_eval_slice([path], "hinglish", seed=1, held_out_fraction=0.5,
                                                        max_eval_docs=100, max_eval_chars=10000)
            self.assertTrue(texts)
            self.assertTrue(all(reading.is_held_out_doc(t, "hinglish", 1, 0.5) for t in texts))
            path.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                reading.add_step1a_extra(root, grouped)
