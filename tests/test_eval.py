import csv
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ekido_models.eval import MLI_ANNOTATOR_COLS, check_disjoint, lines, load_comi_mli, paired, score, score_mli


class ReviewTests(unittest.TestCase):
    def test_hash_before_parsing(self):
        with TemporaryDirectory(dir=".") as folder:
            path = Path(folder) / "rows"
            data = b'{"text":"ok"}\n'
            path.write_bytes(data.replace(b"\n", b"\r\n"))
            digest = hashlib.sha256(data).hexdigest()
            self.assertEqual(lines(path, digest), [{"text": "ok"}])
            path.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                lines(path, digest)

    def test_both_tests_are_held_out(self):
        train = [{"text": " Very  GOOD "}]
        for name in ("a", "b"):
            tests = {"a": [], "b": []}
            check_disjoint(train, tests)
            tests[name].append({"text": "very\ngood"})
            with self.assertRaises(AssertionError):
                check_disjoint(train, tests)

    def test_score(self):
        def passes(task, answer, label):
            self.assertEqual(task, "review-sentiment")
            return answer.strip() == label

        rows = [dict(text=x, lang="english", label="positive") for x in ("a", "b")]
        result = score(rows, [" positive ", "no"], passes)
        self.assertEqual(result["right"], 1)
        self.assertEqual(result["lang"], {"english": "1/2"})
        self.assertEqual(result["label"], {"positive": "1/2"})
        self.assertEqual(result["answers"][0]["answer"], " positive ")
        with self.assertRaises(ValueError):
            score(rows, ["no"], passes)

    def test_pairs(self):
        old = [dict(text=str(i), lang="hindi", label="neutral", passed=i == 0) for i in range(4)]
        new = [dict(r, passed=i in (1, 2)) for i, r in enumerate(old)]
        result = paired(old, new)
        self.assertEqual(result, paired(old, new))
        self.assertEqual([result[k] for k in ("fixed", "broke", "gain", "gain_pp")], [2, 1, 1, 25])
        self.assertEqual(paired(old, old)["range95_pp"], [0, 0])
        with self.assertRaises(ValueError):
            paired(old, new[::-1])
        with self.assertRaises(ValueError):
            paired(old, new[:-1])

    def test_load_comi_mli_majority_and_drops(self):
        header = ["Sentences", *MLI_ANNOTATOR_COLS]
        sample = [
            ["First sentence", "hi", "hi", "hi"],
            ["Second sentence", "en", "hi", " EN "],
            ["Third sentence", " HI ", "", "hi"],
            ["Tie three ways", "hi", "en", "other"],
            ["Tie with blank", "hi", "en", ""],
            ["Single vote only", "hi", "", ""],
            ["All blank", "", "", ""],
            ["   ", "hi", "hi", "hi"],
        ]
        with TemporaryDirectory(dir=".") as folder:
            path = Path(folder) / "MLI_test.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(sample)
            rows, dropped = load_comi_mli(path)
            self.assertEqual(dropped, 5)
            self.assertEqual(rows, [
                {"text": "First sentence", "label": "hi"},
                {"text": "Second sentence", "label": "en"},
                {"text": "Third sentence", "label": "hi"},
            ])

            bad_path = Path(folder) / "bad.csv"
            with bad_path.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(["Sentences", "Wrong"])
            with self.assertRaisesRegex(ValueError, "missing columns"):
                load_comi_mli(bad_path)

    def test_score_mli(self):
        rows = [
            {"text": "s1", "label": "hi"},
            {"text": "s2", "label": "hi"},
            {"text": "s3", "label": "en"},
        ]
        result = score_mli(rows, [" HI ", "en", "en"])
        self.assertEqual(result["rows"], 3)
        self.assertEqual(result["right"], 2)
        self.assertEqual(result["label"], {"hi": "1/2", "en": "1/1"})
        self.assertEqual(result["answers"][0]["answer"], " HI ")
        self.assertTrue(result["answers"][0]["passed"])
        self.assertFalse(result["answers"][1]["passed"])
        with self.assertRaises(ValueError):
            score_mli(rows, ["hi"])
