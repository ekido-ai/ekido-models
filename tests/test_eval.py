import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ekido_models.eval import check_disjoint, lines, paired, score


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
