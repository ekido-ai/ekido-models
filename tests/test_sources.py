import unittest
from dataclasses import replace

from ekido_models import check, sources


class Sources(unittest.TestCase):
    def test_the_list_as_it_is_has_no_problem(self):
        self.assertEqual(check.problems_in_sources(), [])

    def test_hosted_model_answers_are_never_training_data(self):
        for s in sources.SOURCES:
            if s.licence == "terms":
                self.assertEqual(s.use, "no", s.name)

    def test_a_source_without_an_allowed_licence_cant_be_used_for_training(self):
        bad = replace(sources.SOURCES[0], name="x", licence="cc-by-nc-4.0")
        self.assertFalse(sources.usable(bad))
        old = sources.SOURCES
        try:
            check.SOURCES = (*old, bad)
            self.assertTrue(any("isn't on the allowed list" in p for p in check.problems_in_sources()))
        finally:
            check.SOURCES = old

    def test_a_refused_source_says_why(self):
        bad = replace(sources.SOURCES[0], name="y", use="no", why="")
        old = sources.SOURCES
        try:
            check.SOURCES = (*old, bad)
            self.assertTrue(any("says why" in p for p in check.problems_in_sources()))
        finally:
            check.SOURCES = old

    def test_fineweb_english_is_usable(self):
        matches = [s for s in sources.SOURCES if s.name == "FineWeb (English)"]
        self.assertEqual(len(matches), 1)
        fw = matches[0]
        self.assertEqual(fw.url, "https://huggingface.co/datasets/HuggingFaceFW/fineweb")
        self.assertEqual(fw.licence, "odc-by")
        self.assertTrue(sources.usable(fw))

    def test_comi_lingua_excludes_translation_and_normalisation(self):
        comi = next(s for s in sources.SOURCES if "COMI-LINGUA" in s.name)
        self.assertIn("Sentences", comi.what)
        self.assertIn("language labels", comi.what)
        self.assertIn("Llama 3.3", comi.why)
        self.assertIn("GPT-OSS", comi.why)

    def test_teacher_output_source_is_usable_for_train_and_test(self):
        matches = [s for s in sources.SOURCES if "Gemma 4 26B-A4B-it" in s.name]
        self.assertEqual(len(matches), 1)
        t = matches[0]
        self.assertEqual(t.licence, "apache-2.0")
        self.assertEqual(t.use, "train+test")
        self.assertTrue(sources.usable(t))


if __name__ == "__main__":
    unittest.main()
