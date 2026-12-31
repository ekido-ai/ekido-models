import unittest
from dataclasses import replace

from ekido_models import check, sources


class Sources(unittest.TestCase):
    def test_extra_hinglish_sources(self):
        by_name = {s.name: s for s in sources.SOURCES}
        for name, licence, revision, included, excluded in [
            ("PHINC", "cc-by-4.0", "44b5471df75e508b9d6fcdbcc93df04bb1e84056", "Sentence", "English_Translation"),
            ("HinGE", "cc-by-4.0", "e25a10382d9adb77f3a4f03b721fbd0a43c0de4c", "Human-generated Hinglish", "WAC, PAC"),
            ("Dakshina", "cc-by-sa-4.0", "v1.0", "hi.romanized.rejoined.tsv", "lexicons"),
            ("Hinglish-TOP", "apache-2.0", "fdd3998a6573130659bfa1ce4b1ebe698df2bf3a", "cs_query", "Synthetically Generated Data"),
        ]:
            s = by_name[name]
            self.assertTrue(sources.usable(s))
            self.assertEqual((s.licence, s.revision), (licence, revision))
            self.assertIn(included, s.what)
            self.assertIn(excluded, s.what)
        self.assertIn("model card", by_name["Dakshina"].why)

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
