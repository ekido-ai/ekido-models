"""Every source of training or test data, with its licence and how we may use it.

A source may be used only if it is listed here, with its licence read on its own page, and `use` is not "no".
This list is the rule: the check in `check.py` and the tests read it.
"""
from __future__ import annotations

from dataclasses import dataclass

# Licences that allow training a model we sell, if we name the source.
COMMERCIAL_OK = {"apache-2.0", "mit", "cc-by-4.0", "cc-by-sa-4.0", "odc-by", "cc0-1.0"}


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    licence: str
    what: str
    use: str  # "train", "test", "train+test", "check" (licence still to be read) or "no"
    why: str = ""
    revision: str = ""


SOURCES = (
    Source("PHINC", "https://huggingface.co/datasets/LingoIITGN/PHINC", "cc-by-4.0",
           "PHINC.csv: only Sentence (Hinglish). Exclude English_Translation.", "train",
           revision="44b5471df75e508b9d6fcdbcc93df04bb1e84056"),
    Source("HinGE", "https://huggingface.co/datasets/LingoIITGN/HinGE", "cc-by-4.0",
           "HinGE.csv: each item in Human-generated Hinglish. Exclude Hindi, English, WAC, PAC and ratings.", "train",
           revision="e25a10382d9adb77f3a4f03b721fbd0a43c0de4c"),
    Source("Dakshina", "https://github.com/google-research-datasets/dakshina", "cc-by-sa-4.0",
           "hi/romanized/hi.romanized.rejoined.tsv column 2 only, Wikipedia Hindi romanised by native speakers. "
           "Exclude prompts, split and aligned copies, lexicons, native text and other languages.", "train",
           "Share-alike applies. The model card must name Dakshina and its licence. "
           "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar "
           "(generation 1590618303711280, Hindi TSV SHA256 b76ed65680986c8f93552a5946c97f02b1c48a2ed9491fa42cea64f094c12894).",
           revision="v1.0"),
    Source("Hinglish-TOP", "https://github.com/google-research-datasets/Hinglish-TOP-Dataset", "apache-2.0",
           "Dataset/Human Annotated Data/ train.tsv, validation.tsv and test.tsv: cs_query only. "
           "Exclude Synthetically Generated Data, English, parses and domains.", "train",
           revision="fdd3998a6573130659bfa1ce4b1ebe698df2bf3a"),
    Source("Sangraha (AI4Bharat)", "https://huggingface.co/datasets/ai4bharat/sangraha", "cc-by-4.0",
           "Hindi text: 34.5 billion tokens, partly translated and partly in Latin letters", "train"),
    Source("COMI-LINGUA (IIT Gandhinagar)", "https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA", "cc-by-4.0",
           "Real Hinglish, labelled by three people. Only the original Sentences column and language labels (LID/MLI) are used",
           "train+test",
           "Translation (MT) and normalisation (TN) columns are never used: they started from Llama 3.3 and GPT-OSS outputs, and Llama's licence requires \"Llama\" in the name of any model trained on its outputs."),
    Source("FineWeb (English)", "https://huggingface.co/datasets/HuggingFaceFW/fineweb", "odc-by",
           "English web text from CommonCrawl (ODC-By v1.0; also subject to CommonCrawl's terms of use)", "train",
           "Licence read on https://huggingface.co/datasets/HuggingFaceFW/fineweb and https://opendatacommons.org/licenses/by/1-0/."),
    Source("FineWeb-2", "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2", "odc-by", "Web text in many languages", "train"),
    Source("Aya dataset", "https://huggingface.co/datasets/CohereLabs/aya_dataset", "apache-2.0", "Instructions and answers, Hindi included", "train"),
    Source("IndicAlign", "https://huggingface.co/datasets/ai4bharat/indic-align", "cc-by-4.0", "Instructions and answers in Indian languages", "train"),
    Source("Open teacher output (Gemma 4 26B-A4B-it, Q4_0)", "https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF", "apache-2.0",
           "Synthetic seller inputs and double-checked outputs written by Gemma 4 26B-A4B-it (pinned revision 1ca99aae748b4b01f609fa51eb23682ee5f00b85) for step 2 jobs.",
           "train+test",
           "Teacher weights are under Apache 2.0. Sealed test splits are cut by input seed before filtering and never mixed with training."),
    Source("Aksharantar", "https://huggingface.co/datasets/ai4bharat/Aksharantar", "cc", "Hindi words in Devanagari and in Latin letters", "check",
           "The page says only \"cc\": find which licence before use."),
    Source("Sealed reviews of 30 Dec 2026", "https://github.com/ekido-ai/ekido-core/tree/main/experiments/recipes/review-sentiment-more-hinglish",
           "ekido", "300 test reviews written by an AI agent", "test", "Test only. Whether the writing tool's terms allow more is still to be checked."),
    Source("900 training reviews of 30 Dec 2026", "https://github.com/ekido-ai/ekido-core/tree/main/experiments/recipes/review-sentiment-more-hinglish",
           "ekido", "Written with a hosted model's tool", "no",
           "The tool's terms for training on its output are not checked yet."),
    Source("Answers of Gemini or any hosted model", "https://ai.google.dev/gemini-api/terms", "terms", "Text written by a hosted model", "no",
           "Their terms forbid training competing models. Use an open model under Apache 2.0 as the teacher instead."),
    Source("Mendeley Hinglish sentiment, YouTube comments, scraped tweets", "", "unknown", "Hinglish sentiment sets found on 30 Dec 2026", "no",
           "No clear licence, or taken from social media."),
)

ALLOWED_USES = {"train", "test", "train+test", "check", "no"}


def usable(source: Source) -> bool:
    """True if the source may be used for training today."""
    return "train" in source.use and source.licence in COMMERCIAL_OK
