"""Review evaluation shared by the two step 0 notebooks. Only scoring needs ekido_core."""
import csv
import hashlib
import io
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path

TASK = "review-sentiment"
SEALED = "300 sealed reviews"
OLDER = "150 reviews of 28 December"
SHA256 = "d97710c131418baf4369b7ee4aeb14fe748db74d81c289918a533855dbf8d12b"
DEC28 = "review-sentiment-1.5b-20261228"
MLI_ANNOTATOR_COLS = (
    "Annotated by: Annotator 1",
    "Annotated by: Annotator 2",
    "Annotated by: Annotator 3",
)


def lines(path, expected=None):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(data).hexdigest()
    if expected and digest != expected:
        raise ValueError(f"{path}: expected SHA256 {expected}, got {digest}")
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def check_disjoint(train, tests):
    def plain(row):
        return " ".join(row["text"].lower().split())

    seen = set(map(plain, train))
    for name, rows in tests.items():
        if seen.intersection(map(plain, rows)):
            raise AssertionError(f"{name} overlaps training")


def load(root):
    """Read the old arm. Keep the original order until the training shuffle."""
    experiments = Path(root) / "experiments"
    recipes = experiments / "recipes"
    before = experiments / "results" / DEC28
    with (recipes / TASK / "train.csv").open(encoding="utf-8-sig", newline="") as f:
        original = list(csv.DictReader(f))
    extra = lines(before / "reviews/train.jsonl")
    tests = {SEALED: lines(recipes / "review-sentiment-more-hinglish/test2.jsonl", SHA256),
             OLDER: lines(before / "reviews/test.jsonl")}
    if (len(original), len(extra), len(tests[SEALED]), len(tests[OLDER])) != (500, 501, 300, 150):
        raise ValueError("Unexpected review counts")
    train = [{k: row[k] for k in ("text", "label")} for row in original + extra]
    check_disjoint(train, tests)
    return train, tests


def score(rows, answers, passes=None):
    if passes is None:
        from ekido_core.recipes import passes
    records = [dict(row, answer=a, passed=bool(passes(TASK, a, row["label"])))
               for row, a in zip(rows, answers, strict=True)]
    result = {"rows": len(records), "right": sum(r["passed"] for r in records), "answers": records}
    for field in ("lang", "label"):
        result[field] = {}
        for value in sorted({r[field] for r in records}):
            group = [r["passed"] for r in records if r[field] == value]
            result[field][value] = f"{sum(group)}/{len(group)}"
    return result


def baselines(root):
    folder = Path(root) / "experiments/results/review-sentiment-hinglish-20261230"
    out = {}
    for name, right in (("old", 264), ("more", 268)):
        run = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        rows = run["scores"][SEALED]["answers"]
        if run["test_sha256"] != SHA256 or len(rows) != 300 or sum(r["passed"] for r in rows) != right:
            raise ValueError(f"Unexpected {name} baseline")
        out[name] = rows
    return out


def paired(before, after, draws=10_000, seed=1):
    """Resample whole review pairs. Gains and interval endpoints are percentage points."""
    diff = []
    for a, b in zip(before, after, strict=True):
        if any(a[k] != b[k] for k in ("text", "label", "lang")):
            raise ValueError("Review pairs are out of order or differ")
        diff.append(int(b["passed"]) - int(a["passed"]))
    if not diff:
        raise ValueError("No review pairs")
    rng = random.Random(seed)
    n = len(diff)
    samples = sorted(sum(rng.choices(diff, k=n)) for _ in range(draws))
    return {"fixed": diff.count(1), "broke": diff.count(-1), "gain": sum(diff),
            "gain_pp": 100 * sum(diff) / n, "draws": draws, "seed": seed,
            "range95_pp": [100 * samples[int(p * draws)] / n for p in (0.025, 0.975)]}


def load_comi_mli(path_or_url):
    """Read COMI-LINGUA MLI_test.csv. Label is the majority of the three annotators; rows without one are dropped."""
    target = str(path_or_url)
    if target.startswith(("https://", "http://")):
        with urllib.request.urlopen(target, timeout=60) as response:
            data = response.read()
    else:
        data = Path(target).read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    required = ("Sentences", *MLI_ANNOTATOR_COLS)
    missing = [col for col in required if not reader.fieldnames or col not in reader.fieldnames]
    if missing:
        raise ValueError(f"{target}: missing columns {missing}")
    rows = []
    dropped = 0
    for raw in reader:
        text = (raw.get("Sentences") or "").strip()
        votes = [(raw.get(col) or "").strip().lower() for col in MLI_ANNOTATOR_COLS]
        counts = Counter(v for v in votes if v).most_common()
        if text and counts and counts[0][1] >= 2:
            rows.append({"text": text, "label": counts[0][0]})
        else:
            dropped += 1
    return rows, dropped


def score_mli(rows, answers):
    """Score matrix-language predictions in the same style as score()."""
    records = []
    for row, answer in zip(rows, answers, strict=True):
        guess = str(answer).strip().lower()
        target = str(row["label"]).strip().lower()
        records.append(dict(row, answer=answer, passed=guess == target))
    result = {"rows": len(records), "right": sum(r["passed"] for r in records), "answers": records, "label": {}}
    for value in sorted({r["label"] for r in records}):
        group = [r["passed"] for r in records if r["label"] == value]
        result["label"][value] = f"{sum(group)}/{len(group)}"
    return result
