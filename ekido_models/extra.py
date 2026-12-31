"""Select the human text from the four pinned step 1a extra sources."""
import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path


def human_sentences(source, stream):
    if source == "Dakshina":
        for original, romanized in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            yield romanized
        return

    column = {"PHINC": "Sentence", "HinGE": "Human-generated Hinglish", "Hinglish-TOP": "cs_query"}[source]
    if source == "Hinglish-TOP":
        rows = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
    else:
        rows = csv.DictReader(stream)
    if column not in (rows.fieldnames or []):
        raise ValueError(f"{source}: missing {column}")
    for row in rows:
        if source == "HinGE":
            items = ast.literal_eval(row[column])
            if not isinstance(items, list) or not all(isinstance(t, str) for t in items):
                raise ValueError("Expected a list of human Hinglish sentences")
            yield from items
        else:
            yield row[column]


def existing_hashes(root, normalize_text, sha256_file):
    """Read only the original Hinglish shards, including inputs mounted without a manifest."""
    seen = set()
    checked = []
    for path in sorted(Path(root).rglob("hinglish_[0-9][0-9][0-9][0-9].jsonl.gz")):
        digest = sha256_file(path)
        manifest = path.parent / "manifest.json"
        if manifest.is_file():
            entries = json.loads(manifest.read_text(encoding="utf-8"))["shards"]
            if not any(e["file"] == path.name and e["part"] == "hinglish" and e["sha256"] == digest for e in entries):
                raise ValueError(f"Unverified input shard: {path}")
        with gzip.open(path, "rt", encoding="utf-8") as rows:
            for line in rows:
                norm = normalize_text(json.loads(line)["text"])
                seen.add(hashlib.sha256(norm.encode("utf-8")).digest()[:16])
        checked.append({"file": str(path), "sha256": digest})
    return seen, checked
