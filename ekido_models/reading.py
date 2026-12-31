"""Helpers for step 1b continued pre-training: shard checks, held-out split, packing, and resume.

Uses only the Python standard library at import time so CI without torch can import and test it.
PyTorch / transformers functions import torch lazily when called.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

from .vocab import bits_per_char

ROUND_SCHEDULE: dict[str, int | None] = {
    "A": 10_000_000,
    "B": 30_000_000,
    "C": 100_000_000,
    "D": None,
}

# Projection suffixes skipped even when they sit under an attention or MLP block.
_EXCLUDED_MODULE_PARTS = (
    "embed_tokens",
    "lm_head",
    "wte",
    "wpe",
    "vision",
    "visual",
    "audio",
    "multi_modal_projector",
    "mm_projector",
    "norm",
    "layernorm",
    "rmsnorm",
    "rotary_emb",
    "router",
    "gate_network",
)
_INCLUDED_BLOCK_PARTS = ("self_attn", "linear_attn", "attn", "mlp", "feed_forward", "ffn")


def normalize_text(text: str) -> str:
    """Lowercase and collapse runs of whitespace for stable hashing and dedup checks."""
    return " ".join(text.lower().split())


def sha256_file(path: Path | str, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Compute hex SHA-256 of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def find_step1a_dir(search_root: Path | str, max_depth: int = 5) -> Path:
    """Locate the directory holding step-1a's manifest.json under a Kaggle input root.

    Prefers a path ending with `results/step1a_data` when multiple manifests exist.
    """
    root = Path(search_root)
    if not root.exists():
        raise FileNotFoundError(f"Input root does not exist: {root}")

    candidates: list[Path] = []
    if (root / "manifest.json").is_file():
        candidates.append(root)
    preferred = root / "results" / "step1a_data"
    if (preferred / "manifest.json").is_file():
        candidates.append(preferred)

    def _walk(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        for entry in entries:
            if not entry.is_dir():
                continue
            if (entry / "manifest.json").is_file():
                candidates.append(entry)
            _walk(entry, depth + 1)

    _walk(root, 1)

    unique: list[Path] = []
    seen: set[Path] = set()
    for c in candidates:
        resolved = c.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(c)

    if not unique:
        raise FileNotFoundError(f"Could not find step1a manifest.json under {root}")

    for c in unique:
        parts = c.parts
        if len(parts) >= 2 and parts[-2:] == ("results", "step1a_data"):
            return c
    for c in unique:
        if json.loads((c / "manifest.json").read_text(encoding="utf-8")).get("name") != "step1a_extra":
            return c
    raise FileNotFoundError(f"Only step1a_extra found under {root}")


def add_step1a_extra(search_root: Path | str, grouped: dict[str, list[Path]]) -> dict[str, Any] | None:
    """Verify the optional extra shard before adding it to the existing Hinglish split."""
    candidates = []
    for path in sorted(Path(search_root).rglob("manifest.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            if path.parent.name == "step1a_extra":
                raise
            continue
        if path.parent.name == "step1a_extra" or (isinstance(data, dict) and data.get("name") == "step1a_extra"):
            candidates.append(path.parent)
    if not candidates:
        return None
    if len(candidates) != 1:
        raise ValueError(f"Mount only one step1a_extra run: {candidates}")
    base = candidates[0]
    manifest, checked = load_and_verify_manifest(base)
    if len(checked) != 1 or checked[0]["part"] != "hinglish" or checked[0]["file"] != "hinglish_extra_0000.jsonl.gz":
        raise ValueError(f"Unexpected step1a_extra shards in {base}")
    path = base / checked[0]["file"]
    grouped["hinglish"].append(path)
    return {"path": str(path), "verified_shards": checked, "sources": manifest.get("sources", {})}


def load_and_verify_manifest(
    step1a_dir: Path | str,
    check_sha256: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load step1a manifest.json and verify every shard exists and matches its SHA-256."""
    base = Path(step1a_dir)
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {base}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError(f"{manifest_path}: manifest has no shards")

    checked: list[dict[str, Any]] = []
    for entry in shards:
        filename = entry["file"]
        shard_path = base / filename
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing shard listed in manifest: {shard_path}")
        actual_bytes = shard_path.stat().st_size
        expected_bytes = entry.get("bytes")
        if expected_bytes is not None and actual_bytes != expected_bytes:
            raise ValueError(
                f"{filename}: expected {expected_bytes} bytes, got {actual_bytes}"
            )
        expected_sha = entry.get("sha256")
        if not expected_sha:
            raise ValueError(f"{filename}: missing sha256 in manifest")
        actual_sha = sha256_file(shard_path) if check_sha256 else None
        if check_sha256 and actual_sha != expected_sha:
            raise ValueError(
                f"{filename}: expected SHA256 {expected_sha}, got {actual_sha}"
            )
        checked.append(
            {
                "file": filename,
                "part": entry["part"],
                "bytes": actual_bytes,
                "sha256": actual_sha if check_sha256 else expected_sha,
                "verified": bool(check_sha256),
            }
        )
    return manifest, checked


def shards_by_part(step1a_dir: Path | str, manifest: dict[str, Any]) -> dict[str, list[Path]]:
    """Return sorted shard Paths grouped by part name."""
    base = Path(step1a_dir)
    grouped: dict[str, list[str]] = {}
    for entry in manifest.get("shards", []):
        grouped.setdefault(entry["part"], []).append(entry["file"])
    return {part: [base / name for name in sorted(names)] for part, names in grouped.items()}


def compute_part_shares(manifest: dict[str, Any]) -> tuple[dict[str, float], str, dict[str, Any]]:
    """Compute normalized part shares from the step-1a manifest.

    Uses `targets_chars` when present (the intended mix), falling back to `chars_kept`.
    Only parts with at least one shard receive a positive share; missing parts are reported.
    """
    present_parts = {entry["part"] for entry in manifest.get("shards", [])}
    if not present_parts:
        raise ValueError("Manifest contains no shards")

    targets = manifest.get("targets_chars") or {}
    parts_meta = manifest.get("parts") or {}

    if targets:
        raw = {p: float(targets[p]) for p in targets if p in present_parts and float(targets[p]) > 0}
        missing = sorted(p for p in targets if p not in present_parts)
        source = "manifest_targets_chars"
    else:
        raw = {}
        missing = []
        source = "manifest_chars_kept_fallback"

    if not raw:
        raw = {
            p: float(parts_meta.get(p, {}).get("chars_kept", 0))
            for p in sorted(present_parts)
            if float(parts_meta.get(p, {}).get("chars_kept", 0)) > 0
        }
        source = "manifest_chars_kept_fallback"
        if not raw:
            raw = {p: 1.0 for p in sorted(present_parts)}
            source = "uniform_fallback"

    total = sum(raw.values())
    shares = {p: raw[p] / total for p in sorted(raw)}
    info = {
        "source": source,
        "missing_target_parts": missing,
        "present_parts": sorted(present_parts),
        "raw_weights": {p: raw[p] for p in sorted(raw)},
    }
    return shares, source, info


def is_held_out_doc(text: str, part: str, seed: int, held_out_fraction: float = 0.02) -> bool:
    """Deterministic document-level train/held-out split based on SHA-256 of normalized text.

    Because the decision depends only on `(seed, part, normalize_text(text))`, the exact same
    documents are held out across sessions and resumes without storing full document lists.
    """
    if not (0.0 <= held_out_fraction < 1.0):
        raise ValueError(f"held_out_fraction must be in [0, 1), got {held_out_fraction}")
    if held_out_fraction == 0.0:
        return False
    key = f"{seed}:heldout:{part}:{normalize_text(text)}".encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / float(1 << 64)
    return bucket < held_out_fraction


def iter_shard_records(path: Path | str) -> Iterator[dict[str, Any]]:
    """Yield decoded JSON records from a gzip JSON-lines shard."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_held_out_eval_slice(
    shard_paths: Sequence[Path | str],
    part: str,
    seed: int,
    held_out_fraction: float = 0.02,
    max_eval_docs: int = 400,
    max_eval_chars: int = 120_000,
    min_eval_chars: int = 20,
) -> tuple[list[str], dict[str, Any]]:
    """Stream one part's shards and collect its fixed held-out evaluation slice.

    Returns `(eval_texts, stats)`. All documents flagged by `is_held_out_doc` are excluded
    from training by `PartShardCursor`; `eval_texts` is a deterministic prefix-bounded slice
    of those held-out docs (up to `max_eval_docs` / `max_eval_chars`) for fast BPC scoring.
    """
    eval_texts: list[str] = []
    eval_chars = 0
    total_docs = 0
    total_chars = 0
    held_out_docs = 0
    held_out_chars = 0
    train_docs = 0
    train_chars = 0
    eval_hasher = hashlib.sha256()
    held_out_hasher = hashlib.sha256()

    for path in sorted(Path(p) for p in shard_paths):
        for rec in iter_shard_records(path):
            text = rec.get("text", "")
            if not isinstance(text, str) or not text.strip():
                continue
            total_docs += 1
            total_chars += len(text)
            if is_held_out_doc(text, part, seed, held_out_fraction):
                held_out_docs += 1
                held_out_chars += len(text)
                held_out_hasher.update(
                    hashlib.sha256(normalize_text(text).encode("utf-8")).digest()
                )
                if (
                    len(text) >= min_eval_chars
                    and len(eval_texts) < max_eval_docs
                    and eval_chars < max_eval_chars
                ):
                    eval_texts.append(text)
                    eval_chars += len(text)
                    eval_hasher.update(text.encode("utf-8") + b"\n")
            else:
                train_docs += 1
                train_chars += len(text)

    stats = {
        "part": part,
        "seed": seed,
        "held_out_fraction": held_out_fraction,
        "total_docs": total_docs,
        "total_chars": total_chars,
        "train_docs": train_docs,
        "train_chars": train_chars,
        "held_out_docs": held_out_docs,
        "held_out_chars": held_out_chars,
        "held_out_digest_sha256": held_out_hasher.hexdigest(),
        "eval_docs": len(eval_texts),
        "eval_chars": eval_chars,
        "eval_slice_sha256": eval_hasher.hexdigest(),
    }
    return eval_texts, stats


class PartShardCursor:
    """Resumable streaming reader for one part's training documents (held-out excluded)."""

    def __init__(
        self,
        part: str,
        shard_paths: Sequence[Path | str],
        seed: int,
        held_out_fraction: float = 0.02,
        state: dict[str, Any] | None = None,
    ) -> None:
        self.part = part
        self.shard_paths = [Path(p) for p in sorted(Path(x) for x in shard_paths)]
        self.seed = seed
        self.held_out_fraction = held_out_fraction
        self.shard_idx = 0
        self.line_idx = 0
        self.docs_yielded = 0
        self.chars_yielded = 0
        self.held_out_skipped = 0
        self.exhausted = len(self.shard_paths) == 0
        self._handle: Any = None
        self._opened_shard_idx: int | None = None
        if state is not None:
            self.load_state(state)

    def _close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
            self._opened_shard_idx = None

    def _ensure_open(self) -> bool:
        while self.shard_idx < len(self.shard_paths):
            if self._opened_shard_idx != self.shard_idx:
                self._close()
                fh = gzip.open(self.shard_paths[self.shard_idx], "rt", encoding="utf-8")
                # Seek forward to line_idx when resuming mid-shard.
                for _ in range(self.line_idx):
                    if not fh.readline():
                        fh.close()
                        self.shard_idx += 1
                        self.line_idx = 0
                        fh = None
                        break
                if fh is None:
                    continue
                self._handle = fh
                self._opened_shard_idx = self.shard_idx
            return True
        self._close()
        self.exhausted = True
        return False

    def next_doc(self) -> str | None:
        """Return the next training document text, or None once all shards are exhausted."""
        if self.exhausted:
            return None
        while self._ensure_open():
            line = self._handle.readline()
            if not line:
                self._close()
                self.shard_idx += 1
                self.line_idx = 0
                continue
            self.line_idx += 1
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            text = rec.get("text", "")
            if not isinstance(text, str) or not text.strip():
                continue
            if is_held_out_doc(text, self.part, self.seed, self.held_out_fraction):
                self.held_out_skipped += 1
                continue
            self.docs_yielded += 1
            self.chars_yielded += len(text)
            return text
        self.exhausted = True
        return None

    def get_state(self) -> dict[str, Any]:
        return {
            "part": self.part,
            "shard_idx": self.shard_idx,
            "line_idx": self.line_idx,
            "docs_yielded": self.docs_yielded,
            "chars_yielded": self.chars_yielded,
            "held_out_skipped": self.held_out_skipped,
            "exhausted": self.exhausted,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self._close()
        self.shard_idx = int(state.get("shard_idx", 0))
        self.line_idx = int(state.get("line_idx", 0))
        self.docs_yielded = int(state.get("docs_yielded", 0))
        self.chars_yielded = int(state.get("chars_yielded", 0))
        self.held_out_skipped = int(state.get("held_out_skipped", 0))
        self.exhausted = bool(state.get("exhausted", self.shard_idx >= len(self.shard_paths)))

    def close(self) -> None:
        self._close()


class TokenPacker:
    """Pack variable-length documents into fixed `seq_len` blocks separated by `eos_token_id`."""

    def __init__(self, seq_len: int, eos_token_id: int, state: dict[str, Any] | None = None) -> None:
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")
        if eos_token_id < 0:
            raise ValueError(f"eos_token_id must be >= 0, got {eos_token_id}")
        self.seq_len = int(seq_len)
        self.eos_token_id = int(eos_token_id)
        self.buffer: list[int] = []
        self.total_docs = 0
        self.total_tokens_added = 0
        self.total_blocks = 0
        self.tokens_by_part: dict[str, int] = {}
        self.docs_by_part: dict[str, int] = {}
        if state is not None:
            self.load_state(state)

    def add_document(self, token_ids: Sequence[int], part: str | None = None) -> list[list[int]]:
        """Append one document (with an EOS separator between documents) and return full blocks."""
        ids = [int(t) for t in token_ids]
        if not ids:
            return []
        added: list[int] = []
        if self.total_docs > 0:
            added.append(self.eos_token_id)
        added.extend(ids)
        self.buffer.extend(added)
        self.total_docs += 1
        self.total_tokens_added += len(added)
        if part is not None:
            self.tokens_by_part[part] = self.tokens_by_part.get(part, 0) + len(added)
            self.docs_by_part[part] = self.docs_by_part.get(part, 0) + 1

        blocks: list[list[int]] = []
        while len(self.buffer) >= self.seq_len:
            blocks.append(self.buffer[: self.seq_len])
            del self.buffer[: self.seq_len]
            self.total_blocks += 1
        return blocks

    def get_state(self) -> dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "eos_token_id": self.eos_token_id,
            "buffer": list(self.buffer),
            "total_docs": self.total_docs,
            "total_tokens_added": self.total_tokens_added,
            "total_blocks": self.total_blocks,
            "tokens_by_part": dict(self.tokens_by_part),
            "docs_by_part": dict(self.docs_by_part),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if int(state["seq_len"]) != self.seq_len:
            raise ValueError(
                f"Cannot resume packer with seq_len={self.seq_len} from state seq_len={state['seq_len']}"
            )
        if int(state["eos_token_id"]) != self.eos_token_id:
            raise ValueError(
                f"Cannot resume packer with eos={self.eos_token_id} from state eos={state['eos_token_id']}"
            )
        self.buffer = [int(t) for t in state.get("buffer", [])]
        self.total_docs = int(state.get("total_docs", 0))
        self.total_tokens_added = int(state.get("total_tokens_added", 0))
        self.total_blocks = int(state.get("total_blocks", 0))
        self.tokens_by_part = {str(k): int(v) for k, v in (state.get("tokens_by_part") or {}).items()}
        self.docs_by_part = {str(k): int(v) for k, v in (state.get("docs_by_part") or {}).items()}


class PartMixScheduler:
    """Choose the next part to read so actual token counts follow target shares."""

    def __init__(self, target_shares: dict[str, float], state: dict[str, Any] | None = None) -> None:
        positive = {p: float(w) for p, w in target_shares.items() if float(w) > 0}
        if not positive:
            raise ValueError("target_shares must have at least one positive weight")
        total = sum(positive.values())
        self.target_shares: dict[str, float] = {p: positive[p] / total for p in sorted(positive)}
        self.tokens_by_part: dict[str, int] = {p: 0 for p in self.target_shares}
        self.docs_by_part: dict[str, int] = {p: 0 for p in self.target_shares}
        self.exhausted: dict[str, dict[str, Any]] = {}
        if state is not None:
            self.load_state(state)

    def pick_next_part(self) -> str | None:
        """Pick the non-exhausted part furthest behind its target share (deterministic ties)."""
        active = [p for p in self.target_shares if p not in self.exhausted]
        if not active:
            return None
        total = sum(self.tokens_by_part.values())
        if total == 0:
            return max(active, key=lambda p: (self.target_shares[p], p))
        active_share_sum = sum(self.target_shares[p] for p in active)
        return max(
            active,
            key=lambda p: (
                (self.target_shares[p] / active_share_sum) - (self.tokens_by_part.get(p, 0) / total),
                self.target_shares[p],
                p,
            ),
        )

    def record(self, part: str, tokens: int, docs: int = 1) -> None:
        self.tokens_by_part[part] = self.tokens_by_part.get(part, 0) + int(tokens)
        self.docs_by_part[part] = self.docs_by_part.get(part, 0) + int(docs)

    def mark_exhausted(self, part: str, round_target_tokens: int | None = None) -> None:
        if part in self.exhausted:
            return
        total = sum(self.tokens_by_part.values())
        emitted = self.tokens_by_part.get(part, 0)
        actual_share = (emitted / total) if total > 0 else 0.0
        target_share = self.target_shares.get(part, 0.0)
        shortfall = None
        if round_target_tokens is not None:
            shortfall = max(0, int(round(target_share * round_target_tokens)) - emitted)
        self.exhausted[part] = {
            "part": part,
            "exhausted_at_total_tokens": total,
            "tokens_emitted": emitted,
            "docs_emitted": self.docs_by_part.get(part, 0),
            "target_share": target_share,
            "actual_share_at_exhaustion": actual_share,
            "estimated_shortfall_tokens": shortfall,
        }

    def actual_shares(self) -> dict[str, float]:
        total = sum(self.tokens_by_part.values())
        if total == 0:
            return {p: 0.0 for p in self.target_shares}
        return {p: self.tokens_by_part.get(p, 0) / total for p in self.target_shares}

    def get_state(self) -> dict[str, Any]:
        return {
            "target_shares": dict(self.target_shares),
            "tokens_by_part": dict(self.tokens_by_part),
            "docs_by_part": dict(self.docs_by_part),
            "exhausted": dict(self.exhausted),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.tokens_by_part = {p: int((state.get("tokens_by_part") or {}).get(p, 0)) for p in self.target_shares}
        self.docs_by_part = {p: int((state.get("docs_by_part") or {}).get(p, 0)) for p in self.target_shares}
        self.exhausted = dict(state.get("exhausted") or {})


@dataclass
class ResumeState:
    """Serializable checkpoint state for resuming step-1b reading across Kaggle sessions."""

    base_model: str
    base_revision: str
    round_name: str
    round_tokens: int
    seq_len: int
    seed: int
    global_step: int = 0
    round_step: int = 0
    round_total_steps: int = 0
    tokens_seen_total: int = 0
    tokens_seen_round: int = 0
    round_complete: bool = False
    english_bpc_baseline: float | None = None
    stopped_reason: str | None = None
    adapter_dir: str = ""
    part_cursors: dict[str, dict[str, Any]] = field(default_factory=dict)
    mix_state: dict[str, Any] = field(default_factory=dict)
    packer_state: dict[str, Any] = field(default_factory=dict)
    timestamp_unix: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResumeState":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def save_resume_state(path: Path | str, state: ResumeState) -> Path:
    """Atomically write resume_state.json using a temp file and replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, target)
    return target


def load_resume_state(path: Path | str) -> ResumeState:
    """Read and parse a saved resume_state.json."""
    return ResumeState.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def find_previous_checkpoint(search_root: Path | str, max_depth: int = 5) -> tuple[Path, ResumeState] | None:
    """Search a Kaggle input mount for a previous version's adapter checkpoint + resume_state.json.

    Returns `(adapter_dir, ResumeState)` or `None` if no previous checkpoint is mounted.
    """
    root = Path(search_root)
    if not root.exists():
        return None

    hits: list[tuple[float, Path, ResumeState]] = []

    def _check_dir(d: Path) -> None:
        state_file = d / "resume_state.json"
        cfg_file = d / "adapter_config.json"
        if state_file.is_file() and cfg_file.is_file():
            try:
                state = load_resume_state(state_file)
                hits.append((float(state.timestamp_unix or 0.0), d, state))
            except Exception:
                return

    def _walk(cur: Path, depth: int) -> None:
        _check_dir(cur)
        if depth >= max_depth:
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.is_dir():
                _walk(entry, depth + 1)

    _walk(root, 0)
    if not hits:
        return None
    hits.sort(key=lambda item: (item[0], item[2].tokens_seen_total, str(item[1])), reverse=True)
    _, best_dir, best_state = hits[0]
    return best_dir, best_state


def check_english_stop(
    baseline_bpc: float,
    current_bpc: float,
    max_worse_pct: float = 5.0,
) -> dict[str, Any]:
    """Return stop decision if English bits per character got more than `max_worse_pct`% worse."""
    if baseline_bpc <= 0:
        raise ValueError(f"baseline_bpc must be > 0, got {baseline_bpc}")
    if current_bpc < 0:
        raise ValueError(f"current_bpc must be >= 0, got {current_bpc}")
    delta = current_bpc - baseline_bpc
    pct_change = 100.0 * delta / baseline_bpc
    return {
        "baseline_bpc": baseline_bpc,
        "current_bpc": current_bpc,
        "delta_bpc": delta,
        "pct_change": pct_change,
        "max_worse_pct": max_worse_pct,
        "stop": pct_change > (max_worse_pct + 1e-12),
    }


def cosine_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by cosine decay down to `base_lr * min_lr_ratio`."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    warmup = max(0, min(warmup_steps, total_steps))
    min_lr = base_lr * min_lr_ratio
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if step >= total_steps - 1:
        return min_lr
    denom = max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def select_lora_targets(model: Any) -> tuple[list[str], list[str], list[str]]:
    """Find all attention and MLP `torch.nn.Linear` projections on a causal LM.

    Excludes embeddings, `lm_head`, norms, rotary modules, routers, and vision/audio towers.
    Returns `(sorted_unique_leaf_names, matched_full_paths, skipped_paths)`.
    """
    import torch

    matched_paths: list[str] = []
    leaf_names: set[str] = set()
    skipped_paths: list[str] = []

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        parts = name.split(".")
        lower_parts = [p.lower() for p in parts]
        if any(bad in p for p in lower_parts for bad in _EXCLUDED_MODULE_PARTS):
            skipped_paths.append(name)
            continue
        if any(block in lower_parts for block in _INCLUDED_BLOCK_PARTS):
            matched_paths.append(name)
            leaf_names.add(parts[-1])
        else:
            skipped_paths.append(name)

    return sorted(leaf_names), matched_paths, skipped_paths


def freeze_embeddings_and_check(model: Any) -> dict[str, Any]:
    """Ensure input embeddings and `lm_head` stay frozen and summarize parameter counts."""
    emb_modules = [
        ("input_embeddings", model.get_input_embeddings()),
        ("output_embeddings", model.get_output_embeddings()),
    ]
    frozen_ptrs: set[int] = set()
    emb_params = 0
    for label, mod in emb_modules:
        if mod is None:
            continue
        for param in mod.parameters():
            param.requires_grad_(False)
            if param.data_ptr() not in frozen_ptrs:
                frozen_ptrs.add(param.data_ptr())
                emb_params += param.numel()

    total = 0
    trainable = 0
    lora_trainable = 0
    other_trainable = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
            if "lora_" in name:
                lora_trainable += n
            else:
                other_trainable += n

    if other_trainable != 0:
        raise RuntimeError(f"Expected only LoRA parameters trainable, found {other_trainable} other trainable params")

    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": (100.0 * trainable / total) if total else 0.0,
        "lora_trainable_params": lora_trainable,
        "frozen_embedding_params": emb_params,
        "embeddings_frozen": all(
            (mod is None) or all(not p.requires_grad for p in mod.parameters())
            for _, mod in emb_modules
        ),
    }


def compute_bpc_for_texts(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    max_tokens: int = 512,
    stride: int | None = None,
    device: str = "cpu",
    progress_fn: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Compute corpus-level bits per character (BPC) using sliding-window causal LM loss.

    Every token after position 0 in each document is scored exactly once, so long documents
    are not biased by silent truncation. Documents producing fewer than 2 tokens are skipped.
    """
    import torch
    import torch.nn.functional as F

    if max_tokens < 2:
        raise ValueError(f"max_tokens must be >= 2, got {max_tokens}")
    step = stride if stride is not None else max(1, max_tokens // 2)
    if step < 1 or step >= max_tokens:
        raise ValueError(f"stride must be in [1, max_tokens), got {step}")

    total_nll_nats = 0.0
    total_chars = 0
    total_scored_tokens = 0
    docs_scored = 0
    docs_skipped_short = 0
    windowed_docs = 0

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            n_texts = len(texts)
            for idx, raw in enumerate(texts):
                if not isinstance(raw, str) or not raw:
                    docs_skipped_short += 1
                    continue
                ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
                if len(ids) < 2:
                    docs_skipped_short += 1
                    continue
                if len(ids) <= max_tokens:
                    x = torch.tensor([ids], dtype=torch.long, device=device)
                    logits = model(input_ids=x, use_cache=False).logits
                    shift_logits = logits[:, :-1, :].float()
                    shift_labels = x[:, 1:]
                    nll = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.size(-1)),
                        shift_labels.reshape(-1),
                        reduction="sum",
                    )
                    total_nll_nats += float(nll.item())
                    total_scored_tokens += len(ids) - 1
                else:
                    windowed_docs += 1
                    seq_len = len(ids)
                    prev_end = 0
                    for begin in range(0, seq_len, step):
                        end = min(begin + max_tokens, seq_len)
                        target_len = end - prev_end
                        chunk = ids[begin:end]
                        if len(chunk) < 2:
                            break
                        x = torch.tensor([chunk], dtype=torch.long, device=device)
                        logits = model(input_ids=x, use_cache=False).logits
                        shift_logits = logits[:, :-1, :].float()
                        shift_labels = x[:, 1:].clone()
                        # Mask positions already scored in earlier windows (and pos 0 has no context).
                        mask_count = max(0, (len(chunk) - 1) - target_len)
                        if mask_count > 0:
                            shift_labels[:, :mask_count] = -100
                        nll = F.cross_entropy(
                            shift_logits.reshape(-1, shift_logits.size(-1)),
                            shift_labels.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        )
                        valid = int((shift_labels != -100).sum().item())
                        total_nll_nats += float(nll.item())
                        total_scored_tokens += valid
                        prev_end = end
                        if end == seq_len:
                            break
                total_chars += len(raw)
                docs_scored += 1
                if progress_fn and (idx + 1) % 100 == 0:
                    progress_fn(idx + 1, n_texts)
    finally:
        if was_training:
            model.train()

    if total_chars == 0 or total_scored_tokens == 0:
        raise ValueError("No valid documents with >= 2 tokens to compute BPC")

    return {
        "bpc": bits_per_char(total_nll_nats, total_chars),
        "total_nll_nats": total_nll_nats,
        "total_chars": total_chars,
        "total_scored_tokens": total_scored_tokens,
        "tokens_per_100_chars": 100.0 * total_scored_tokens / total_chars,
        "docs_scored": docs_scored,
        "docs_skipped_short": docs_skipped_short,
        "windowed_docs": windowed_docs,
    }
