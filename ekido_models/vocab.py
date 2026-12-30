"""In-place BPE vocabulary expansion and embedding initialization for Hindi and Hinglish.

Follows:
- arXiv 2610.15373: in-place Indic tokenizer expansion by continued BPE; new embedding
  rows initialized from the mean of the rows of their constituent old tokens.
- arXiv 2607.15232: two-stage adaptation (embeddings and lm_head first, then LoRA plus
  the new embedding rows while existing rows stay frozen).
- arXiv 2406.14670: notes that quality dips at first after tokenizer expansion and
  recovers after roughly 200M target tokens, so small runs should keep modest expectations.

All functions in this module are pure standard-library at import time so CI without
torch/transformers/tokenizers can still import it safely.
"""
from __future__ import annotations

import heapq
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

SENT_SPLIT_RE = re.compile(r"[.!?।॥]+\s+|\n+")


@dataclass
class ExpandResult:
    """Result of expanding a BPE tokenizer in place."""

    tokenizer: object
    new_tokens: list[tuple[str, int]]
    piece_ids: dict[int, list[int]]
    old_vocab_size: int
    new_vocab_size: int
    merges_added: list[tuple[str, str]]
    stats: dict


def _encode_word_pieces(
    backend,
    texts: Iterable[str],
    added_ids: set[int],
    batch_size: int = 256,
) -> tuple[Counter[tuple[str, ...]], int]:
    """Count token-tuple frequencies inside each pre-tokenized word using the frozen base tokenizer.

    Grouping by `enc.word_ids` guarantees every candidate merge stays strictly within a single
    pre-tokenizer piece, so every added merge is reachable at inference time without changing
    the base pre-tokenizer regex or normalizer.

    Note: Qwen2.5's regex splits Devanagari on Unicode marks (\\p{M}, matras/halants). Keeping
    the regex unchanged preserves exact tokenization of old texts and llama.cpp compatibility.
    """
    word_counts: Counter[tuple[str, ...]] = Counter()
    total_words = 0
    buf: list[str] = []

    def flush(chunk: list[str]) -> None:
        nonlocal total_words
        encodings = backend.encode_batch(chunk, add_special_tokens=False)
        for enc in encodings:
            tokens = enc.tokens
            ids = enc.ids
            word_ids = enc.word_ids
            cur_wid = None
            cur_tokens: list[str] = []
            for tok, tid, wid in zip(tokens, ids, word_ids):
                if wid is None or tid in added_ids:
                    if cur_tokens:
                        if len(cur_tokens) >= 2:
                            word_counts[tuple(cur_tokens)] += 1
                        total_words += 1
                        cur_tokens = []
                    cur_wid = None
                    continue
                if wid != cur_wid:
                    if cur_tokens:
                        if len(cur_tokens) >= 2:
                            word_counts[tuple(cur_tokens)] += 1
                        total_words += 1
                    cur_tokens = [tok]
                    cur_wid = wid
                else:
                    cur_tokens.append(tok)
            if cur_tokens:
                if len(cur_tokens) >= 2:
                    word_counts[tuple(cur_tokens)] += 1
                total_words += 1

    for text in texts:
        if not text:
            continue
        buf.append(text)
        if len(buf) >= batch_size:
            flush(buf)
            buf = []
    if buf:
        flush(buf)
    return word_counts, total_words


def _merge_pair_in_seq(seq: list[str], left: str, right: str, merged: str) -> tuple[list[str], int]:
    """Replace all non-overlapping occurrences of (left, right) with merged (left-to-right)."""
    out: list[str] = []
    i = 0
    n = len(seq)
    count = 0
    while i < n:
        if i + 1 < n and seq[i] == left and seq[i + 1] == right:
            out.append(merged)
            count += 1
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out, count


def continued_bpe_merges(
    tokenizer,
    texts: Iterable[str],
    num_new_tokens: int,
    min_frequency: int = 2,
) -> tuple[list[tuple[str, int]], list[tuple[str, str]], dict[int, list[int]], dict]:
    """Learn up to `num_new_tokens` continued BPE merges without changing any existing token id.

    Uses a lazy max-heap plus inverted pair index so training on millions of characters runs in
    seconds in pure Python. Follows arXiv 2610.15373 and arXiv 2607.15232.
    """
    if num_new_tokens < 0:
        raise ValueError("num_new_tokens must be >= 0")
    if min_frequency < 1:
        raise ValueError("min_frequency must be >= 1")

    backend = tokenizer.backend_tokenizer
    tok_json = json.loads(backend.to_str())
    model_cfg = tok_json.get("model", {})
    if model_cfg.get("type") != "BPE":
        raise ValueError(f"Expected a BPE tokenizer, got {model_cfg.get('type')!r}")

    old_vocab: dict[str, int] = dict(model_cfg["vocab"])
    added_tokens = list(tok_json.get("added_tokens", []))
    added_ids = {int(t["id"]) for t in added_tokens}
    all_old_ids = list(old_vocab.values()) + list(added_ids)
    if not all_old_ids:
        raise ValueError("Base tokenizer vocabulary is empty")
    first_new_id = max(all_old_ids) + 1

    if num_new_tokens == 0:
        return [], [], {}, {
            "requested_new_tokens": 0,
            "added_new_tokens": 0,
            "min_frequency": min_frequency,
            "old_vocab_size": first_new_id,
            "new_vocab_size": first_new_id,
            "corpus_words": 0,
            "unique_split_words": 0,
            "merges_added": 0,
        }

    word_counts, total_words = _encode_word_pieces(backend, texts, added_ids)
    seqs: list[list[str]] = [list(w) for w in word_counts.keys()]
    freqs: list[int] = list(word_counts.values())

    # Count initial adjacent pairs and track which words contain each pair.
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)
    for wid, seq in enumerate(seqs):
        f = freqs[wid]
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i + 1])
            pair_counts[pair] += f
            pair_to_words[pair].add(wid)

    # Known token strings (base vocab + added token strings + newly added merges).
    known_tokens: set[str] = set(old_vocab.keys()) | {t["content"] for t in added_tokens}
    # For each token string, store the exact sequence of OLD token ids that compose it.
    token_pieces: dict[str, list[int]] = {tok: [tid] for tok, tid in old_vocab.items()}

    # Min-heap on (-freq, left, right) for deterministic tie-breaking.
    heap: list[tuple[int, str, str]] = [
        (-cnt, pair[0], pair[1]) for pair, cnt in pair_counts.items() if cnt >= min_frequency
    ]
    heapq.heapify(heap)

    new_tokens: list[tuple[str, int]] = []
    merges_added: list[tuple[str, str]] = []
    piece_ids: dict[int, list[int]] = {}
    next_id = first_new_id

    while len(new_tokens) < num_new_tokens and heap:
        neg_cnt, left, right = heapq.heappop(heap)
        pair = (left, right)
        cur_cnt = pair_counts.get(pair, 0)
        if cur_cnt < min_frequency or -neg_cnt != cur_cnt:
            continue
        merged = left + right
        if merged in known_tokens:
            # Never shadow or collide with an existing token string.
            pair_counts[pair] = 0
            pair_to_words.pop(pair, None)
            continue

        # Record the new token and merge rule.
        new_id = next_id
        next_id += 1
        known_tokens.add(merged)
        new_tokens.append((merged, new_id))
        merges_added.append(pair)
        pieces = token_pieces[left] + token_pieces[right]
        token_pieces[merged] = pieces
        piece_ids[new_id] = pieces

        # Update counts incrementally across words that contain this pair.
        affected_wids = list(pair_to_words.pop(pair, ()))
        pair_counts[pair] = 0
        dirty_pairs: set[tuple[str, str]] = set()
        for wid in affected_wids:
            seq = seqs[wid]
            f = freqs[wid]
            if len(seq) < 2:
                continue
            new_seq, replaced = _merge_pair_in_seq(seq, left, right, merged)
            if replaced == 0:
                continue
            # Decrement old pairs in this word.
            for i in range(len(seq) - 1):
                p_old = (seq[i], seq[i + 1])
                pair_counts[p_old] -= f
                if pair_counts[p_old] <= 0:
                    pair_counts.pop(p_old, None)
                s = pair_to_words.get(p_old)
                if s is not None:
                    s.discard(wid)
                    if not s:
                        pair_to_words.pop(p_old, None)
                dirty_pairs.add(p_old)
            # Increment new pairs in this word.
            seqs[wid] = new_seq
            for i in range(len(new_seq) - 1):
                p_new = (new_seq[i], new_seq[i + 1])
                pair_counts[p_new] += f
                pair_to_words[p_new].add(wid)
                dirty_pairs.add(p_new)

        for p_dirty in dirty_pairs:
            cnt = pair_counts.get(p_dirty, 0)
            if cnt >= min_frequency:
                heapq.heappush(heap, (-cnt, p_dirty[0], p_dirty[1]))

    stats = {
        "requested_new_tokens": num_new_tokens,
        "added_new_tokens": len(new_tokens),
        "min_frequency": min_frequency,
        "old_vocab_size": first_new_id,
        "new_vocab_size": next_id,
        "corpus_words": total_words,
        "unique_split_words": len(word_counts),
        "merges_added": len(merges_added),
    }
    return new_tokens, merges_added, piece_ids, stats


def _format_merge(pair: tuple[str, str], use_list_format: bool):
    return [pair[0], pair[1]] if use_list_format else f"{pair[0]} {pair[1]}"


def expand_tokenizer(
    tokenizer,
    texts: Iterable[str],
    num_new_tokens: int,
    min_frequency: int = 2,
) -> ExpandResult:
    """Return a new fast tokenizer with up to `num_new_tokens` added by continued BPE.

    Every existing token id, added/special token, merge rank, normalizer, pre-tokenizer,
    and decoder stays unchanged. New tokens receive contiguous ids starting at
    `max(existing_ids) + 1` (arXiv 2610.15373, arXiv 2607.15232).
    """
    from tokenizers import Tokenizer as RustTokenizer
    from transformers import PreTrainedTokenizerFast

    backend = tokenizer.backend_tokenizer
    tok_json = json.loads(backend.to_str())
    new_tokens, merges_added, piece_ids, stats = continued_bpe_merges(
        tokenizer, texts, num_new_tokens, min_frequency=min_frequency
    )

    old_merges = tok_json["model"]["merges"]
    # tokenizers 0.23.x stores merges as [left, right] lists; older files use "left right" strings.
    use_list_format = bool(old_merges) and isinstance(old_merges[0], list)
    for tok_str, tok_id in new_tokens:
        tok_json["model"]["vocab"][tok_str] = tok_id
    for pair in merges_added:
        old_merges.append(_format_merge(pair, use_list_format))

    new_backend = RustTokenizer.from_str(json.dumps(tok_json, ensure_ascii=False))
    special_kwargs = {}
    for attr in ("bos_token", "eos_token", "unk_token", "pad_token", "sep_token", "cls_token", "mask_token"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            special_kwargs[attr] = val
    if getattr(tokenizer, "chat_template", None) is not None:
        special_kwargs["chat_template"] = tokenizer.chat_template
    if getattr(tokenizer, "model_max_length", None) is not None:
        special_kwargs["model_max_length"] = tokenizer.model_max_length
    if getattr(tokenizer, "padding_side", None) is not None:
        special_kwargs["padding_side"] = tokenizer.padding_side
    if getattr(tokenizer, "truncation_side", None) is not None:
        special_kwargs["truncation_side"] = tokenizer.truncation_side

    new_tok = PreTrainedTokenizerFast(tokenizer_object=new_backend, **special_kwargs)
    return ExpandResult(
        tokenizer=new_tok,
        new_tokens=new_tokens,
        piece_ids=piece_ids,
        old_vocab_size=stats["old_vocab_size"],
        new_vocab_size=stats["new_vocab_size"],
        merges_added=merges_added,
        stats=stats,
    )


def resize_and_init_embeddings(model, expand_result: ExpandResult) -> dict:
    """Resize model embeddings and lm_head and initialize each new row as the mean of its pieces.

    Existing rows `0 .. old_vocab_size - 1` stay bit-for-bit unchanged. Handles both tied
    and untied `lm_head` weights (arXiv 2610.15373).
    """
    import torch

    in_emb = model.get_input_embeddings()
    out_emb = model.get_output_embeddings()
    if in_emb is None or out_emb is None:
        raise ValueError("Model must have both input embeddings and output lm_head")

    old_num_embeddings = int(in_emb.num_embeddings)
    new_num_embeddings = max(old_num_embeddings, int(expand_result.new_vocab_size))
    tied = bool(in_emb.weight.data_ptr() == out_emb.weight.data_ptr())

    # Snapshot original weights for mean initialization and exact preservation.
    old_in_weight = in_emb.weight.detach().clone()
    old_out_weight = None if tied else out_emb.weight.detach().clone()
    old_out_bias = None
    if not tied and getattr(out_emb, "bias", None) is not None:
        old_out_bias = out_emb.bias.detach().clone()

    if new_num_embeddings != old_num_embeddings:
        # Disable HF's multivariate-normal init: we fill every new row with the mean of its pieces.
        model.resize_token_embeddings(new_num_embeddings, mean_resizing=False)
        if tied:
            model.tie_weights()
        in_emb = model.get_input_embeddings()
        out_emb = model.get_output_embeddings()
    model.config.vocab_size = new_num_embeddings

    with torch.no_grad():
        # Restore every existing row exactly (guards against any resize re-init side effects).
        in_emb.weight[:old_num_embeddings].copy_(old_in_weight)
        if not tied:
            out_emb.weight[:old_num_embeddings].copy_(old_out_weight)
            if old_out_bias is not None and getattr(out_emb, "bias", None) is not None:
                out_emb.bias[:old_num_embeddings].copy_(old_out_bias)
                if new_num_embeddings > old_num_embeddings:
                    out_emb.bias[old_num_embeddings:].zero_()

        # Initialize each new token row as the float32 mean of its base piece rows (arXiv 2610.15373).
        in_fp32 = old_in_weight.float()
        out_fp32 = None if tied else old_out_weight.float()
        for _, new_id in expand_result.new_tokens:
            pieces = expand_result.piece_ids[new_id]
            if not pieces or any(pid < 0 or pid >= expand_result.old_vocab_size for pid in pieces):
                raise ValueError(f"Invalid piece ids for new token {new_id}: {pieces}")
            idx = torch.tensor(pieces, dtype=torch.long, device=old_in_weight.device)
            in_mean = in_fp32.index_select(0, idx).mean(dim=0)
            in_emb.weight[new_id].copy_(in_mean.to(in_emb.weight.dtype))
            if not tied:
                out_mean = out_fp32.index_select(0, idx).mean(dim=0)
                out_emb.weight[new_id].copy_(out_mean.to(out_emb.weight.dtype))

    return {
        "old_num_embeddings": old_num_embeddings,
        "new_num_embeddings": new_num_embeddings,
        "old_vocab_size": expand_result.old_vocab_size,
        "initialized_rows": len(expand_result.new_tokens),
        "tied": tied,
        "still_tied": bool(model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()),
    }


def install_new_row_grad_mask(model, old_vocab_size: int) -> list:
    """Register backward hooks that zero gradients on rows `< old_vocab_size`.

    Used in Stage 2 (arXiv 2607.15232) so only newly added embedding/lm_head rows update
    alongside LoRA while existing token rows stay frozen (requires weight_decay=0.0 on
    those parameters).
    """
    seen_ptrs: set[int] = set()
    handles = []

    for layer in (model.get_input_embeddings(), model.get_output_embeddings()):
        if layer is None or not hasattr(layer, "weight"):
            continue
        weight = layer.weight
        if weight.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(weight.data_ptr())
        if weight.size(0) <= old_vocab_size:
            continue
        weight.requires_grad_(True)

        def _make_hook(cutoff: int):
            def _mask(grad):
                if grad is None:
                    return None
                masked = grad.clone()
                masked[:cutoff].zero_()
                return masked
            return _mask

        handles.append(weight.register_hook(_make_hook(old_vocab_size)))

    return handles


def tokens_per_100_chars(tokenizer, texts: Sequence[str]) -> float:
    """Average token count per 100 Unicode characters (excluding special tokens)."""
    total_chars = sum(len(t) for t in texts)
    if total_chars == 0:
        raise ValueError("Cannot compute tokens_per_100_chars on empty texts")
    total_tokens = sum(len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts)
    return 100.0 * total_tokens / total_chars


def classify_script(text: str) -> str:
    """Classify text as 'latin', 'devanagari', or 'other' by majority letter script."""
    deva = 0
    latin = 0
    for ch in text:
        if unicodedata.category(ch)[0] != "L":
            continue
        if "\u0900" <= ch <= "\u097f":
            deva += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("\u00c0" <= ch <= "\u024f"):
            latin += 1
    if latin == 0 and deva == 0:
        return "other"
    if latin >= deva:
        return "latin"
    return "devanagari"


def split_by_script(texts: Iterable[str]) -> dict[str, list[str]]:
    """Split sentences into mostly Latin-letter, mostly Devanagari, and other buckets."""
    buckets: dict[str, list[str]] = {"latin": [], "devanagari": [], "other": []}
    for text in texts:
        buckets[classify_script(text)].append(text)
    return buckets


def bits_per_char(total_nll_nats: float, total_chars: int) -> float:
    """Convert summed negative log-likelihood (in nats) to bits per character (BPC).

    Reporting per character makes models with different tokenizers directly comparable.
    """
    if total_chars <= 0:
        raise ValueError("total_chars must be > 0")
    return (float(total_nll_nats) / math.log(2.0)) / float(total_chars)


def chunk_texts(texts: Iterable[str], max_chars: int = 480, min_chars: int = 40) -> list[str]:
    """Split texts at sentence boundaries into bounded-length chunks for fair cross-arm training."""
    chunks: list[str] = []
    for raw in texts:
        text = raw.strip()
        if len(text) < min_chars:
            continue
        pos = 0
        length = len(text)
        while pos < length:
            if length - pos <= max_chars:
                piece = text[pos:].strip()
                if len(piece) >= min_chars:
                    chunks.append(piece)
                break
            end = pos + max_chars
            window = text[pos:end]
            cut = -1
            for match in SENT_SPLIT_RE.finditer(window):
                if match.end() >= max_chars // 2:
                    cut = pos + match.end()
            if cut == -1:
                ws = window.rfind(" ")
                cut = pos + ws + 1 if ws >= max_chars // 2 else end
            piece = text[pos:cut].strip()
            if len(piece) >= min_chars:
                chunks.append(piece)
            pos = cut
    return chunks
