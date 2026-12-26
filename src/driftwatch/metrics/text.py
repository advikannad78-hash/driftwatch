"""Pure-Python text drift metrics: TF-IDF centroid cosine shift, OOV rate, length shift."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from driftwatch.config import Severity, ThresholdConfig
from driftwatch.metrics.numeric import (
    _histogram_counts,
    _mean_and_std,
    _normalize_probs,
    _quantile,
    build_quantile_edges,
    jensen_shannon_divergence,
    ks_2sample,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
        "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
        "this", "that", "these", "those", "it", "its", "as", "if", "not", "no",
        "we", "our", "you", "your", "i", "my", "me", "they", "their", "them",
        "have", "has", "had", "do", "does", "did", "can", "could", "will", "would",
    }
)


def tokenize(text: str, *, remove_stopwords: bool = True, min_len: int = 2) -> list[str]:
    """Tokenize text into normalized lowercase tokens."""
    tokens = _TOKEN_RE.findall(text.lower())
    result: list[str] = []
    for tok in tokens:
        if len(tok) < min_len:
            continue
        if remove_stopwords and tok in _STOPWORDS:
            continue
        result.append(tok)
    return result


def _tfidf_centroid(
    tokenized_docs: list[list[str]],
    idf: dict[str, float],
    vocab: set[str],
) -> dict[str, float]:
    """Compute mean L2-normalized TF-IDF vector across documents."""
    if not tokenized_docs:
        return {}
    centroid: dict[str, float] = {}
    used_docs = 0
    for tokens in tokenized_docs:
        counts = Counter(t for t in tokens if t in vocab)
        if not counts:
            continue
        total_tok = sum(counts.values())
        weights: dict[str, float] = {}
        norm_sq = 0.0
        for tok, cnt in counts.items():
            w = (cnt / total_tok) * idf.get(tok, 1.0)
            weights[tok] = w
            norm_sq += w * w
        norm = math.sqrt(norm_sq)
        if norm <= 0.0:
            continue
        used_docs += 1
        for tok, w in weights.items():
            centroid[tok] = centroid.get(tok, 0.0) + (w / norm)
    if used_docs == 0:
        return {}
    return {tok: val / used_docs for tok, val in centroid.items()}


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b.get(tok, 0.0) for tok, val in vec_a.items())
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _length_stats(lengths: list[float]) -> dict[str, float]:
    if not lengths:
        return {"mean": 0.0, "std": 0.0, "p50": 0.0, "p95": 0.0}
    s = sorted(lengths)
    mean, std = _mean_and_std(lengths)
    return {
        "mean": round(mean, 3),
        "std": round(std, 3),
        "p50": round(_quantile(s, 0.50), 3),
        "p95": round(_quantile(s, 0.95), 3),
    }


def compute_text_drift(
    feature: str,
    ref_texts: list[str],
    cur_texts: list[str],
    *,
    ref_missing_rate: float = 0.0,
    cur_missing_rate: float = 0.0,
    thresholds: ThresholdConfig | None = None,
    top_k_terms: int = 10,
) -> dict[str, Any]:
    """Compute text drift: TF-IDF centroid cosine shift, OOV rate, and length shift."""
    thr = (thresholds or ThresholdConfig()).for_feature(feature)
    ref_toks = [tokenize(t) for t in ref_texts]
    cur_toks = [tokenize(t) for t in cur_texts]

    # Build baseline IDF & vocabulary for centroid cosine shift and OOV tracking
    ref_df: Counter[str] = Counter()
    for toks in ref_toks:
        ref_df.update(set(toks))
    n_ref = max(1, len(ref_toks))
    ref_vocab = set(ref_df.keys())
    ref_idf = {tok: math.log((1.0 + n_ref) / (1.0 + df)) + 1.0 for tok, df in ref_df.items()}

    # Combined IDF strictly for surfacing emerging/vanishing shifted terms in UI
    all_docs = ref_toks + cur_toks
    comb_df: Counter[str] = Counter()
    for toks in all_docs:
        comb_df.update(set(toks))
    n_all = max(1, len(all_docs))
    comb_vocab = set(comb_df.keys())
    comb_idf = {tok: math.log((1.0 + n_all) / (1.0 + df)) + 1.0 for tok, df in comb_df.items()}

    # Centroid cosine shift over combined vocabulary so pure-OOV shifts still register near 1.0
    c_ref_comb = _tfidf_centroid(ref_toks, comb_idf, comb_vocab)
    c_cur_comb = _tfidf_centroid(cur_toks, comb_idf, comb_vocab)
    cos_sim = _cosine_similarity(c_ref_comb, c_cur_comb)
    cosine_shift = max(0.0, min(1.0, 1.0 - cos_sim))

    # Also compute shared-baseline-vocab similarity for diagnostics
    c_ref_base = _tfidf_centroid(ref_toks, ref_idf, ref_vocab)
    c_cur_base = _tfidf_centroid(cur_toks, ref_idf, ref_vocab)
    base_vocab_cos_sim = _cosine_similarity(c_ref_base, c_cur_base)

    # Identical corpus guard against floating-point epsilon
    if ref_texts == cur_texts and ref_texts:
        cosine_shift = 0.0
        cos_sim = 1.0
        base_vocab_cos_sim = 1.0

    # OOV token rate relative to baseline vocabulary
    cur_all_tokens = [tok for doc in cur_toks for tok in doc]
    oov_tokens = [tok for tok in cur_all_tokens if tok not in ref_vocab]
    oov_rate = len(oov_tokens) / len(cur_all_tokens) if cur_all_tokens else 0.0
    top_oov_terms = [
        {"term": term, "count": cnt} for term, cnt in Counter(oov_tokens).most_common(top_k_terms)
    ]

    # Top shifted terms by centroid delta
    term_deltas: list[dict[str, Any]] = []
    for tok in comb_vocab:
        r_w = c_ref_comb.get(tok, 0.0)
        c_w = c_cur_comb.get(tok, 0.0)
        delta = c_w - r_w
        if abs(delta) > 1e-6:
            term_deltas.append(
                {
                    "term": tok,
                    "ref_weight": round(r_w, 5),
                    "cur_weight": round(c_w, 5),
                    "delta": round(delta, 5),
                    "is_oov": tok not in ref_vocab,
                }
            )
    term_deltas.sort(key=lambda item: abs(float(item["delta"])), reverse=True)
    top_shifted_terms = term_deltas[:top_k_terms]

    # Length distributions (tokens & chars)
    ref_tok_lens = [float(len(toks)) for toks in ref_toks]
    cur_tok_lens = [float(len(toks)) for toks in cur_toks]
    ref_char_lens = [float(len(t)) for t in ref_texts]
    cur_char_lens = [float(len(t)) for t in cur_texts]

    length_edges = build_quantile_edges(sorted(ref_tok_lens), n_bins=min(8, thr.n_bins))
    ref_l_counts = _histogram_counts(ref_tok_lens, length_edges)
    cur_l_counts = _histogram_counts(cur_tok_lens, length_edges)
    ref_l_probs = _normalize_probs(ref_l_counts)
    cur_l_probs = _normalize_probs(cur_l_counts)
    length_js = jensen_shannon_divergence(ref_l_probs, cur_l_probs)
    length_ks, length_ks_pvalue = ks_2sample(ref_tok_lens, cur_tok_lens)

    ref_len_stats = _length_stats(ref_tok_lens)
    cur_len_stats = _length_stats(cur_tok_lens)
    mean_len_shift_pct = (
        ((cur_len_stats["mean"] - ref_len_stats["mean"]) / ref_len_stats["mean"]) * 100.0
        if ref_len_stats["mean"] > 1e-9
        else 0.0
    )

    missing_delta = cur_missing_rate - ref_missing_rate

    severity = Severity.OK
    reasons: list[str] = []

    if cosine_shift >= thr.text_cosine_critical:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"TF-IDF cosine shift {cosine_shift:.3f} >= {thr.text_cosine_critical:.2f}")
    elif cosine_shift >= thr.text_cosine_warn:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"TF-IDF cosine shift {cosine_shift:.3f} >= {thr.text_cosine_warn:.2f}")

    if oov_rate >= thr.text_oov_critical:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"OOV rate {oov_rate:.1%} >= {thr.text_oov_critical:.0%}")
    elif oov_rate >= thr.text_oov_warn:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"OOV rate {oov_rate:.1%} >= {thr.text_oov_warn:.0%}")

    if length_js >= thr.text_length_js_critical:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"Length JS {length_js:.3f} >= {thr.text_length_js_critical:.2f}")
    elif length_js >= thr.text_length_js_warn:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"Length JS {length_js:.3f} >= {thr.text_length_js_warn:.2f}")

    abs_miss = abs(missing_delta)
    if abs_miss >= thr.missing_delta_critical:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"Missing delta {missing_delta:+.1%}")
    elif abs_miss >= thr.missing_delta_warn:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"Missing delta {missing_delta:+.1%}")

    histogram = [
        {
            "label": f"{length_edges[i]:.0f}-{length_edges[i + 1]:.0f} tok",
            "lo": round(length_edges[i], 2),
            "hi": round(length_edges[i + 1], 2),
            "ref_pct": round(ref_l_probs[i], 6),
            "cur_pct": round(cur_l_probs[i], 6),
        }
        for i in range(len(ref_l_probs))
    ]

    return {
        "feature": feature,
        "type": "text",
        "severity": severity.value,
        "reasons": reasons,
        "cosine_shift": round(cosine_shift, 6),
        "cosine_similarity": round(cos_sim, 6),
        "base_vocab_cosine_similarity": round(base_vocab_cos_sim, 6),
        "oov_rate": round(oov_rate, 6),
        "oov_shift": round(oov_rate, 6),  # Baseline self-OOV is 0.0
        "oov_term_count": len(set(oov_tokens)),
        "ref_vocab_size": len(ref_vocab),
        "top_oov_terms": top_oov_terms,
        "top_shifted_terms": top_shifted_terms,
        "js_divergence": round(length_js, 6),
        "length_ks_stat": round(length_ks, 6),
        "length_ks_pvalue": round(length_ks_pvalue, 8),
        "length_mean_shift_pct": round(mean_len_shift_pct, 3),
        "ref_token_len": ref_len_stats,
        "cur_token_len": cur_len_stats,
        "ref_char_len": _length_stats(ref_char_lens),
        "cur_char_len": _length_stats(cur_char_lens),
        "primary_score": round(cosine_shift, 6),
        "primary_metric": "CosShift",
        "missing_ref": round(ref_missing_rate, 6),
        "missing_cur": round(cur_missing_rate, 6),
        "missing_delta": round(missing_delta, 6),
        "histogram": histogram,
    }
