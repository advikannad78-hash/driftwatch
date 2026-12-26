"""Tests for text drift metrics: TF-IDF cosine shift, OOV rate, and length shift."""

from __future__ import annotations

from driftwatch.config import Severity
from driftwatch.metrics.text import compute_text_drift, tokenize


def test_tokenize_normalizes_and_removes_stopwords() -> None:
    toks = tokenize("The API's latency spiked to 429 errors in production!")
    assert "the" not in toks
    assert "to" not in toks
    assert "in" not in toks
    assert "latency" in toks
    assert "429" in toks


def test_identical_text_corpus_zero_drift() -> None:
    docs = [
        "Please help reset my billing password and unlock account access.",
        "Monthly invoice shows duplicate credit card charge today.",
        "Export usage metrics CSV for finance team quarterly audit.",
    ] * 10
    rep = compute_text_drift("ticket_text", docs, list(docs))

    assert rep["cosine_shift"] == 0.0
    assert rep["cosine_similarity"] == 1.0
    assert rep["oov_rate"] == 0.0
    assert rep["js_divergence"] == 0.0
    assert rep["length_ks_stat"] == 0.0
    assert rep["severity"] == Severity.OK.value


def test_shifted_text_domain_is_critical_with_oov() -> None:
    ref = [
        "I need to reset my account password and update my billing address email.",
        "My credit card invoice shows an incorrect charge for workspace subscription.",
        "Cannot download quarterly PDF receipt from the customer portal settings.",
    ] * 25
    cur = [
        (
            "GPU inference container OOM killed serving quantized llama checkpoint shards "
            "during multi-region replication."
        ),
        (
            "Webhook retry queue hit HTTP 429 throttling across autonomous vector embedding "
            "RAG pipeline workers."
        ),
        (
            "Rotate scoped MCP connector API token and inspect streaming latency spike "
            "telemetry traces."
        ),
    ] * 25

    rep = compute_text_drift("ticket_text", ref, cur)
    assert rep["severity"] == Severity.CRITICAL.value
    assert rep["cosine_shift"] > 0.85
    assert rep["oov_rate"] > 0.80
    assert rep["length_mean_shift_pct"] > 30.0
    assert len(rep["top_shifted_terms"]) > 0
    assert len(rep["top_oov_terms"]) > 0
