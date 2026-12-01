"""Fine calculator, reference parsing and article lookup (real corpus, no model needed)."""
import pytest

from src.tools import calculate_fine, call_tool, lookup_article, normalize_ref


@pytest.mark.parametrize(
    "turnover, infringement, size, expected, basis",
    [
        # Art. 99(3): EUR 35M or 7 %, whichever is higher
        (200e6, "prohibited_practice", "large", 35_000_000, ["Article 99(3)"]),
        (1e9, "prohibited_practice", "large", 70_000_000, ["Article 99(3)"]),
        # Art. 99(6): SMEs and start-ups get the lower amount
        (200e6, "prohibited_practice", "sme", 14_000_000, ["Article 99(3)", "Article 99(6)"]),
        (2e9, "prohibited_practice", "sme", 35_000_000, ["Article 99(3)", "Article 99(6)"]),
        # Art. 99(4) and (5)
        (100e6, "operator_obligations", "large", 15_000_000, ["Article 99(4)"]),
        (100e6, "misleading_info", "large", 7_500_000, ["Article 99(5)"]),
        # Art. 99(6a) (Omnibus): SMCs get the lower amount for (4) and (5) only
        (100e6, "operator_obligations", "smc", 3_000_000, ["Article 99(4)", "Article 99(6a)"]),
        (100e6, "misleading_info", "smc", 1_000_000, ["Article 99(5)", "Article 99(6a)"]),
        (100e6, "prohibited_practice", "smc", 35_000_000, ["Article 99(3)"]),
        # Art. 101: GPAI providers, no SME reduction
        (2e9, "gpai", "large", 60_000_000, ["Article 101(1)"]),
        (2e9, "gpai", "sme", 60_000_000, ["Article 101(1)"]),
    ],
)
def test_fine_amounts(turnover, infringement, size, expected, basis):
    r = calculate_fine(turnover, infringement, size)
    assert r.max_fine_eur == pytest.approx(expected)
    assert r.legal_basis == basis


def test_fine_without_turnover():
    assert calculate_fine(None, "prohibited_practice", "large").max_fine_eur is None  # needs the 7 %
    assert calculate_fine(None, "operator_obligations", "sme").max_fine_eur == 15_000_000  # capped


def test_fine_rejects_bad_input():
    with pytest.raises(ValueError):
        calculate_fine(1e6, "murder")
    with pytest.raises(ValueError):
        calculate_fine(-1)


def test_fine_tool_returns_citable_article_and_uncitable_result():
    out = call_tool("calculate_fine", {"turnover_eur": 200e6})
    ids = [c.doc_id for c in out.chunks]
    assert out.ok and ids[0] == "TOOL-FineCalculator" and "AIA-Art99" in ids
    assert "35 000 000" in out.chunks[0].text


def test_fine_tool_reports_errors_instead_of_raising():
    out = call_tool("calculate_fine", {"turnover_eur": "lots"})
    assert not out.ok and out.error


@pytest.mark.parametrize(
    "ref, doc_id",
    [
        ("Article 99(3)", "AIA-Art99"),
        ("Art. 50", "AIA-Art50"),
        ("Annex III", "AIA-AnnexIII"),
        ("GDPR Article 22", "GDPR-Art22"),
        ("recital 47", "AIA-Rec47"),
        ("AIA-Art6", "AIA-Art6"),
        ("original 2024 Article 113", "AIA2024-Art113"),
        ("hello", None),
    ],
)
def test_normalize_ref(ref, doc_id):
    assert normalize_ref(ref) == doc_id


def test_lookup_article_reads_consolidated_corpus():
    r = lookup_article("Article 99")
    assert r.found and r.version == "consolidated"
    assert "EUR 35 000 000" in r.text and "6a." in r.text  # Omnibus SMC paragraph is there


def test_lookup_unknown_article():
    out = call_tool("lookup_article", {"ref": "Article 999"})
    assert not out.ok and "not in the corpus" in out.error


def test_unknown_tool():
    assert not call_tool("delete_everything", {}).ok
