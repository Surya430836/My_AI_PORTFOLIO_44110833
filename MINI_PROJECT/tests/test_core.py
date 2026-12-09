"""Offline tests for the pandas logic and guards (no API calls)."""
import io
from pathlib import Path

import pandas as pd

import core

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "monthly_expenses.csv"


def _csv(text: str):
    return io.StringIO(text)


def _expect_error(fn):
    try:
        fn()
    except core.DataError:
        return
    raise AssertionError("expected DataError")


def test_empty_file_gives_clear_error():
    _expect_error(lambda: core.load_csv(_csv("")))


def test_header_only_file_gives_clear_error():
    _expect_error(lambda: core.load_csv(_csv("date,description,amount,payment_mode,category\n")))


def test_missing_required_column_gives_clear_error():
    try:
        core.load_csv(_csv("date,description,payment_mode\n2026-11-01,Swiggy,UPI\n"))
    except core.DataError as e:
        assert "amount" in str(e)
        return
    raise AssertionError("expected DataError")


def test_bad_rows_are_skipped_with_note():
    df, notes = core.load_csv(_csv("date,description,amount,payment_mode,category\n2026-11-01,Tea,20,Cash,\nnot-a-date,Bad,abc,UPI,\n"))
    assert len(df) == 1 and any("Skipped 1" in n for n in notes)


def test_category_column_optional():
    df, notes = core.load_csv(_csv("date,description,amount,payment_mode\n2026-11-01,Tea,20,Cash\n"))
    assert (df["category"] == "").all() and notes


def test_sample_csv_meets_dataset_requirements():
    df, _ = core.load_csv(SAMPLE)
    assert len(df) >= 60
    assert (df["category"] == "").any() and (df["category"] != "").any()
    assert (df["amount"] < 0).any()  # refund edge case present


def test_refund_reduces_total_and_is_reported():
    df = pd.DataFrame({"amount": [1000.0, -300.0], "category": ["Shopping", "Shopping"]})
    s = core.spend_summary(df, 2000)
    assert s["total_spend"] == 700 and s["refunds_total"] == 300 and not s["over_budget"]


def test_category_totals_add_up_to_total_spend():
    df, _ = core.load_csv(SAMPLE)
    df["category"] = df["description"].map(core.keyword_category)
    assert round(core.category_totals(df).sum(), 2) == round(df["amount"].sum(), 2)


def test_budget_gap_over_and_under():
    df = pd.DataFrame({"amount": [600.0, 500.0], "category": ["Food", "Other"]})
    assert core.spend_summary(df, 1000) == {**core.spend_summary(df, 1000), "gap": -100.0, "over_budget": True}
    assert core.spend_summary(df, 1500)["gap"] == 400.0


def test_prompt_payload_has_no_amounts_dates_or_modes():
    df, _ = core.load_csv(SAMPLE)
    items, row_item = core.build_categorise_items(df)
    assert items and all(set(i) == {"id", "description", "is_refund"} for i in items)
    assert len(items) < (df["category"] == "").sum() + 1  # unique descriptions only
    assert any(i["is_refund"] for i in items)


def test_sensitive_data_is_masked():
    masked = core.mask_sensitive("Paid ravi@oksbi acct 123456789012 for rent")
    assert "ravi@oksbi" not in masked and "123456789012" not in masked


def test_parse_valid_and_invalid_category_labels():
    ok, missing, invalid = core.parse_categorise_response('```json\n{"items":[{"id":0,"category":"food"},{"id":1,"category":"Gadgets"}]}\n```', {0, 1, 2})
    assert ok == {0: "Food"} and missing == [1, 2] and invalid == 1


def test_parse_garbage_raises_ai_output_error():
    try:
        core.parse_categorise_response("sorry, I cannot help", {0})
    except core.AIOutputError:
        return
    raise AssertionError("expected AIOutputError")


def test_ai_invented_numbers_are_detected():
    allowed = core.allowed_numbers({"total_spend": 41250.5, "category_totals": [{"total": 9000.0, "share_pct": 21.8}]})
    assert core.unsupported_numbers("You spent 41,250.50 and Food was 9000.", allowed) == []
    assert core.unsupported_numbers("You could save 5,000 a month.", allowed) == ["5,000"]


def test_summary_is_limited_to_120_words():
    assert len(core.limit_words("word " * 300, 120).split()) <= 120


def test_keyword_fallback_handles_two_category_descriptions():
    assert core.keyword_category("Amazon Pharmacy order") == "Health"
    assert core.keyword_category("Uber Eats dinner") == "Food"
    assert core.keyword_category("PVR movie tickets") == "Other"


def test_fallback_advice_is_valid_and_short():
    df, _ = core.load_csv(SAMPLE)
    df["category"] = df["description"].map(core.keyword_category)
    adv = core.fallback_advice(df, 35000)
    assert len(adv["saving_opportunities"]) == 3 and len(adv["summary"].split()) <= 120
