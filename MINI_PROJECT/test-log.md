# Test log

Generated: 2026-12-09

## A. Logic tests (pandas, validation, guards) - offline

| # | Test | Result | Detail |
|---|---|---|---|
| 1 | test_ai_invented_numbers_are_detected | PASS |  |
| 2 | test_bad_rows_are_skipped_with_note | PASS |  |
| 3 | test_budget_gap_over_and_under | PASS |  |
| 4 | test_category_column_optional | PASS |  |
| 5 | test_category_totals_add_up_to_total_spend | PASS |  |
| 6 | test_empty_file_gives_clear_error | PASS |  |
| 7 | test_fallback_advice_is_valid_and_short | PASS |  |
| 8 | test_header_only_file_gives_clear_error | PASS |  |
| 9 | test_keyword_fallback_handles_two_category_descriptions | PASS |  |
| 10 | test_missing_required_column_gives_clear_error | PASS |  |
| 11 | test_parse_garbage_raises_ai_output_error | PASS |  |
| 12 | test_parse_valid_and_invalid_category_labels | PASS |  |
| 13 | test_prompt_payload_has_no_amounts_dates_or_modes | PASS |  |
| 14 | test_refund_reduces_total_and_is_reported | PASS |  |
| 15 | test_sample_csv_meets_dataset_requirements | PASS |  |
| 16 | test_sensitive_data_is_masked | PASS |  |
| 17 | test_summary_is_limited_to_120_words | PASS |  |

**17/17 passed.**

## B. Categorisation tests (Groq) - prompt v1 vs v2

**STATUS: NOT RUN.** Set `GROQ_API_KEY` and run `python run_tests.py` to fill this section.
The 15 test inputs are defined in `run_tests.py` (`CASES`), including 2 refund cases and 3 two-category cases.

