"""Run all tests and write test-log.md.

Usage:
  python run_tests.py            # logic tests + live Groq categorisation tests (needs GROQ_API_KEY)
  python run_tests.py --offline  # logic tests only; Groq section marked NOT RUN
"""
import argparse
import datetime
import os

from dotenv import load_dotenv

import core

# (description, is_refund, accepted categories, note)
CASES = [
    ("Swiggy order - biryani", False, {"Food"}, "plain"),
    ("Uber ride to office", False, {"Travel"}, "plain"),
    ("Airtel postpaid bill", False, {"Bills"}, "plain"),
    ("Amazon - running shoes", False, {"Shopping"}, "plain"),
    ("Apollo Pharmacy medicines", False, {"Health"}, "plain"),
    ("PVR movie tickets", False, {"Other"}, "plain"),
    ("TNEB electricity bill", False, {"Bills"}, "plain"),
    ("IRCTC train ticket Chennai-Madurai", False, {"Travel"}, "plain"),
    ("Petrol - HP pump", False, {"Travel"}, "plain"),
    ("Cash given to friend", False, {"Other"}, "plain"),
    ("Myntra refund - returned shirt", True, {"Shopping"}, "EDGE: negative amount (refund)"),
    ("Zomato refund - wrong order", True, {"Food"}, "EDGE: negative amount (refund)"),
    ("Swiggy Instamart groceries", False, {"Food", "Shopping"}, "EDGE: fits two categories"),
    ("Amazon Pharmacy order", False, {"Health", "Shopping"}, "EDGE: fits two categories"),
    ("Cult.fit gym membership", False, {"Health", "Bills"}, "EDGE: fits two categories"),
]


def run_unit_tests():
    import tests.test_core as t

    out = []
    for name in sorted(n for n in dir(t) if n.startswith("test_")):
        try:
            getattr(t, name)()
            out.append((name, "PASS", ""))
        except Exception as exc:  # noqa: BLE001
            out.append((name, "FAIL", f"{type(exc).__name__}: {exc}"))
    return out


def run_llm(version, client):
    import llm

    items = [{"id": i, "description": d, "is_refund": r} for i, (d, r, _, _) in enumerate(CASES)]
    cats, srcs, report = llm.categorise(client, items, version)
    if report["errors"] or any(s != "AI" for s in srcs.values()):
        raise RuntimeError(f"Groq call failed or fell back to keyword rules: {report['errors']}")
    return [cats[i] for i in range(len(CASES))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    load_dotenv()

    unit = run_unit_tests()
    lines = ["# Test log", "", f"Generated: {datetime.date.today().isoformat()}", ""]
    lines += ["## A. Logic tests (pandas, validation, guards) - offline", "", "| # | Test | Result | Detail |", "|---|---|---|---|"]
    for i, (n, r, d) in enumerate(unit, 1):
        lines.append(f"| {i} | {n} | {r} | {d} |")
    lines.append(f"\n**{sum(r == 'PASS' for _, r, _ in unit)}/{len(unit)} passed.**\n")

    lines += ["## B. Categorisation tests (Groq) - prompt v1 vs v2", ""]
    key = os.getenv("GROQ_API_KEY")
    if args.offline or not key:
        lines += [
            "**STATUS: NOT RUN.** Set `GROQ_API_KEY` and run `python run_tests.py` to fill this section.",
            f"The {len(CASES)} test inputs are defined in `run_tests.py` (`CASES`), including 2 refund cases and 3 two-category cases.",
            "",
        ]
    else:
        import llm

        client = llm.make_client(key)
        res = {v: run_llm(v, client) for v in ("v1", "v2")}
        lines += [f"Model: `{llm.MODEL_NAME}` - temperature 0 - one run per prompt version.", "",
                  "| # | Input | Refund? | Accepted | v1 output | v1 | v2 output | v2 | Note |", "|---|---|---|---|---|---|---|---|---|"]
        score = {"v1": 0, "v2": 0}
        for i, (d, r, ok, note) in enumerate(CASES):
            cells = []
            for v in ("v1", "v2"):
                passed = res[v][i] in ok
                score[v] += passed
                cells += [res[v][i], "PASS" if passed else "FAIL"]
            lines.append(f"| {i+1} | {d} | {'yes' if r else 'no'} | {'/'.join(sorted(ok))} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {note} |")
        n = len(CASES)
        lines += ["", f"**v1: {score['v1']}/{n} - v2: {score['v2']}/{n}**", "", "### Improvement and re-test", "",
                  "The ONE prompt change: v2 adds tie-break rules (categorise by what was bought, refunds follow the original purchase, "
                  "recurring services are Bills) and 5 examples. Everything else is identical.", ""]
        if score["v2"] > score["v1"]:
            verdict = f"The change helped on this test set ({score['v1']} -> {score['v2']} of {n})."
        elif score["v2"] == score["v1"]:
            verdict = f"The change made no difference to the pass count ({score['v1']} of {n}); keep whichever you prefer."
        else:
            verdict = f"The change made results worse ({score['v1']} -> {score['v2']} of {n}); v1 is better on this set."
        lines += [verdict, "", f"Caveat: only {n} inputs, one run at temperature 0 - treat this as indicative, not proof."]
    with open("test-log.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote test-log.md")


if __name__ == "__main__":
    main()
