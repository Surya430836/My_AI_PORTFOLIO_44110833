"""Pure data logic: validation, pandas totals, parsing and guards.

Rule from the assignment: totals, counts and the budget gap are ALWAYS computed
here with pandas. The LLM only assigns categories and writes advice.
"""
from __future__ import annotations

import json
import re

import pandas as pd

CATEGORIES = ["Food", "Travel", "Bills", "Shopping", "Health", "Other"]
REQUIRED_COLUMNS = ["date", "description", "amount", "payment_mode"]
OUTPUT_COLUMNS = ["date", "description", "amount", "payment_mode", "category"]
_PAYMENT = {"UPI": "UPI", "CARD": "Card", "CASH": "Cash"}


class DataError(ValueError):
    """The uploaded file is unusable (shown to the user as-is)."""


class AIOutputError(ValueError):
    """The model returned something we cannot trust or parse."""


# --------------------------------------------------------------------------- privacy
_UPI_RE = re.compile(r"\b[\w.\-]{2,}@[A-Za-z][\w.\-]{1,}\b")
_LONG_NUM_RE = re.compile(r"\b\d{9,}\b")


def contains_sensitive(text: str) -> bool:
    return bool(_UPI_RE.search(text) or _LONG_NUM_RE.search(text))


def mask_sensitive(text: str) -> str:
    """Mask UPI-ID-like strings and long digit runs (account numbers) before any prompt."""
    return _LONG_NUM_RE.sub("[NUMBER]", _UPI_RE.sub("[UPI-ID]", text))


# --------------------------------------------------------------------------- loading
def load_csv(source) -> tuple[pd.DataFrame, list[str]]:
    try:
        raw = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        raise DataError("The file is empty. Please upload a CSV with a header row and expenses.")
    except Exception as exc:  # parser / decode errors
        raise DataError(f"Could not read this file as a CSV ({type(exc).__name__}). Please upload a valid .csv file.") from exc
    return clean_expenses(raw)


def clean_expenses(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if raw.empty:
        raise DataError("The CSV has a header but no expense rows.")
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(
            f"Missing required column(s): {', '.join(missing)}. "
            "Expected: date, description, amount, payment_mode, category (category may be blank)."
        )
    notes: list[str] = []
    if "category" not in df.columns:
        df["category"] = ""
        notes.append("No 'category' column found, so every row will be categorised automatically.")
    df = df[OUTPUT_COLUMNS].copy()

    df["description"] = df["description"].fillna("").astype(str).str.strip()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    dates = pd.to_datetime(df["date"], errors="coerce")
    bad = df["amount"].isna() | dates.isna() | (df["description"] == "")
    if int(bad.sum()):
        notes.append(f"Skipped {int(bad.sum())} row(s) with a missing/invalid date, amount or description.")
    df, dates = df.loc[~bad].copy(), dates.loc[~bad]
    if df.empty:
        raise DataError("No valid rows found. Check the date (YYYY-MM-DD), description and amount columns.")

    df["date"] = dates.dt.strftime("%Y-%m-%d")
    df["amount"] = df["amount"].round(2)
    df["payment_mode"] = (
        df["payment_mode"].fillna("").astype(str).str.strip().map(lambda s: _PAYMENT.get(s.upper(), s.title() or "Unknown"))
    )
    cat = df["category"].fillna("").astype(str).str.strip().str.title()
    valid = cat.isin(CATEGORIES)
    unknown = int(((cat != "") & ~valid).sum())
    if unknown:
        notes.append(f"{unknown} row(s) had a category outside {', '.join(CATEGORIES)}; they will be re-categorised.")
    df["category"] = cat.where(valid, "")
    df["category_source"] = valid.map({True: "provided", False: ""})
    df = df.reset_index(drop=True)

    n_sens = int(df["description"].map(contains_sensitive).sum())
    if n_sens:
        notes.append(
            f"{n_sens} description(s) look like they contain a UPI ID or account number. "
            "They are masked before anything is sent to the AI - please remove such data from your CSV."
        )
    return df, notes


# --------------------------------------------------------------------------- categorisation helpers
_KEYWORDS = [
    ("Health", r"pharm|medic|hospital|clinic|doctor|dental|diagnostic|\blab\b|apollo|\bgym\b|fitness|cult\.?fit|yoga|vitamin"),
    ("Food", r"swiggy|zomato|restaurant|cafe|coffee|\btea\b|biryani|dinner|lunch|breakfast|bakery|grocer|instamart|bigbasket|blinkit|zepto|vegetable|milk|snack|domino|kfc|mcdonald|uber eats|juice"),
    ("Bills", r"\bbill\b|electricity|tneb|recharge|postpaid|prepaid|\brent\b|broadband|wifi|netflix|spotify|prime|subscription|\bemi\b|insurance|premium|gas cylinder|maintenance"),
    ("Travel", r"uber|\bola\b|rapido|metro|\bbus\b|train|irctc|flight|indigo|redbus|petrol|diesel|fuel|taxi|\bcab\b|toll|parking|auto fare"),
    ("Shopping", r"amazon|flipkart|myntra|ajio|meesho|\bmall\b|shirt|shoes|clothes|jeans|dress|\bstore\b|electronics|headphone|decathlon|ikea|trends"),
]


def keyword_category(description: str) -> str:
    """Offline fallback used only if the AI is unavailable or returns bad output."""
    text = description.lower()
    for category, pattern in _KEYWORDS:
        if re.search(pattern, text):
            return category
    return "Other"


def build_categorise_items(df: pd.DataFrame) -> tuple[list[dict], dict[int, int]]:
    """Minimal prompt payload: unique (masked description, is_refund) for blank rows only.

    No dates, amounts or payment modes are sent. Returns (items, {row_index: item_id}).
    """
    items: list[dict] = []
    ids: dict[tuple, int] = {}
    row_item: dict[int, int] = {}
    for idx, row in df.loc[df["category"] == ""].iterrows():
        key = (mask_sensitive(row["description"]), bool(row["amount"] < 0))
        if key not in ids:
            ids[key] = len(items)
            items.append({"id": ids[key], "description": key[0], "is_refund": key[1]})
        row_item[idx] = ids[key]
    return items, row_item


def apply_categories(df, row_item, id_to_cat, id_to_src) -> pd.DataFrame:
    out = df.copy()
    for idx, item_id in row_item.items():
        out.at[idx, "category"] = id_to_cat[item_id]
        out.at[idx, "category_source"] = id_to_src[item_id]
    return out


def _extract_json(text: str):
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.I | re.M).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.S)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
    raise AIOutputError("The AI reply was not valid JSON.")


def parse_categorise_response(text: str, expected_ids: set[int]):
    """Return ({id: category}, missing_ids, invalid_count). Unknown categories count as invalid."""
    data = _extract_json(text)
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise AIOutputError("The AI reply did not contain an 'items' list.")
    result: dict[int, str] = {}
    invalid = 0
    for it in items:
        try:
            item_id, cat = int(it["id"]), str(it["category"]).strip().title()
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        if item_id not in expected_ids:
            continue
        if cat in CATEGORIES:
            result[item_id] = cat
        else:
            invalid += 1
    return result, sorted(expected_ids - result.keys()), invalid


# --------------------------------------------------------------------------- pandas totals (never the LLM)
def category_totals(df: pd.DataFrame) -> pd.Series:
    return df.groupby("category")["amount"].sum().round(2).reindex(CATEGORIES, fill_value=0.0)


def totals_table(df: pd.DataFrame) -> pd.DataFrame:
    totals = category_totals(df)
    net = float(totals.sum())
    out = totals.rename("Amount (INR)").reset_index().rename(columns={"category": "Category", "index": "Category"})
    out["Share %"] = (out["Amount (INR)"] / net * 100).round(1) if net > 0 else 0.0
    return out.sort_values("Amount (INR)", ascending=False).reset_index(drop=True)


def spend_summary(df: pd.DataFrame, budget: float) -> dict:
    """Net spend = sum of amounts, so refunds (negative) reduce spend."""
    total = round(float(df["amount"].sum()), 2)
    refunds = round(float(-df.loc[df["amount"] < 0, "amount"].sum()), 2)
    gap = round(float(budget) - total, 2)  # positive = money left, negative = over budget
    return {
        "budget": round(float(budget), 2),
        "total_spend": total,
        "refunds_total": refunds,
        "gap": gap,
        "over_budget": gap < 0,
        "pct_used": round(total / budget * 100, 1) if budget > 0 else 0.0,
    }


def advice_payload(df: pd.DataFrame, budget: float) -> dict:
    s = spend_summary(df, budget)
    table = totals_table(df)
    return {
        "budget": s["budget"],
        "total_spend": s["total_spend"],
        "over_budget": s["over_budget"],
        "gap_amount": abs(s["gap"]),
        "refunds_total": s["refunds_total"],
        "category_totals": [
            {"category": r["Category"], "total": float(r["Amount (INR)"]), "share_pct": float(r["Share %"])}
            for _, r in table.iterrows()
            if r["Amount (INR)"] > 0
        ],
    }


# --------------------------------------------------------------------------- advice guards
def allowed_numbers(obj) -> set[float]:
    found: set[float] = set()
    if isinstance(obj, bool):
        return found
    if isinstance(obj, (int, float)):
        found.add(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            found |= allowed_numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            found |= allowed_numbers(v)
    return found


def unsupported_numbers(text: str, allowed: set[float]) -> list[str]:
    """Numbers in the AI text that were not supplied in the prompt (small counts <=10 are ignored)."""
    bad = []
    for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        try:
            v = float(m.replace(",", ""))
        except ValueError:
            continue
        if v <= 10:
            continue
        if any(abs(v - a) <= max(0.51, 0.01 * abs(a)) for a in allowed):
            continue
        bad.append(m.rstrip(","))
    return bad


def limit_words(text: str, n: int = 120) -> str:
    words = text.split()
    return text.strip() if len(words) <= n else " ".join(words[:n]).rstrip(",;:") + "..."


def parse_advice_response(text: str) -> dict:
    data = _extract_json(text)
    if not isinstance(data, dict):
        raise AIOutputError("The AI advice was not a JSON object.")
    opps, summary = data.get("saving_opportunities"), data.get("summary")
    if not isinstance(opps, list) or not opps or not isinstance(summary, str) or not summary.strip():
        raise AIOutputError("The AI advice was missing 'saving_opportunities' or 'summary'.")
    clean = []
    for o in opps[:3]:
        if not isinstance(o, dict) or not str(o.get("tip", "")).strip():
            raise AIOutputError("A saving opportunity was malformed.")
        cat = str(o.get("category", "")).strip().title()
        clean.append({"category": cat if cat in CATEGORIES else "Other", "tip": str(o["tip"]).strip()})
    return {"saving_opportunities": clean, "summary": summary.strip()}


_FALLBACK_TIPS = {
    "Food": "Plan weekly groceries and cap delivery orders to a few per week.",
    "Travel": "Combine trips, use metro/bus passes and compare ride prices before booking.",
    "Bills": "Review plans and subscriptions; cancel or downgrade anything unused.",
    "Shopping": "Wait 48 hours before non-essential purchases and use a wishlist.",
    "Health": "Prefer generics where your doctor agrees and compare gym/lab packages.",
    "Other": "Set a small fixed monthly allowance for entertainment and gifts.",
}


def fallback_advice(df: pd.DataFrame, budget: float) -> dict:
    """Deterministic advice built only from pandas numbers (used when the AI is unavailable)."""
    s = spend_summary(df, budget)
    table = totals_table(df)
    pool = table[(table["Amount (INR)"] > 0) & (table["Category"] != "Bills")].head(3)
    opps = [{"category": r["Category"], "tip": _FALLBACK_TIPS[r["Category"]]} for _, r in pool.iterrows()]
    status = (
        f"over your budget of INR {s['budget']:,.2f} by INR {abs(s['gap']):,.2f}"
        if s["over_budget"]
        else f"within your budget of INR {s['budget']:,.2f} with INR {s['gap']:,.2f} to spare"
    )
    top = table.iloc[0]
    summary = (
        f"You spent INR {s['total_spend']:,.2f} this month, which is {status}. "
        f"{top['Category']} is your biggest category at INR {top['Amount (INR)']:,.2f}. "
        "Start with the three suggestions above; small, steady changes add up."
    )
    return {"saving_opportunities": opps, "summary": summary}
