"""Groq API layer. The LLM is only used to assign categories and write advice."""
from __future__ import annotations

import json
import os
from pathlib import Path

import core

try:
    from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError
except ImportError:  # keeps offline tests importable
    Groq = None

PROMPT_DIR = Path(__file__).parent / "prompts"
MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
CHUNK_SIZE = 40


class LLMError(RuntimeError):
    """A Groq/API problem with a message safe to show to the user."""


def load_prompt(name: str) -> str:
    text = (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8").strip()
    return text.replace("{{CATEGORIES}}", ", ".join(core.CATEGORIES))


def make_client(api_key: str):
    if Groq is None:
        raise LLMError("The 'groq' package is not installed. Run: pip install -r requirements.txt")
    return Groq(api_key=api_key, timeout=30.0, max_retries=2)


def _call(client, system: str, user: str, max_tokens: int = 1500) -> str:
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
    except AuthenticationError:
        raise LLMError("Groq rejected the API key. Check GROQ_API_KEY in your secrets/.env.")
    except RateLimitError:
        raise LLMError("Groq rate limit reached. Please wait a minute and try again.")
    except APIConnectionError:
        raise LLMError("Could not reach the Groq API. Check your internet connection.")
    except APIStatusError as exc:
        raise LLMError(f"Groq API error (HTTP {exc.status_code}). Please try again shortly.")
    except Exception as exc:
        raise LLMError(f"Unexpected error while calling Groq ({type(exc).__name__}).")
    text = (resp.choices[0].message.content or "").strip()
    if not text:
        raise LLMError("The AI returned an empty response.")
    return text


def categorise(client, items: list[dict], version: str = "v2", chunk_size: int = CHUNK_SIZE):
    """Categorise unique descriptions. Returns (id_to_cat, id_to_source, report).

    Bad/missing AI output for an item falls back to keyword rules (source 'keyword-fallback').
    """
    system = load_prompt(f"categorise_{version}")
    id_to_cat: dict[int, str] = {}
    id_to_src: dict[int, str] = {}
    report = {"ai": 0, "fallback": 0, "invalid": 0, "errors": []}
    api_down = False

    for start in range(0, len(items), chunk_size):
        chunk = items[start : start + chunk_size]
        expected = {it["id"] for it in chunk}
        parsed: dict[int, str] = {}
        if not api_down:
            for attempt in range(2):  # one retry on invalid output
                try:
                    text = _call(client, system, json.dumps({"items": chunk}, ensure_ascii=False))
                    parsed, _missing, invalid = core.parse_categorise_response(text, expected)
                    report["invalid"] += invalid
                    break
                except core.AIOutputError as exc:
                    if attempt == 1:
                        report["errors"].append(str(exc))
                except LLMError as exc:
                    report["errors"].append(str(exc))
                    api_down = True
                    break
        for it in chunk:
            if it["id"] in parsed:
                id_to_cat[it["id"]], id_to_src[it["id"]] = parsed[it["id"]], "AI"
                report["ai"] += 1
            else:
                id_to_cat[it["id"]] = core.keyword_category(it["description"])
                id_to_src[it["id"]] = "keyword-fallback"
                report["fallback"] += 1
    return id_to_cat, id_to_src, report


def categorise_dataframe(df, client, version: str = "v2"):
    """Fill blank categories. client may be None (no API key) -> keyword fallback."""
    items, row_item = core.build_categorise_items(df)
    if not items:
        return df.copy(), {"ai": 0, "fallback": 0, "invalid": 0, "errors": []}
    if client is None:
        id_to_cat = {i["id"]: core.keyword_category(i["description"]) for i in items}
        id_to_src = {i["id"]: "keyword-fallback" for i in items}
        report = {"ai": 0, "fallback": len(items), "invalid": 0, "errors": ["No Groq API key found - used keyword rules instead of AI."]}
    else:
        id_to_cat, id_to_src, report = categorise(client, items, version)
    return core.apply_categories(df, row_item, id_to_cat, id_to_src), report


def generate_advice(client, payload: dict) -> dict:
    """Ask for 3 saving opportunities + <=120-word summary; reject any number not given to the model."""
    allowed = core.allowed_numbers(payload)
    system = load_prompt("advice")
    user = json.dumps(payload, ensure_ascii=False)
    feedback, last_err = "", core.AIOutputError("The AI advice could not be validated.")
    for _ in range(2):
        text = _call(client, system, user + feedback)
        try:
            advice = core.parse_advice_response(text)
        except core.AIOutputError as exc:
            last_err = exc
            feedback = "\n\nYour previous reply was not valid JSON in the required format. Return only the JSON object."
            continue
        combined = " ".join([advice["summary"]] + [o["tip"] for o in advice["saving_opportunities"]])
        bad = core.unsupported_numbers(combined, allowed)
        if bad:
            last_err = core.AIOutputError(f"The AI used numbers that were not provided: {', '.join(bad)}.")
            feedback = f"\n\nYour previous reply used numbers not in the input ({', '.join(bad)}). Remove them and use only numbers given."
            continue
        advice["summary"] = core.limit_words(advice["summary"], 120)
        return advice
    raise last_err
