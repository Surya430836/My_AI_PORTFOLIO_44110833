# Personal Expense Budget Advisor

T.I.M.E. Generative AI Mini-Project **AI-07** · Streamlit · Groq API · Pandas

**Live app:** _add your Streamlit Community Cloud link here after deploying_

## 1. Problem and dataset source
People rarely know where a month of spending went. Users upload a month of expenses, see category totals, a pie chart
and an over-budget warning, and get 3 saving opportunities plus a friendly summary (max 120 words).

**Dataset:** `data/monthly_expenses.csv` - 69 **synthetic** rows (Nov 2026), columns `date, description, amount, payment_mode, category`.
~70% of categories are blank (AI fills them). It includes 2 refunds (negative amounts) and several two-category descriptions
(e.g. "Amazon Pharmacy order", "Swiggy Instamart groceries"). No real personal data, account numbers or UPI IDs.

## 2. AI workflow and prompts
```
CSV -> validate/clean (pandas) -> send ONLY unique blank descriptions (masked, no amounts/dates) -> Groq categorises
    -> pandas computes category totals, net spend, budget gap  -> pandas numbers sent to Groq -> 3 tips + summary
    -> guard rejects any number the model was not given -> pie chart, warning, download
```
| Prompt file | Purpose |
|---|---|
| `prompts/categorise_v1.txt` | Baseline categoriser |
| `prompts/categorise_v2.txt` | v1 + tie-break rules + examples (the ONE prompt change) |
| `prompts/advice.txt` | 3 saving opportunities + <=120-word summary, strict "use only given numbers" rule |

**AI rule (critical):** totals, shares and the budget gap are computed in `core.py` with pandas. The model only assigns
categories and writes advice; any number in its text that was not supplied is detected and the reply is retried, then replaced
by a rule-based fallback. Invalid/empty AI output, API errors and rate limits show clear UI messages and fall back to keyword rules.

## 3. Model
Groq `llama-3.3-70b-versatile` (override with `GROQ_MODEL`), temperature 0, JSON mode.

## 4. Test results (pass / fail)
Full details: [`test-log.md`](test-log.md). Regenerate with `python run_tests.py`.
- Logic tests (offline): 17/17 PASS.
- Groq categorisation tests (15 inputs incl. refund + two-category edge cases): see `test-log.md` section B.

## 5. Improvement and re-test
ONE prompt change: v1 -> v2 (tie-break rules + examples). `run_tests.py` runs both on the same 15 inputs and writes the
honest result, including if it did **not** help. See `test-log.md`.

## 6. Responsible AI checks
- UI states the advice is general, **not financial advice**.
- UPI-ID / long-number patterns are detected, warned about and masked before any prompt; the sample CSV contains none.
- Only the rows/columns a prompt needs are sent; never the whole CSV. No real personal or confidential data is used.
- API key only from `st.secrets` / `.env`; `.env` and `secrets.toml` are git-ignored.

## 7. Run locally
```bash
pip install -r requirements.txt
cp .env.example .env        # add your GROQ_API_KEY (free at console.groq.com)
streamlit run app.py
python -m pytest -q         # offline tests
python run_tests.py         # live Groq tests -> test-log.md
```

## 8. Deploy (Streamlit Community Cloud)
Push to GitHub -> share.streamlit.io -> New app -> `app.py` -> Advanced settings -> Secrets:
`GROQ_API_KEY = "your_key"`. Then paste the link at the top of this README.

## Structure
`app.py` UI · `core.py` pandas logic/guards · `llm.py` Groq calls · `prompts/` · `data/` · `tests/` · `run_tests.py` · `test-log.md`
