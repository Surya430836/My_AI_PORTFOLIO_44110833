"""Personal Expense Budget Advisor - Streamlit UI (Streamlit + Groq API + Pandas)."""
import hashlib
import os
from pathlib import Path

import altair as alt
import streamlit as st
from dotenv import load_dotenv

import core
import llm

load_dotenv()
SAMPLE_CSV = Path(__file__).parent / "data" / "monthly_expenses.csv"

st.set_page_config(page_title="Personal Expense Budget Advisor", page_icon="💰", layout="wide")


def get_api_key():
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets file configured
        key = None
    key = key or os.getenv("GROQ_API_KEY")
    return None if not key or key.startswith("your_groq") else key


def inr(x: float) -> str:
    return f"₹{x:,.2f}"


# ----------------------------------------------------------------------------- header
st.title("💰 Personal Expense Budget Advisor")
st.caption(
    "Upload a month of expenses, see where the money went and get AI suggestions to stay within budget. "
    "Totals are calculated with pandas; the AI only assigns categories and writes advice."
)
st.info("ℹ️ The advice here is **general guidance, not financial advice**. Don't upload real account numbers, UPI IDs or confidential data.")

api_key = get_api_key()
client = llm.make_client(api_key) if api_key else None

with st.sidebar:
    st.header("Settings")
    budget = st.number_input("Monthly budget (₹)", min_value=1.0, value=35000.0, step=500.0)
    source = st.radio("Data source", ["Upload CSV", "Use sample data"])
    prompt_version = st.selectbox("Categorisation prompt", ["v2", "v1"], help="v2 adds tie-break rules (see prompts/).")
    st.caption(f"Model: `{llm.MODEL_NAME}` via Groq")
    if client is None:
        st.warning("No GROQ_API_KEY found. The app will use simple keyword rules instead of AI.")

# ----------------------------------------------------------------------------- 1. load + preview
try:
    if source == "Upload CSV":
        uploaded = st.file_uploader("Upload your expenses CSV (date, description, amount, payment_mode, category)", type="csv")
        if uploaded is None:
            st.info("Upload a CSV, or pick **Use sample data** in the sidebar.")
            st.stop()
        df, notes = core.load_csv(uploaded)
    else:
        df, notes = core.load_csv(SAMPLE_CSV)
except core.DataError as exc:
    st.error(f"❌ {exc}")
    st.stop()

for n in notes:
    st.warning(n)

file_key = hashlib.md5(df.to_csv(index=False).encode()).hexdigest() + prompt_version
st.subheader("1. Preview")
st.dataframe(df)
blank = int((df["category"] == "").sum())
st.write(f"**{len(df)} rows** · {blank} need a category.")

# ----------------------------------------------------------------------------- 2. categorise
st.subheader("2. Categorise")
if st.button("Categorise expenses", type="primary"):
    with st.spinner("Categorising..."):
        cat_df, report = llm.categorise_dataframe(df, client, prompt_version)
    st.session_state["cat"] = {"key": file_key, "df": cat_df, "report": report}

cat = st.session_state.get("cat")
if not cat or cat["key"] != file_key:
    st.info("Click **Categorise expenses** to continue.")
    st.stop()

report = cat["report"]
for err in dict.fromkeys(report["errors"]):
    st.warning(f"⚠️ {err}")
if report["fallback"] and client is not None:
    st.warning(f"{report['fallback']} description(s) used keyword rules because the AI output was unavailable or invalid.")
if report["invalid"]:
    st.caption(f"{report['invalid']} invalid AI label(s) were ignored.")

cat_df = cat["df"]
with st.expander("Review / edit categories (totals update automatically)"):
    edited = st.data_editor(
        cat_df,
        key=f"editor_{file_key}",
        hide_index=True,
        column_config={"category": st.column_config.SelectboxColumn("category", options=core.CATEGORIES, required=True)},
        disabled=["date", "description", "amount", "payment_mode", "category_source"],
    )
final = edited.copy()
final.loc[edited["category"] != cat_df["category"], "category_source"] = "user"

# ----------------------------------------------------------------------------- 3. results (pandas only)
st.subheader("3. Where your money went")
s = core.spend_summary(final, budget)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total spend (net)", inr(s["total_spend"]))
c2.metric("Budget", inr(s["budget"]))
c3.metric("Over by" if s["over_budget"] else "Remaining", inr(abs(s["gap"])))
c4.metric("Refunds credited", inr(s["refunds_total"]))
st.progress(min(max(s["pct_used"], 0.0) / 100, 1.0), text=f"{s['pct_used']}% of budget used")
if s["over_budget"]:
    st.error(f"⚠️ Over budget: you have spent {inr(abs(s['gap']))} more than your {inr(s['budget'])} budget.")
else:
    st.success(f"✅ Within budget: {inr(s['gap'])} left of your {inr(s['budget'])} budget.")

table = core.totals_table(final)
left, right = st.columns([1, 1])
with left:
    st.markdown("**Category totals**")
    st.dataframe(table, hide_index=True)
    with st.expander("Spend by payment mode"):
        st.dataframe(final.groupby("payment_mode")["amount"].sum().round(2).rename("Amount (INR)").reset_index(), hide_index=True)
with right:
    pie = table[table["Amount (INR)"] > 0].rename(columns={"Amount (INR)": "Amount"})
    chart = (
        alt.Chart(pie)
        .mark_arc(innerRadius=50)
        .encode(theta="Amount:Q", color=alt.Color("Category:N"), tooltip=["Category", "Amount", "Share %"])
    )
    st.altair_chart(chart)

# ----------------------------------------------------------------------------- 4. AI advice
st.subheader("4. AI budget advice")
advice_key = f"{file_key}|{budget}|{hashlib.md5(final.to_csv(index=False).encode()).hexdigest()}"
if st.button("Get AI budget advice"):
    payload = core.advice_payload(final, budget)  # numbers computed by pandas, then given to the AI
    if client is None:
        st.session_state["advice"] = {"key": advice_key, "data": core.fallback_advice(final, budget), "note": "No API key - showing rule-based advice."}
    else:
        with st.spinner("Writing advice..."):
            try:
                data, note = llm.generate_advice(client, payload), None
            except (llm.LLMError, core.AIOutputError) as exc:
                data, note = core.fallback_advice(final, budget), f"AI advice unavailable ({exc}) - showing rule-based advice instead."
        st.session_state["advice"] = {"key": advice_key, "data": data, "note": note}

adv = st.session_state.get("advice")
if adv and adv["key"] == advice_key:
    if adv["note"]:
        st.warning(adv["note"])
    st.markdown("**Your 3 biggest saving opportunities**")
    for o in adv["data"]["saving_opportunities"]:
        st.markdown(f"- **{o['category']}** - {o['tip']}")
    st.markdown("**Budget summary**")
    st.write(adv["data"]["summary"])
    st.caption("General guidance only, not financial advice.")
else:
    st.caption("Click the button to generate suggestions based on the totals above.")

# ----------------------------------------------------------------------------- 5. download
st.subheader("5. Download")
st.download_button("Download categorised expense sheet", final.to_csv(index=False).encode("utf-8"), "categorised_expenses.csv", "text/csv")
