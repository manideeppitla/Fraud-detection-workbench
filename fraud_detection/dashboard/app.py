from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
METRICS_PATH = Path(os.getenv("METRICS_PATH", "results/metrics.json"))
DRIFT_PLOT_PATH = Path(os.getenv("DRIFT_PLOT_PATH", "results/monthly_drift.png"))
SHAP_PLOT_PATH = Path(os.getenv("SHAP_PLOT_PATH", "results/shap_summary.png"))

st.set_page_config(page_title="Fraud Detection Analyst Workbench", layout="wide")
st.title("Intelligent Financial Fraud Detection System")
INR_PER_MODEL_UNIT = 90.0
st.caption("Amounts are displayed in INR using a fixed demo conversion, not a live FX rate.")

def display_amount(value: float) -> str:
    whole, decimal = f"{value * INR_PER_MODEL_UNIT:.2f}".split(".")
    groups = [whole[-3:]]
    whole = whole[:-3]
    while whole:
        groups.append(whole[-2:])
        whole = whole[:-2]
    return "₹" + ",".join(reversed(groups)) + "." + decimal


def fetch_alerts(status: str, min_score: float, search: str, limit: int) -> list[dict]:
    params = {
        "only_flagged": "true",
        "min_score": min_score,
        "limit": limit,
    }
    if status != "all":
        params["status"] = status
    if search.strip():
        params["search"] = search.strip()
    resp = requests.get(f"{API_URL}/alerts", params=params, timeout=10)
    resp.raise_for_status()
    return resp.json().get("alerts", [])


def submit_review(alert_id: int, status: str, reviewer: str, notes: str = "") -> dict:
    resp = requests.patch(
        f"{API_URL}/alerts/{alert_id}",
        json={"status": status, "reviewer": reviewer, "notes": notes or None},
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()


with st.sidebar:
    st.header("Analyst Controls")
    reviewer_name = st.text_input("Reviewer Name", value="analyst_1")
    status_filter = st.selectbox(
        "Review Status",
        options=["all", "pending", "confirmed_fraud", "false_alarm"],
        index=0,
    )
    min_score_filter = st.slider("Minimum Risk Score", min_value=0.0, max_value=1.0, value=0.0, step=0.01)
    search_query = st.text_input("Search (TransactionID, card1, or email)")
    limit_rows = st.number_input("Max Alerts", min_value=10, max_value=500, value=100, step=10)

tab_alerts, tab_score, tab_eval = st.tabs(["Flagged Alerts Queue", "Live Transaction Scoring", "Model Evaluation & Drift"])

with tab_alerts:
    st.subheader("Flagged Transactions (Sorted by Risk Score)")
    try:
        alerts = fetch_alerts(status_filter, min_score_filter, search_query, int(limit_rows))
    except Exception as exc:
        st.error(f"Could not connect to API at {API_URL}: {exc}")
        alerts = []

    if not alerts:
        st.info("No flagged alerts match the current filter.")
    else:
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Visible Alerts", len(alerts))
        col_m2.metric("Pending Review", sum(1 for a in alerts if a["review_status"] == "pending"))
        col_m3.metric("Confirmed Fraud", sum(1 for a in alerts if a["review_status"] == "confirmed_fraud"))

        for alert in alerts:
            pid = alert["prediction_id"]
            with st.expander(
                f"Tx #{alert['transaction_id']} | Score: {alert['score']:.4f} | "
                f"Amt: {display_amount(alert['transaction_amt'])} | Status: {alert['review_status']}",
                expanded=True,
            ):
                c1, c2, c3, c4 = st.columns([1.2, 1.2, 2.2, 1.4])
                c1.write(f"**Card1:** {alert.get('card1')}")
                c1.write(f"**Email:** {alert.get('p_emaildomain') or 'N/A'}")
                c2.write(f"**TransactionDT:** {alert['transaction_dt']}")
                c2.write(f"**Model:** {alert['model_version']}")

                reasons = alert.get("reasons", [])
                reason_lines = [
                    f"- `{r['feature']}` = {r['value']} (SHAP: {r['shap_value']:+.4f}, {r['direction']})"
                    for r in reasons
                ]
                c3.markdown("**Top SHAP Reasons:**\n" + ("\n".join(reason_lines) if reason_lines else "N/A"))

                with c4:
                    if alert.get("reviewer"):
                        st.caption(f"Last reviewed by `{alert['reviewer']}`")
                    b_fraud = st.button("Confirm Fraud", key=f"fraud_{pid}", type="primary")
                    b_false = st.button("False Alarm", key=f"false_{pid}")
                    if b_fraud:
                        submit_review(pid, "confirmed_fraud", reviewer_name.strip() or "analyst_1")
                        st.rerun()
                    if b_false:
                        submit_review(pid, "false_alarm", reviewer_name.strip() or "analyst_1")
                        st.rerun()

with tab_score:
    st.subheader("Score a Transaction via POST /score")
    with st.form("live_score_form"):
        tx_id = st.number_input("TransactionID", min_value=1, value=9000001, step=1)
        tx_dt = st.number_input("TransactionDT (seconds)", min_value=0, value=15900000, step=60)
        tx_amt = st.number_input("Transaction amount (₹ INR)", min_value=0.90, value=40500.0, step=900.0)
        card1 = st.number_input("card1", min_value=0, value=10409, step=1)
        p_email = st.text_input("P_emaildomain", value="gmail.com")
        r_email = st.text_input("R_emaildomain", value="gmail.com")
        submitted = st.form_submit_button("Score Transaction")

    if submitted:
        payload = {
            "transaction_id": int(tx_id),
            "transaction_dt": int(tx_dt),
            "transaction_amt": float(tx_amt) / INR_PER_MODEL_UNIT,
            "card1": int(card1),
            "p_emaildomain": p_email or None,
            "r_emaildomain": r_email or None,
        }
        try:
            resp = requests.post(f"{API_URL}/score", json=payload, timeout=15)
            if resp.status_code == 201:
                st.success("Transaction scored and saved to database.")
                st.json(resp.json())
            else:
                st.error(f"API error ({resp.status_code}): {resp.text}")
        except Exception as exc:
            st.error(f"Request failed: {exc}")

with tab_eval:
    st.subheader("Test Evaluation Summary & Drift")
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            m = json.load(f)
        tm = m.get("test_metrics", {})
        if tm:
            df_metrics = pd.DataFrame.from_dict(tm, orient="index")
            st.dataframe(df_metrics, use_container_width=True)
    else:
        st.info("Run training & evaluation to generate results/metrics.json.")

    col_p1, col_p2 = st.columns(2)
    if DRIFT_PLOT_PATH.exists():
        col_p1.image(str(DRIFT_PLOT_PATH), caption="Monthly Drift on Test Period")
    if SHAP_PLOT_PATH.exists():
        col_p2.image(str(SHAP_PLOT_PATH), caption="Global SHAP Feature Summary")
