import math

import pandas as pd
import streamlit as st

from core.simulation import DEFAULT_PREVALENCE, LABELS, simulate_camp

st.set_page_config(page_title="Screening Simulation", layout="wide")
st.title("Screening camp simulation")
st.caption(
    "Simulates a screening camp using the model's measured test-set errors. "
    "The population mix is an assumption you can change; it is not from the dataset."
)

c1, c2 = st.columns(2)
n_people = c1.number_input("People screened", min_value=100, max_value=100000, value=1000, step=100)
per_day = c2.number_input("Specialist reviews per day", min_value=1, max_value=500, value=40)

st.subheader("Population mix (must total 100%)")
cols = st.columns(5)
prev = [
    cols[i].number_input(LABELS[i], min_value=0.0, max_value=100.0,
                         value=DEFAULT_PREVALENCE[i] * 100, step=1.0)
    for i in range(5)
]

rule = st.radio(
    "Referral rule",
    ["Refer anything that is not 'No DR'", "Refer only Moderate or worse"],
)
refer_from = 1 if rule.startswith("Refer anything") else 2

total = sum(prev)
if abs(total - 100) > 0.01:
    st.error(f"Population mix totals {total:.1f}%. It must total 100%.")
else:
    r = simulate_camp(int(n_people), [p / 100 for p in prev],
                      refer_from_grade=refer_from, specialist_per_day=int(per_day))

    def pct(x):
        return "n/a" if math.isnan(x) else f"{x:.0%}"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("People referred", f"{r['referred']} of {r['people']}")
    m2.metric("Referable cases caught", pct(r["sensitivity"]))
    m3.metric("Referable cases missed", r["missed"])
    m4.metric("Specialist days needed", r["specialist_days"])

    st.write(
        f"Healthy people referred unnecessarily: **{r['false_referrals']}** "
        f"(specificity {pct(r['specificity'])} of healthy people cleared)."
    )

    df = pd.DataFrame({
        "True grade": LABELS,
        "People": r["people_by_grade"],
        "Cleared by model": r["cleared_by_grade"],
    })
    st.dataframe(df, hide_index=True)
    st.caption("'Cleared by model' is the number of people the model said 'No DR' for, "
               "by their true grade. Any cleared person with grade 2 or higher is a missed case.")