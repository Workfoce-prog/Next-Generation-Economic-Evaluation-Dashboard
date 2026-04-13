import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title="2022 Review Improvement Dashboard", layout="wide")


# -----------------------------
# Helpers
# -----------------------------

def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def money(x: float) -> str:
    return f"${x:,.0f}"


@dataclass
class HouseholdInputs:
    monthly_income_ncp: float
    monthly_income_cp: float
    children: int
    u3_rate: float
    underemployment_rate: float
    hours_per_week: float
    wage_volatility: float
    industry_risk: float
    housing_cost: float
    food_cost: float
    transport_cost: float
    utilities_cost: float
    parenting_time_pct: float
    prior_on_time_rate: float
    current_arrears: float
    race_group: str


# -----------------------------
# Economic models
# -----------------------------

def current_2022_proxy(h: HouseholdInputs) -> dict:
    """Simplified proxy for the 2022-style descriptive framework.
    This is not the official Minnesota formula. It is a teaching/demo model.
    """
    combined_income = h.monthly_income_ncp + h.monthly_income_cp
    ncp_share = h.monthly_income_ncp / combined_income if combined_income > 0 else 0

    child_factor_map = {1: 0.17, 2: 0.26, 3: 0.33, 4: 0.38}
    child_factor = child_factor_map.get(h.children, 0.42)
    base_support_pool = combined_income * child_factor
    presumptive_order = base_support_pool * ncp_share

    self_support_reserve = 1359.0
    if h.monthly_income_ncp - presumptive_order < self_support_reserve:
        order_after_reserve = max(50.0, h.monthly_income_ncp - self_support_reserve)
    else:
        order_after_reserve = presumptive_order

    parenting_credit = clamp(h.parenting_time_pct / 100.0 * 0.18, 0.0, 0.18)
    final_order = max(50.0, order_after_reserve * (1 - parenting_credit))

    burden_ratio = final_order / h.monthly_income_ncp if h.monthly_income_ncp > 0 else 1.0
    affordability_score = clamp(100 - burden_ratio * 220, 0, 100)

    return {
        "combined_income": combined_income,
        "presumptive_order": presumptive_order,
        "final_order": final_order,
        "burden_ratio": burden_ratio,
        "affordability_score": affordability_score,
        "method": "2022-style descriptive proxy",
    }


def labor_capacity_index(h: HouseholdInputs) -> float:
    employment_strength = clamp(100 - h.u3_rate * 8, 0, 100)
    underemployment_penalty = h.underemployment_rate * 1.3
    hours_score = clamp((h.hours_per_week / 40.0) * 100, 0, 100)
    volatility_penalty = h.wage_volatility * 100
    industry_penalty = h.industry_risk * 100

    lci = (
        0.30 * employment_strength
        + 0.25 * hours_score
        + 0.20 * (100 - underemployment_penalty)
        + 0.15 * (100 - volatility_penalty)
        + 0.10 * (100 - industry_penalty)
    )
    return clamp(lci, 0, 100)


def dual_household_basic_needs(h: HouseholdInputs) -> float:
    base = h.housing_cost + h.food_cost + h.transport_cost + h.utilities_cost
    separation_factor = 1.12
    return base * separation_factor


def improved_model(h: HouseholdInputs) -> dict:
    current = current_2022_proxy(h)
    lci = labor_capacity_index(h)
    basic_needs = dual_household_basic_needs(h)

    combined_income = h.monthly_income_ncp + h.monthly_income_cp
    ncp_share = h.monthly_income_ncp / combined_income if combined_income > 0 else 0

    child_factor_map = {1: 0.17, 2: 0.26, 3: 0.33, 4: 0.38}
    child_factor = child_factor_map.get(h.children, 0.42)
    base_support_pool = combined_income * child_factor

    # Elastic support function: softens burden for lower-income households.
    elasticity_alpha = 0.88 if h.monthly_income_ncp < 3500 else 0.94
    elastic_adjustment = (max(h.monthly_income_ncp, 1) / max(combined_income, 1)) ** elasticity_alpha
    elastic_order = base_support_pool * elastic_adjustment * 0.92

    # Labor-capacity scaling: lower capacity lowers the order somewhat.
    capacity_scale = 0.75 + (lci / 100.0) * 0.35
    capacity_adjusted_order = elastic_order * capacity_scale

    # Parenting time credit as gradual, not binary.
    parenting_credit = clamp(h.parenting_time_pct / 100.0 * 0.20, 0.0, 0.20)
    order_after_parenting = capacity_adjusted_order * (1 - parenting_credit)

    # Binding affordability constraint.
    max_affordable_order = max(50.0, h.monthly_income_ncp - basic_needs)
    final_order = min(order_after_parenting, max_affordable_order)
    final_order = max(50.0, final_order)

    burden_ratio = final_order / h.monthly_income_ncp if h.monthly_income_ncp > 0 else 1.0
    affordability_score = clamp(100 - burden_ratio * 180, 0, 100)

    # Simple compliance probability model.
    x = (
        2.2
        - 5.0 * burden_ratio
        + 0.018 * lci
        + 1.3 * h.prior_on_time_rate
        - 0.00008 * h.current_arrears
    )
    compliance_prob = 1 / (1 + math.exp(-x))

    default_risk = clamp(100 - (compliance_prob * 100), 0, 100)

    return {
        "combined_income": combined_income,
        "lci": lci,
        "basic_needs": basic_needs,
        "elastic_order": elastic_order,
        "max_affordable_order": max_affordable_order,
        "final_order": final_order,
        "burden_ratio": burden_ratio,
        "affordability_score": affordability_score,
        "compliance_prob": compliance_prob,
        "default_risk": default_risk,
        "method": "Improved predictive economic model",
    }


def equity_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    overall = df["improved_order"].mean()
    overall_income = df["ncp_income"].mean()
    overall_lci = df["lci"].mean()

    for grp, g in df.groupby("race_group"):
        order_gap = g["improved_order"].mean() - overall
        income_effect = (g["ncp_income"].mean() - overall_income) * 0.06
        labor_effect = (g["lci"].mean() - overall_lci) * 2.2
        residual_policy_effect = order_gap - income_effect - labor_effect
        rows.append(
            {
                "Group": grp,
                "Order gap vs overall": order_gap,
                "Income effect": income_effect,
                "Labor-capacity effect": labor_effect,
                "Residual/policy effect": residual_policy_effect,
            }
        )

    return pd.DataFrame(rows)


def build_mock_population(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    groups = ["White", "Black", "Hispanic", "American Indian", "Asian", "Other/Unknown"]
    probs = [0.45, 0.18, 0.10, 0.08, 0.05, 0.14]

    rows = []
    for _ in range(n):
        grp = rng.choice(groups, p=probs)
        income = float(np.clip(rng.normal(3200, 1100), 900, 9000))
        cp_income = float(np.clip(rng.normal(2800, 1000), 800, 9000))
        children = int(rng.choice([1, 2, 3, 4], p=[0.34, 0.40, 0.18, 0.08]))
        u3 = float(np.clip(rng.normal(4.2, 1.3), 2.0, 10.0))
        under = float(np.clip(rng.normal(8.5, 3.0), 2.0, 20.0))
        hours = float(np.clip(rng.normal(37, 7), 10, 50))
        vol = float(np.clip(rng.normal(0.18, 0.08), 0.02, 0.50))
        risk = float(np.clip(rng.normal(0.22, 0.10), 0.03, 0.60))
        housing = float(np.clip(rng.normal(1100, 250), 650, 2200))
        food = float(np.clip(rng.normal(450, 110), 200, 900))
        transport = float(np.clip(rng.normal(350, 90), 120, 700))
        utilities = float(np.clip(rng.normal(210, 50), 80, 450))
        parenting = float(np.clip(rng.normal(24, 13), 0, 50))
        prior_pay = float(np.clip(rng.normal(0.72, 0.20), 0.05, 0.99))
        arrears = float(np.clip(rng.normal(2600, 2200), 0, 15000))

        h = HouseholdInputs(
            monthly_income_ncp=income,
            monthly_income_cp=cp_income,
            children=children,
            u3_rate=u3,
            underemployment_rate=under,
            hours_per_week=hours,
            wage_volatility=vol,
            industry_risk=risk,
            housing_cost=housing,
            food_cost=food,
            transport_cost=transport,
            utilities_cost=utilities,
            parenting_time_pct=parenting,
            prior_on_time_rate=prior_pay,
            current_arrears=arrears,
            race_group=grp,
        )

        current = current_2022_proxy(h)
        improved = improved_model(h)

        rows.append(
            {
                "race_group": grp,
                "ncp_income": income,
                "cp_income": cp_income,
                "children": children,
                "u3": u3,
                "underemployment": under,
                "hours": hours,
                "volatility": vol,
                "industry_risk": risk,
                "parenting_time": parenting,
                "current_order": current["final_order"],
                "improved_order": improved["final_order"],
                "current_burden": current["burden_ratio"],
                "improved_burden": improved["burden_ratio"],
                "lci": improved["lci"],
                "current_affordability": current["affordability_score"],
                "improved_affordability": improved["affordability_score"],
                "improved_default_risk": improved["default_risk"],
                "predicted_compliance": improved["compliance_prob"],
            }
        )

    return pd.DataFrame(rows)


# -----------------------------
# App layout
# -----------------------------

st.title("2022 Review Improvement Dashboard")
st.caption("Interactive Streamlit prototype showing how a descriptive 2022-style model can evolve into a predictive, affordability-aware, equity-sensitive economic framework.")

with st.sidebar:
    st.header("Scenario inputs")
    monthly_income_ncp = st.slider("NCP monthly income", 800, 10000, 3200, 50)
    monthly_income_cp = st.slider("CP monthly income", 800, 10000, 2800, 50)
    children = st.selectbox("Number of joint children", [1, 2, 3, 4, 5], index=1)
    parenting_time_pct = st.slider("Parenting time (%)", 0, 50, 24)

    st.subheader("Labor conditions")
    u3_rate = st.slider("U3 unemployment rate (%)", 2.0, 12.0, 4.5, 0.1)
    underemployment_rate = st.slider("Underemployment (%)", 2.0, 25.0, 9.0, 0.5)
    hours_per_week = st.slider("Average hours worked/week", 10, 50, 37)
    wage_volatility = st.slider("Wage volatility", 0.02, 0.50, 0.18, 0.01)
    industry_risk = st.slider("Industry risk", 0.03, 0.60, 0.22, 0.01)

    st.subheader("Basic needs")
    housing_cost = st.slider("Housing", 500, 2200, 1100, 25)
    food_cost = st.slider("Food", 150, 900, 450, 10)
    transport_cost = st.slider("Transport", 100, 800, 350, 10)
    utilities_cost = st.slider("Utilities", 80, 500, 210, 5)

    st.subheader("Behavior / case history")
    prior_on_time_rate = st.slider("Prior on-time payment rate", 0.0, 1.0, 0.72, 0.01)
    current_arrears = st.slider("Current arrears", 0, 15000, 2600, 100)
    race_group = st.selectbox("Race/ethnicity group", ["White", "Black", "Hispanic", "American Indian", "Asian", "Other/Unknown"])

inputs = HouseholdInputs(
    monthly_income_ncp=monthly_income_ncp,
    monthly_income_cp=monthly_income_cp,
    children=children,
    u3_rate=u3_rate,
    underemployment_rate=underemployment_rate,
    hours_per_week=hours_per_week,
    wage_volatility=wage_volatility,
    industry_risk=industry_risk,
    housing_cost=housing_cost,
    food_cost=food_cost,
    transport_cost=transport_cost,
    utilities_cost=utilities_cost,
    parenting_time_pct=parenting_time_pct,
    prior_on_time_rate=prior_on_time_rate,
    current_arrears=current_arrears,
    race_group=race_group,
)

current = current_2022_proxy(inputs)
improved = improved_model(inputs)

col1, col2, col3, col4 = st.columns(4)
col1.metric("2022-style order", money(current["final_order"]))
col2.metric("Improved order", money(improved["final_order"]), delta=money(improved["final_order"] - current["final_order"]))
col3.metric("Affordability score", f"{improved['affordability_score']:.1f}", delta=f"{improved['affordability_score'] - current['affordability_score']:.1f}")
col4.metric("Predicted compliance", f"{improved['compliance_prob'] * 100:.1f}%")

st.divider()

left, right = st.columns([1.1, 1])

with left:
    st.subheader("Side-by-side model comparison")
    compare_df = pd.DataFrame(
        {
            "Metric": [
                "Final order",
                "Burden ratio",
                "Affordability score",
                "Labor Capacity Index",
                "Binding affordability cap",
                "Predicted default risk",
            ],
            "2022-style": [
                current["final_order"],
                current["burden_ratio"] * 100,
                current["affordability_score"],
                np.nan,
                np.nan,
                np.nan,
            ],
            "Improved model": [
                improved["final_order"],
                improved["burden_ratio"] * 100,
                improved["affordability_score"],
                improved["lci"],
                improved["max_affordable_order"],
                improved["default_risk"],
            ],
        }
    )
    st.dataframe(compare_df, use_container_width=True, hide_index=True)

    fig_compare = go.Figure()
    fig_compare.add_bar(name="2022-style", x=["Order", "Burden %", "Affordability"], y=[current["final_order"], current["burden_ratio"] * 100, current["affordability_score"]])
    fig_compare.add_bar(name="Improved", x=["Order", "Burden %", "Affordability"], y=[improved["final_order"], improved["burden_ratio"] * 100, improved["affordability_score"]])
    fig_compare.update_layout(barmode="group", height=380)
    st.plotly_chart(fig_compare, use_container_width=True)

with right:
    st.subheader("Improvement levers activated")
    st.markdown(
        f"""
        **1. Labor Capacity Index**: **{improved['lci']:.1f}/100**  
        Uses U3, underemployment, hours, wage volatility, and industry risk.

        **2. Dual-household basic-needs floor**: **{money(improved['basic_needs'])}**  
        Recognizes separated households are more expensive to maintain.

        **3. Elastic support function**: **{money(improved['elastic_order'])}**  
        Softens burden for lower-income households.

        **4. Binding affordability cap**: **{money(improved['max_affordable_order'])}**  
        Prevents support from exceeding the modeled residual income capacity.

        **5. Compliance prediction**: **{improved['compliance_prob'] * 100:.1f}%**  
        Links affordability, labor capacity, payment history, and arrears.
        """
    )

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=improved["lci"],
        title={"text": "Labor Capacity Index"},
        gauge={"axis": {"range": [0, 100]}}
    ))
    gauge.update_layout(height=360)
    st.plotly_chart(gauge, use_container_width=True)

st.divider()

st.subheader("Population-level view with mock data")
pop = build_mock_population(320)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Avg current order", money(pop["current_order"].mean()))
k2.metric("Avg improved order", money(pop["improved_order"].mean()), delta=money(pop["improved_order"].mean() - pop["current_order"].mean()))
k3.metric("Avg burden reduction", f"{((pop['current_burden'] - pop['improved_burden']).mean() * 100):.1f} pts")
k4.metric("Avg predicted compliance", f"{(pop['predicted_compliance'].mean() * 100):.1f}%")

c1, c2 = st.columns(2)
with c1:
    fig_dist = px.histogram(
        pop,
        x=["current_order", "improved_order"],
        nbins=30,
        barmode="overlay",
        title="Order distribution: current vs improved",
    )
    st.plotly_chart(fig_dist, use_container_width=True)

with c2:
    burden_df = pd.DataFrame(
        {
            "Model": ["2022-style", "Improved"],
            "Average burden %": [pop["current_burden"].mean() * 100, pop["improved_burden"].mean() * 100],
        }
    )
    fig_burden = px.bar(burden_df, x="Model", y="Average burden %", title="Average burden ratio")
    st.plotly_chart(fig_burden, use_container_width=True)

st.subheader("Equity decomposition demo")
eq = equity_decomposition(pop)

c3, c4 = st.columns(2)
with c3:
    fig_eq = px.bar(
        eq.melt(id_vars="Group", var_name="Component", value_name="Value"),
        x="Group",
        y="Value",
        color="Component",
        barmode="group",
        title="What explains order gaps across groups?",
    )
    st.plotly_chart(fig_eq, use_container_width=True)

with c4:
    risk_by_group = pop.groupby("race_group", as_index=False)[["predicted_compliance", "improved_default_risk"]].mean()
    fig_risk = px.bar(
        risk_by_group,
        x="race_group",
        y="improved_default_risk",
        title="Predicted default risk by group",
    )
    st.plotly_chart(fig_risk, use_container_width=True)

st.dataframe(eq, use_container_width=True, hide_index=True)

st.divider()

st.subheader("Policy interpretation")
order_change = improved["final_order"] - current["final_order"]
if order_change < -50:
    msg = "The improved model materially lowers the modeled order because labor capacity and affordability constraints suggest the baseline order is too burdensome."
elif order_change > 50:
    msg = "The improved model raises the modeled order because labor capacity and affordability conditions suggest the household can sustain a somewhat higher obligation."
else:
    msg = "The improved model keeps the order close to the baseline, indicating the case is already near a sustainable range."

st.info(msg)

with st.expander("How to use this prototype"):
    st.markdown(
        """
        - Adjust the sidebar inputs to simulate a household.
        - Compare the **2022-style descriptive proxy** with the **improved predictive model**.
        - Use the population section to show leadership how policy improvements can reduce burden and improve predicted compliance.
        - Replace mock data with county or PRISM extracts later for a production version.

        **Important note:** This app is a strategy prototype, not the official Minnesota calculator.
        """
    )
