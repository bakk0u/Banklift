import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="BankLift", layout="wide")


def table(name):
    return pd.read_csv(f"results/{name}.csv")


st.caption("BANKLIFT    /    PORTUGUESE BANK MARKETING    •    2008–2010")
st.title("How many subscribers can a shortlist capture?")
st.write(
    "6,178 test records · 2,376 subscriptions · Historical ranking, with ties averaged at the cutoff."
)
sim, quality, explain = st.tabs(
    ["Campaign simulator", "Model evaluation", "Errors & explanations"]
)
with sim:
    q = st.slider("Share selected (%)", 5, 50, 10)
    data = table("capacity").query("capacity == @q")
    a = data.iloc[0]
    for col, name, val in zip(
        st.columns(4),
        ["Selected", "Logistic lift", "Subscriber recall", "Precision"],
        [
            f"{a.selected:,.0f}",
            f"{a.lift:.2f}×",
            f"{a.recall:.1%}",
            f"{a.precision:.1%}",
        ],
    ):
        col.metric(name, val)
    fig = px.bar(
        data,
        x="hits",
        y="model",
        color="model",
        text_auto=".1f",
        color_discrete_sequence=["#007d68", "#4790a3", "#7967a6", "#9eaeb0"],
        labels={"hits": "Historical subscribers captured", "model": ""},
    )
    fig.update_layout(showlegend=False, height=320, yaxis_autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)
    st.info(
        "History prioritizes prior successes. This exploratory rule nearly matched logistic regression at 10%. Calibrated and raw CatBoost rank identically. These counts cannot establish causal gains."
    )
    st.plotly_chart(
        px.line(
            table("capacity"),
            x="capacity",
            y="recall",
            color="model",
            labels={"capacity": "Capacity (%)", "recall": "Fraction captured"},
        ),
        use_container_width=True,
    )
    st.download_button(
        "Download simulation", table("capacity").to_csv(index=False), "capacity.csv"
    )
with quality:
    st.subheader("Test metrics at 10% capacity")
    st.dataframe(table("scores").round(4), hide_index=True)
    st.write(
        "AP is average precision. Lower Brier and log loss are better. The random score is constant at the development rate."
    )
    a, b = st.columns(2)
    a.plotly_chart(
        px.bar(
            table("splits"), x="split", y="rate", title="Subscription rate by split"
        ),
        use_container_width=True,
    )
    fig = px.scatter(
        table("reliability"),
        x="predicted",
        y="observed",
        size="n",
        color="model",
        title="Reliability by score bin",
    )
    fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line_dash="dot")
    b.plotly_chart(fig, use_container_width=True)
    st.write("Paired 95% block intervals")
    st.dataframe(table("intervals"), hide_index=True)
    st.write("Validation leakage experiment")
    st.dataframe(table("diagnostic"), hide_index=True)
    st.write("Inference latency in milliseconds")
    st.dataframe(table("latency"), hide_index=True)
with explain:
    st.plotly_chart(
        px.bar(
            table("shap"),
            y="feature",
            x="importance",
            orientation="h",
            title="CatBoost · Mean absolute SHAP contribution in log odds",
        ),
        use_container_width=True,
    )
    st.caption("Associations in a fitted model do not establish causes.")
    st.write("Calibrated CatBoost by subgroup")
    st.dataframe(table("errors"), hide_index=True)
    st.write("Logistic coefficients after preprocessing")
    st.dataframe(table("coefficients"), hide_index=True)
