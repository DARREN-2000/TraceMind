import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="TraceMind Dashboard", layout="wide")

BASE_URL = st.sidebar.text_input("Backend URL", "http://localhost:8000")
trace_id = st.sidebar.number_input("Trace ID", min_value=1, step=1, value=1)

st.title("TraceMind — LLM Reasoning Trace & Evaluation")


def fetch(endpoint: str):
    resp = requests.get(f"{BASE_URL}{endpoint}", timeout=30)
    resp.raise_for_status()
    return resp.json()


col1, col2, col3 = st.columns(3)
try:
    summary = fetch("/analytics/summary")
    col1.metric("Total Traces", summary["total_traces"])
    col2.metric("Avg Hallucination", f"{summary['avg_hallucination']:.3f}")
    col3.metric("Avg Confidence", f"{summary['avg_confidence']:.3f}")
except Exception as exc:  # noqa: BLE001
    st.error(f"Cannot reach backend summary endpoint: {exc}")

st.subheader("Model Comparison")
try:
    comparison = fetch("/analytics/model-comparison")
    if comparison:
        df = pd.DataFrame(comparison)
        st.dataframe(df, use_container_width=True)
        st.bar_chart(df.set_index("model")[["quality", "confidence"]])
    else:
        st.info("No model comparison data yet.")
except Exception as exc:  # noqa: BLE001
    st.warning(f"Model comparison unavailable: {exc}")

st.subheader("Hallucination & Failure Trends")
try:
    patterns = fetch("/analytics/failure-patterns")
    pattern_df = pd.DataFrame(patterns.get("patterns", []))
    if not pattern_df.empty:
        st.bar_chart(pattern_df.set_index("tag")["count"])
    else:
        st.info("No failure patterns available.")
except Exception as exc:  # noqa: BLE001
    st.warning(f"Failure pattern endpoint unavailable: {exc}")

st.subheader(f"Reasoning Graph — Trace #{trace_id}")
try:
    trace = fetch(f"/traces/{trace_id}")
    nodes = trace["steps"]
    graph_lines = ["digraph G {", "rankdir=LR;"]
    for step in nodes:
        label = f"{step['step_id']}:{step['step_type']}\\n{step['description'][:80]}"
        graph_lines.append(f'n{step["step_id"]} [shape=box,label="{label}"];')
    for left, right in zip(nodes, nodes[1:]):
        graph_lines.append(f'n{left["step_id"]} -> n{right["step_id"]};')
    graph_lines.append("}")
    st.graphviz_chart("\n".join(graph_lines))

    st.subheader("Trace Evaluation")
    eval_df = pd.DataFrame(trace["evaluations"])
    st.dataframe(eval_df, use_container_width=True)

    st.subheader("Step-by-step")
    st.dataframe(pd.DataFrame(nodes), use_container_width=True)
except Exception as exc:  # noqa: BLE001
    st.info(f"Trace visualization unavailable: {exc}")

st.subheader("Anomaly Detection")
try:
    anomalies = fetch("/analytics/anomalies")
    if anomalies:
        st.dataframe(pd.DataFrame(anomalies), use_container_width=True)
    else:
        st.success("No anomalies currently detected.")
except Exception as exc:  # noqa: BLE001
    st.warning(f"Anomaly endpoint unavailable: {exc}")
