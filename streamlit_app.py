import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Drop unnamed/index-like columns if present
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed")]
    if "" in df.columns:
        df = df.drop(columns=[""])

    # Ensure expected columns exist
    required_cols = {"src", "prompt", "participant", "target", "predicted"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV missing required columns: {', '.join(sorted(missing))}. Found: {list(df.columns)}"
        )

    # Coerce numeric columns
    for col in ["target", "predicted"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Ensure response column exists for hover text
    if "response" not in df.columns:
        df["response"] = ""

    return df


def render_app() -> None:
    st.set_page_config(page_title="AI vs Human Scatter", layout="wide")
    st.title("Interactive Scatter: Human Target vs AI Predicted")

    # Resolve CSV path relative to this file
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "AI_Labelled_With_Response.csv"

    try:
        df = load_data(data_path)
    except Exception as e:
        st.error(f"Failed to load data from {data_path}: {e}")
        st.stop()

    # Sidebar filters
    st.sidebar.header("Filters")
    all_src = sorted([s for s in df["src"].dropna().unique().tolist()])
    all_prompts = sorted([p for p in df["prompt"].dropna().unique().tolist()])

    selected_src = st.sidebar.multiselect(
        "Study (src)", options=all_src, default=all_src
    )
    selected_prompts = st.sidebar.multiselect(
        "Prompt", options=all_prompts, default=all_prompts
    )

    show_trendline = st.sidebar.checkbox("Show OLS trendline", value=False)
    facet_by_prompt = st.sidebar.checkbox("Facet by prompt", value=False)

    # Filter data
    filtered = df[df["src"].isin(selected_src) & df["prompt"].isin(selected_prompts)].copy()

    st.caption(
        f"Showing {len(filtered):,} of {len(df):,} rows | src: {len(selected_src)} selected | prompts: {len(selected_prompts)} selected"
    )

    if filtered.empty:
        st.warning("No data matches your current filters.")
        st.stop()

    # Build scatter
    trendline = "ols" if show_trendline else None
    hover_cols = [
        "response",
        "participant",
        "src",
        "prompt",
        "model" if "model" in filtered.columns else None,
        "id" if "id" in filtered.columns else None,
    ]
    hover_cols = [c for c in hover_cols if c is not None]

    labels = {
        "target": "Human target",
        "predicted": "AI predicted",
        "prompt": "Prompt",
        "src": "Study",
    }

    if facet_by_prompt:
        fig = px.scatter(
            filtered,
            x="target",
            y="predicted",
            color="prompt",
            hover_data=hover_cols,
            labels=labels,
            trendline=trendline,
            facet_col="prompt",
            facet_col_wrap=3,
            height=700,
        )
    else:
        fig = px.scatter(
            filtered,
            x="target",
            y="predicted",
            color="prompt",
            hover_data=hover_cols,
            labels=labels,
            trendline=trendline,
            height=650,
        )

    fig.update_traces(marker=dict(size=8, opacity=0.8))
    fig.update_layout(legend_title_text="Prompt")

    # Diagonal y=x reference line
    if not filtered[["target", "predicted"]].dropna().empty:
        min_val = float(pd.concat([filtered["target"], filtered["predicted"]]).min())
        max_val = float(pd.concat([filtered["target"], filtered["predicted"]]).max())
        fig.add_shape(
            type="line",
            x0=min_val,
            y0=min_val,
            x1=max_val,
            y1=max_val,
            line=dict(color="gray", width=1, dash="dash"),
        )

    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Data preview"):
        st.dataframe(
            filtered[[c for c in ["src", "prompt", "participant", "target", "predicted", "response"] if c in filtered.columns]].head(50),
            use_container_width=True,
        )


if __name__ == "__main__":
    # Allow running as a plain script for quick smoke-testing of data loading
    if st.runtime.exists():
        render_app()
    else:
        csv_path = Path(__file__).resolve().parent / "AI_Labelled_With_Response.csv"
        data = load_data(csv_path)
        print(data.head())


