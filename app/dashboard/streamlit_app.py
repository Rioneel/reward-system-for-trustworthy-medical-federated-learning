"""
Streamlit Dashboard — Trustworthy Medical Federated Learning Reward System.

Pages:
  - Overview & project intro
  - Dataset summary
  - Run simulation
  - Client metrics
  - Fairness / bias charts
  - Contribution scores
  - Reward distribution
  - Download results
"""

import sys
from pathlib import Path

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.config import get_config, resolve_path

# ── Page config ──
st.set_page_config(
    page_title="Trustworthy Medical FL",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar navigation ──
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "Dataset Summary",
        "Run Simulation",
        "Client Metrics",
        "Fairness & Bias",
        "Contribution Scores",
        "Reward Distribution",
        "Download Results",
    ],
)

# ── Config ──
cfg = get_config()
results_dir = resolve_path(cfg.logging.results_dir)


# ═══════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════

def load_client_metrics() -> pd.DataFrame:
    path = results_dir / "metrics" / "client_metrics.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def load_global_metrics() -> list:
    path = results_dir / "metrics" / "global_metrics.json"
    if path.exists():
        return json.loads(path.read_text())
    return []


def load_reward_distribution() -> pd.DataFrame:
    path = results_dir / "rewards" / "reward_distribution.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def load_metadata() -> pd.DataFrame:
    path = resolve_path(cfg.data.metadata_csv)
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


# ═══════════════════════════════════════════════════════════
# PAGES
# ═══════════════════════════════════════════════════════════

if page == "Overview":
    st.title("Trustworthy Medical Federated Learning")
    st.subheader("Reward System for Privacy-Preserving Hospital Collaboration")

    st.markdown("""
    ### System Architecture

    This prototype simulates a **federated evaluation system** where multiple hospitals
    collaborate without sharing raw patient data:

    1. **Hospital Clients** — each hospital runs local inference using a pretrained DenseNet-121
    2. **Central Server** — aggregates predictions, evaluates fairness, scores contributions
    3. **Bias Evaluator** — measures AUROC disparity across sex and age subgroups
    4. **Contribution Evaluator** — Shapley-based and utility-based scoring
    5. **Reward Engine** — distributes rewards based on contribution and fairness

    ### Key Features
    - Privacy-preserving: raw images never leave the hospital
    - Fairness-aware: hospitals are incentivised to reduce bias
    - Transparent: all reward calculations are configurable and auditable
    - No training: uses pretrained DenseNet-121 for inference only
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("Hospitals", len(cfg.clients.hospital_ids))
    col2.metric("Simulation Rounds", cfg.federation.num_rounds)
    col3.metric("Reward Pool", f"${cfg.rewards.total_reward_pool:,.0f}")

    st.info("Navigate using the sidebar to explore results or run a new simulation.")


elif page == "Dataset Summary":
    st.title("Dataset Summary")

    meta = load_metadata()
    if meta.empty:
        st.warning("No metadata found. Run `python scripts/prepare_demo_data.py` to generate demo data.")
    else:
        st.success(f"Loaded {len(meta)} patient records")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Hospital Distribution")
            hospital_counts = meta["hospital_id"].value_counts()
            fig = px.bar(
                x=hospital_counts.index, y=hospital_counts.values,
                labels={"x": "Hospital", "y": "Patients"},
                color=hospital_counts.index,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Label Distribution")
            label_counts = meta["label"].value_counts()
            fig = px.pie(
                values=label_counts.values,
                names=["Negative", "Positive"] if 0 in label_counts.index else label_counts.index,
            )
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)

        with col3:
            st.subheader("Sex Distribution")
            sex_counts = meta["sex"].value_counts()
            fig = px.pie(values=sex_counts.values, names=sex_counts.index)
            st.plotly_chart(fig, use_container_width=True)

        with col4:
            st.subheader("Age Distribution")
            fig = px.histogram(meta, x="age", nbins=20, color="hospital_id")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Raw Data Preview")
        st.dataframe(meta.head(20))


elif page == "Run Simulation":
    st.title("Run Federated Simulation")

    st.markdown("""
    This will run the full federated evaluation:
    1. Load hospital data partitions
    2. Run DenseNet-121 inference per hospital
    3. Aggregate and evaluate globally
    4. Compute bias, contributions, and rewards
    """)

    num_rounds = st.slider("Number of rounds", 1, 10, cfg.federation.num_rounds)

    if st.button("Run Simulation", type="primary"):
        with st.spinner("Running federated simulation..."):
            try:
                from core.logging import setup_logging
                from fl.simulation import FederatedSimulation

                setup_logging()
                config = get_config()
                config.federation.num_rounds = num_rounds

                sim = FederatedSimulation(config)
                sim.initialise()

                progress = st.progress(0)
                status_text = st.empty()

                for r in range(1, num_rounds + 1):
                    status_text.text(f"Running round {r}/{num_rounds}...")
                    sim.run_round(r)
                    progress.progress(r / num_rounds)

                st.success(f"Simulation complete! {num_rounds} rounds executed.")
                summary = sim.get_results_summary()
                if summary.get("latest"):
                    latest = summary["latest"]
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Global AUROC", f"{latest['global_metrics'].get('auroc', 0):.4f}")
                    col2.metric("Overall Bias", f"{latest['bias']['overall']:.4f}")
                    col3.metric("Total Reward", f"${latest['total_reward_distributed']:.0f}")

            except FileNotFoundError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Simulation failed: {e}")
                import traceback
                st.code(traceback.format_exc())


elif page == "Client Metrics":
    st.title("Client Metrics")

    df = load_client_metrics()
    if df.empty:
        st.warning("No client metrics found. Run a simulation first.")
    else:
        # Show latest round
        latest_round = df["round"].max()
        st.info(f"Showing results from round {latest_round}")
        latest = df[df["round"] == latest_round]

        st.subheader("Metrics Table")
        st.dataframe(latest, use_container_width=True)

        st.subheader("AUROC by Client")
        if "auroc" in latest.columns:
            fig = px.bar(
                latest, x="client_id", y="auroc",
                color="client_id", range_y=[0, 1],
            )
            fig.add_hline(y=0.5, line_dash="dash", line_color="red",
                         annotation_text="Random baseline")
            st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            if "f1" in latest.columns:
                st.subheader("F1 Score by Client")
                fig = px.bar(latest, x="client_id", y="f1", color="client_id")
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            if "calibration_error" in latest.columns:
                st.subheader("Calibration Error by Client")
                fig = px.bar(latest, x="client_id", y="calibration_error", color="client_id")
                st.plotly_chart(fig, use_container_width=True)


elif page == "Fairness & Bias":
    st.title("Fairness & Bias Analysis")

    rewards_df = load_reward_distribution()
    global_metrics = load_global_metrics()

    if not global_metrics:
        st.warning("No results available. Run a simulation first.")
    else:
        latest = global_metrics[-1]
        st.metric("Overall Bias Score", f"{latest.get('bias_overall', 0):.4f}")

        # Load plot images if they exist
        plots_dir = results_dir / "plots"

        col1, col2 = st.columns(2)

        bias_img = plots_dir / "bias_gaps.png"
        if bias_img.exists():
            with col1:
                st.subheader("Bias Gaps by Client")
                st.image(str(bias_img))

        fairness_img = plots_dir / "reward_vs_fairness.png"
        if fairness_img.exists():
            with col2:
                st.subheader("Reward vs Fairness")
                st.image(str(fairness_img))

        # Round progression
        if len(global_metrics) > 1:
            st.subheader("Bias Across Rounds")
            prog_df = pd.DataFrame(global_metrics)
            fig = px.line(prog_df, x="round", y="bias_overall",
                         markers=True, title="Overall Bias by Round")
            st.plotly_chart(fig, use_container_width=True)


elif page == "Contribution Scores":
    st.title("Contribution Scores")

    rewards_df = load_reward_distribution()
    if rewards_df.empty:
        st.warning("No results available. Run a simulation first.")
    else:
        latest_round = rewards_df["round"].max()
        latest = rewards_df[rewards_df["round"] == latest_round]

        if "contribution_score" in latest.columns:
            st.subheader("Contribution Breakdown")
            fig = px.pie(
                latest, values="contribution_score", names="client_id",
                title="Contribution Share",
                hole=0.4,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Contribution Scores Table")
            st.dataframe(
                latest[["client_id", "contribution_score"]].sort_values(
                    "contribution_score", ascending=False
                ),
                use_container_width=True,
            )

        # Show plot if exists
        contrib_img = results_dir / "plots" / "contribution_scores.png"
        if contrib_img.exists():
            st.image(str(contrib_img))


elif page == "Reward Distribution":
    st.title("Reward Distribution")

    rewards_df = load_reward_distribution()
    if rewards_df.empty:
        st.warning("No results available. Run a simulation first.")
    else:
        latest_round = rewards_df["round"].max()
        latest = rewards_df[rewards_df["round"] == latest_round]

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Reward Allocation")
            if "final_reward" in latest.columns:
                fig = px.bar(
                    latest.sort_values("final_reward", ascending=True),
                    x="final_reward", y="client_id",
                    orientation="h", color="client_id",
                    title="Final Rewards per Hospital",
                )
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Reward Breakdown")
            breakdown_cols = [c for c in latest.columns
                            if c not in ("round", "client_id", "contribution_score")]
            if breakdown_cols:
                melt = latest.melt(
                    id_vars=["client_id"], value_vars=breakdown_cols,
                    var_name="Component", value_name="Amount",
                )
                fig = px.bar(
                    melt, x="client_id", y="Amount", color="Component",
                    barmode="group", title="Reward Components",
                )
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Detailed Rewards Table")
        st.dataframe(latest, use_container_width=True)

        # Show formula
        with st.expander("Reward Formula"):
            st.markdown(f"""
            **Configuration:**
            - Total Reward Pool: `${cfg.rewards.total_reward_pool:,.0f}`
            - Base Reward Weight: `{cfg.rewards.base_reward_weight}`
            - Fairness Bonus Weight: `{cfg.rewards.fairness_bonus_weight}`
            - Reliability Weight: `{cfg.rewards.reliability_weight}`

            **Formula:**
            ```
            base_reward = (contribution_i / sum_contributions) * pool * base_weight
            fairness_bonus = (1 - bias_i) * pool * fairness_weight / N
            reliability_factor = reliability_i (0 to 1)
            final_reward = (base_reward + fairness_bonus) * reliability_factor
            ```
            """)


elif page == "Download Results":
    st.title("Download Results")

    st.markdown("Download simulation outputs in various formats.")

    col1, col2 = st.columns(2)

    with col1:
        # Client metrics CSV
        csv_path = results_dir / "metrics" / "client_metrics.csv"
        if csv_path.exists():
            st.download_button(
                "Download Client Metrics (CSV)",
                data=csv_path.read_text(),
                file_name="client_metrics.csv",
                mime="text/csv",
            )
        else:
            st.info("Client metrics CSV not available yet.")

        # Reward CSV
        reward_csv = results_dir / "rewards" / "reward_distribution.csv"
        if reward_csv.exists():
            st.download_button(
                "Download Reward Distribution (CSV)",
                data=reward_csv.read_text(),
                file_name="reward_distribution.csv",
                mime="text/csv",
            )
        else:
            st.info("Reward distribution CSV not available yet.")

    with col2:
        # Global metrics JSON
        json_path = results_dir / "metrics" / "global_metrics.json"
        if json_path.exists():
            st.download_button(
                "Download Global Metrics (JSON)",
                data=json_path.read_text(),
                file_name="global_metrics.json",
                mime="application/json",
            )
        else:
            st.info("Global metrics JSON not available yet.")

        # Report
        report_path = results_dir / "reports" / "final_report.md"
        if report_path.exists():
            st.download_button(
                "Download Final Report (Markdown)",
                data=report_path.read_text(),
                file_name="final_report.md",
                mime="text/markdown",
            )
        else:
            st.info("Final report not available yet.")

    # Show report preview
    report_path = results_dir / "reports" / "final_report.md"
    if report_path.exists():
        with st.expander("Preview Report"):
            st.markdown(report_path.read_text())
