"""
Main entry point for the Trustworthy Medical FL system.

Usage:
    python run.py --mode api          # Start FastAPI server
    python run.py --mode dashboard    # Start Streamlit dashboard
    python run.py --mode simulate     # Run simulation directly
    python run.py --mode all          # Start both API and dashboard
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_simulation():
    """Run the federated simulation directly."""
    from core.config import get_config
    from core.logging import setup_logging
    from fl.simulation import FederatedSimulation

    setup_logging()
    config = get_config()

    sim = FederatedSimulation(config)
    sim.initialise()
    results = sim.run_all_rounds()

    print(f"\nSimulation complete -- {len(results)} rounds")
    summary = sim.get_results_summary()
    if summary.get("latest"):
        latest = summary["latest"]
        print(f"  Global AUROC: {latest.get('global_metrics', {}).get('auroc', 'N/A'):.4f}")
        print(f"  Overall Bias: {latest.get('bias', {}).get('overall', 'N/A'):.4f}")
        print(f"  Total Reward: {latest.get('total_reward_distributed', 0):.2f}")


def run_api():
    """Start the FastAPI server."""
    import uvicorn
    from core.config import get_config

    cfg = get_config()
    uvicorn.run(
        "app.api.main:app",
        host=cfg.api.host,
        port=cfg.api.port,
        reload=cfg.api.reload,
    )


def run_dashboard():
    """Start the Streamlit dashboard."""
    dashboard_path = PROJECT_ROOT / "app" / "dashboard" / "streamlit_app.py"
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(dashboard_path),
        "--server.port", "8501",
        "--server.headless", "true",
    ])


def run_all():
    """Start API server and dashboard together."""
    import threading
    api_thread = threading.Thread(target=run_api, daemon=True)
    api_thread.start()
    print("API server started on http://localhost:8000")
    print("Starting dashboard...")
    run_dashboard()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trustworthy Medical FL — Reward System",
    )
    parser.add_argument(
        "--mode",
        choices=["simulate", "api", "dashboard", "all"],
        default="simulate",
        help="Run mode (default: simulate)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config YAML file",
    )
    args = parser.parse_args()

    # Load custom config if specified
    if args.config:
        from core.config import load_config
        _cfg = load_config(args.config)

    mode_map = {
        "simulate": run_simulation,
        "api": run_api,
        "dashboard": run_dashboard,
        "all": run_all,
    }
    mode_map[args.mode]()
