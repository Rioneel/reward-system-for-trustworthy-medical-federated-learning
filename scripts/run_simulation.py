#!/usr/bin/env python
"""
Run a full federated simulation from the command line.

Usage:
    python scripts/run_simulation.py
    python scripts/run_simulation.py --rounds 5
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.config import get_config
from core.logging import setup_logging
from fl.simulation import FederatedSimulation


def main():
    parser = argparse.ArgumentParser(description="Run federated evaluation simulation")
    parser.add_argument("--rounds", type=int, default=None, help="Number of rounds")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    args = parser.parse_args()

    setup_logging()

    if args.config:
        from core.config import load_config
        config = load_config(args.config)
    else:
        config = get_config()

    if args.rounds:
        config.federation.num_rounds = args.rounds

    sim = FederatedSimulation(config)
    sim.initialise()
    results = sim.run_all_rounds()

    # Print summary
    summary = sim.get_results_summary()
    print("\n" + "=" * 60)
    print("FEDERATED SIMULATION COMPLETE")
    print("=" * 60)

    if summary.get("latest"):
        latest = summary["latest"]
        gm = latest.get("global_metrics", {})
        bias = latest.get("bias", {})

        print(f"\nRounds completed: {len(results)}")
        print(f"Clients: {latest.get('num_clients', 0)}")
        print(f"\nGlobal Metrics:")
        print(f"  AUROC:       {gm.get('auroc', 'N/A'):.4f}")
        print(f"  Accuracy:    {gm.get('accuracy', 'N/A'):.4f}")
        print(f"  F1:          {gm.get('f1', 'N/A'):.4f}")
        print(f"\nFairness:")
        print(f"  Sex Gap:     {bias.get('sex_gap', 'N/A'):.4f}")
        print(f"  Age Gap:     {bias.get('age_gap', 'N/A'):.4f}")
        print(f"  Overall:     {bias.get('overall', 'N/A'):.4f}")

        print(f"\nContribution Scores:")
        for cid, score in latest.get("contribution_scores", {}).items():
            print(f"  {cid}: {score:.4f}")

        print(f"\nReward Distribution:")
        for cid, reward in latest.get("rewards", {}).items():
            print(f"  {cid}: ${reward:.2f}")

        print(f"\nTotal Distributed: ${latest.get('total_reward_distributed', 0):.2f}")

    print("\nResults saved to: results/")
    print("=" * 60)


if __name__ == "__main__":
    main()
