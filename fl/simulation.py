"""
Federated Simulation Manager — orchestrates the full FL workflow.

Ties together:
  - Data loading & hospital partitioning
  - Model initialisation
  - Hospital client creation
  - Round-by-round local inference + server aggregation
  - Result saving and plot generation
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from loguru import logger

from core.config import AppConfig, get_config, resolve_path
from data.loaders.image_dataset import MedicalImageDataset
from data.loaders.metadata_loader import load_metadata
from data.loaders.preprocessing import get_transforms
from fl.clients.hospital_client import ClientResult, HospitalClient
from fl.server.central_server import CentralServer, RoundResult
from models.densenet_wrapper import MedicalDenseNet


class FederatedSimulation:
    """
    End-to-end federated evaluation simulation.

    Flow per round:
      1. Each hospital client runs local inference on its partition
      2. Clients send result summaries to the central server
      3. Server aggregates, evaluates bias, scores contributions, allocates rewards
      4. Results are persisted and plots generated
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.cfg = config or get_config()
        self.model: Optional[MedicalDenseNet] = None
        self.clients: Dict[str, HospitalClient] = {}
        self.server: Optional[CentralServer] = None
        self.round_results: List[RoundResult] = []
        self._is_initialised = False

    def initialise(self) -> None:
        """
        Set up all components:
          - Load metadata and partition by hospital
          - Initialise pretrained model
          - Create hospital clients
          - Create central server
        """
        logger.info("═══ Initialising Federated Simulation ═══")

        # ── 1. Load & partition data ──
        metadata_path = resolve_path(self.cfg.data.metadata_csv)
        if not metadata_path.exists():
            logger.warning(
                "Metadata CSV not found at {}. Run `python scripts/prepare_demo_data.py` first.",
                metadata_path,
            )
            raise FileNotFoundError(
                f"Metadata CSV not found: {metadata_path}. "
                "Generate demo data with: python scripts/prepare_demo_data.py"
            )

        # load_metadata returns {hospital_id: DataFrame} already partitioned
        hospital_partitions = load_metadata(str(metadata_path))
        total_patients = sum(len(v) for v in hospital_partitions.values())
        logger.info("Loaded {} patients across {} hospitals",
                     total_patients, len(hospital_partitions))

        # ── 2. Initialise model ──
        self.model = MedicalDenseNet()
        logger.info("Pretrained model loaded on {}", self.model.device)

        # ── 3. Create clients ──
        transforms = get_transforms(self.cfg)["eval"]
        for hospital_id, partition_df in hospital_partitions.items():
            dataset = MedicalImageDataset(
                metadata=partition_df,
                config=self.cfg,
                split="eval",
                transform=transforms,
            )
            client = HospitalClient(hospital_id, dataset, self.model)
            self.clients[hospital_id] = client

        # ── 4. Create server ──
        self.server = CentralServer(self.cfg)
        self._is_initialised = True
        logger.info("Simulation initialised with {} clients", len(self.clients))

    def run_round(self, round_num: int) -> RoundResult:
        """Execute a single federated evaluation round."""
        if not self._is_initialised:
            self.initialise()

        logger.info("═══ Starting Round {} ═══", round_num)

        # Each client runs local inference
        client_results: Dict[str, ClientResult] = {}
        for cid, client in self.clients.items():
            result = client.run_local_inference(round_num)
            client_results[cid] = result

        # Server processes the round
        round_result = self.server.process_round(round_num, client_results)
        self.round_results.append(round_result)

        return round_result

    def run_all_rounds(self) -> List[RoundResult]:
        """Run the full simulation for all configured rounds."""
        if not self._is_initialised:
            self.initialise()

        num_rounds = self.cfg.federation.num_rounds
        logger.info("Running {} federated evaluation rounds", num_rounds)

        for r in range(1, num_rounds + 1):
            self.run_round(r)

        logger.info("═══ Simulation complete — {} rounds finished ═══", num_rounds)

        # Generate final report and plots
        self._generate_plots()
        self._generate_report()

        return self.round_results

    def _generate_plots(self) -> None:
        """Generate summary plots from all rounds."""
        try:
            from evaluation.plots import generate_all_plots
            plots_dir = resolve_path(self.cfg.logging.results_dir) / "plots"
            plots_dir.mkdir(parents=True, exist_ok=True)
            generate_all_plots(self.round_results, str(plots_dir))
            logger.info("Plots saved to {}", plots_dir)
        except Exception as e:
            logger.warning("Plot generation failed: {}", e)

    def _generate_report(self) -> None:
        """Generate a markdown summary report."""
        reports_dir = resolve_path(self.cfg.logging.results_dir) / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_path = reports_dir / "final_report.md"

        lines = [
            "# Federated Evaluation Report",
            "",
            f"**Rounds completed:** {len(self.round_results)}",
            f"**Clients:** {list(self.clients.keys())}",
            "",
        ]

        for rr in self.round_results:
            lines.append(f"## Round {rr.round_num}")
            lines.append(f"- Global AUROC: {rr.global_metrics.get('auroc', 'N/A'):.4f}")
            lines.append(f"- Global F1: {rr.global_metrics.get('f1', 'N/A'):.4f}")
            lines.append(f"- Bias (sex gap): {rr.bias_report.sex_gap:.4f}")
            lines.append(f"- Bias (age gap): {rr.bias_report.age_gap:.4f}")
            lines.append(f"- Overall bias: {rr.bias_report.overall_bias:.4f}")
            lines.append("")
            lines.append("### Contribution Scores")
            for cid, score in rr.contribution_scores.items():
                lines.append(f"- {cid}: {score:.4f}")
            lines.append("")
            lines.append("### Rewards")
            for cid, bd in rr.reward_report.reward_breakdown.items():
                lines.append(f"- {cid}: {bd.get('final', 0):.2f}")
            lines.append("")

        report_path.write_text("\n".join(lines))
        logger.info("Report saved to {}", report_path)

    def get_status(self) -> Dict[str, Any]:
        """Return current simulation status."""
        return {
            "initialised": self._is_initialised,
            "num_clients": len(self.clients),
            "rounds_completed": len(self.round_results),
            "total_rounds": self.cfg.federation.num_rounds,
            "clients": [c.get_summary() for c in self.clients.values()],
        }

    def get_results_summary(self) -> Dict[str, Any]:
        """Return full results across all rounds."""
        if not self.round_results:
            return {"status": "no_results"}

        return {
            "rounds": self.server.get_all_round_summaries() if self.server else [],
            "latest": self.server.get_latest_summary() if self.server else {},
        }
