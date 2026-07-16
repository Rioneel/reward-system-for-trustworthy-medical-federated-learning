"""
Configuration manager for the Trustworthy Medical FL system.
Loads YAML config and provides typed access to all settings.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field


# ── Project root is the trustworthy_medical_fl/ directory ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class DataConfig(BaseModel):
    metadata_csv: str = "data/demo/demo_metadata.csv"
    image_dir: str = "data/demo/sample_images"
    image_size: int = 224
    num_classes: int = 1
    demo_mode: bool = True
    demo_num_patients: int = 500
    demo_num_hospitals: int = 4


class ModelConfig(BaseModel):
    architecture: str = "densenet121"
    pretrained: bool = True
    weights: str = "IMAGENET1K_V1"
    medical_checkpoint: Optional[str] = None
    feature_dim: int = 1024
    device: str = "auto"


class FederationConfig(BaseModel):
    num_rounds: int = 3
    min_clients_per_round: int = 2
    aggregation_strategy: str = "weighted_average"


class ClientsConfig(BaseModel):
    hospital_ids: List[str] = [
        "NIH_Hospital", "CheXpert_Clinic", "MIMIC_Medical", "Regional_Health"
    ]
    batch_size: int = 32
    send_predictions: bool = True
    send_features: bool = False


class BiasConfig(BaseModel):
    protected_attributes: List[str] = ["sex", "age_group"]
    age_bins: List[int] = [0, 30, 50, 70, 120]
    age_labels: List[str] = ["Young", "Middle", "Senior", "Elderly"]
    fairness_metric: str = "auroc_gap"
    bias_lambda: float = 0.3


class ContributionConfig(BaseModel):
    method: str = "hybrid"
    shapley_num_permutations: int = 50
    utility_weights: Dict[str, float] = Field(default_factory=lambda: {
        "performance": 0.35,
        "fairness": 0.25,
        "consistency": 0.20,
        "data_quality": 0.20,
    })


class RewardsConfig(BaseModel):
    total_reward_pool: float = 10000.0
    base_reward_weight: float = 0.7
    fairness_bonus_weight: float = 0.2
    reliability_weight: float = 0.1
    noise_penalty_threshold: float = 0.15
    min_samples_threshold: int = 10
    reliability_penalty_factor: float = 0.5


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True


class DashboardConfig(BaseModel):
    port: int = 8501
    theme: str = "light"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_file: str = "results/logs/simulation.log"
    save_metrics: bool = True
    save_plots: bool = True
    results_dir: str = "results"


class AppConfig(BaseModel):
    """Top-level application configuration."""
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    federation: FederationConfig = FederationConfig()
    clients: ClientsConfig = ClientsConfig()
    bias: BiasConfig = BiasConfig()
    contribution: ContributionConfig = ContributionConfig()
    rewards: RewardsConfig = RewardsConfig()
    api: APIConfig = APIConfig()
    dashboard: DashboardConfig = DashboardConfig()
    logging: LoggingConfig = LoggingConfig()


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """Load configuration from YAML file, falling back to defaults."""
    if config_path is None:
        config_path = str(PROJECT_ROOT / "config" / "default_config.yaml")

    path = Path(config_path)
    if path.exists():
        with open(path, "r") as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}
        # Remove non-config keys
        raw.pop("project", None)
        return AppConfig(**raw)

    return AppConfig()


def resolve_path(relative: str) -> Path:
    """Resolve a config-relative path to an absolute path."""
    p = Path(relative)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


# ── Singleton config instance ──
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """Return the global config singleton, loading on first access."""
    global _config
    if _config is None:
        _config = load_config()
    return _config
