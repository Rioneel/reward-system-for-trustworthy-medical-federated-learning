# Trustworthy Medical Federated Learning — Reward System

A working prototype of a **federated evaluation and reward system** for medical imaging. Multiple simulated hospital clients run local inference using a pretrained DenseNet-121, while a central server evaluates contributions, measures fairness/bias, and distributes rewards.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  NIH_Hospital│     │CheXpert_Clinic│    │MIMIC_Medical │     │Regional_Health│
│              │     │               │    │              │     │               │
│ Local Data   │     │ Local Data    │    │ Local Data   │     │ Local Data    │
│ DenseNet-121 │     │ DenseNet-121  │    │ DenseNet-121 │     │ DenseNet-121  │
│ Inference    │     │ Inference     │    │ Inference    │     │ Inference     │
└──────┬───────┘     └───────┬───────┘    └──────┬───────┘     └───────┬───────┘
       │  predictions/metrics │                   │                     │
       └──────────┬───────────┘───────────────────┘─────────────────────┘
                  ▼
        ┌─────────────────────┐
        │   Central Server    │
        │                     │
        │  ┌───────────────┐  │
        │  │Bias Evaluator │  │  AUROC per sex/age group
        │  └───────────────┘  │  disparity gap calculation
        │                     │
        │  ┌───────────────┐  │
        │  │ Contribution  │  │  Shapley values + utility scoring
        │  │  Evaluator    │  │
        │  └───────────────┘  │
        │                     │
        │  ┌───────────────┐  │
        │  │ Reward Engine │  │  contribution × fairness × reliability
        │  └───────────────┘  │
        └─────────────────────┘
```

## Key Features

- **Privacy-preserving**: raw images never leave the hospital client
- **Fairness-aware**: rewards incentivise reducing demographic bias
- **Shapley-based contribution**: mathematically grounded scoring
- **Transparent rewards**: configurable and auditable formulas
- **No training**: uses pretrained DenseNet-121 inference only
- **Demo-ready**: synthetic data generation included
- **Full dashboard**: Streamlit UI with charts and downloads

## Quick Start

### 1. Install dependencies

```bash
cd trustworthy_medical_fl
pip install -r requirements.txt
```

### 2. Generate demo data

```bash
python scripts/prepare_demo_data.py
```

This creates 500 synthetic patient records across 4 hospitals with sample grayscale images.

### 3. Run the simulation

```bash
python run.py --mode simulate
```

Or with more rounds:
```bash
python scripts/run_simulation.py --rounds 5
```

### 4. Start the dashboard

```bash
python run.py --mode dashboard
```

Open http://localhost:8501 in your browser.

### 5. Start the API

```bash
python run.py --mode api
```

API docs at http://localhost:8000/docs

### 6. Start both

```bash
python run.py --mode all
```

## Project Structure

```
trustworthy_medical_fl/
├── app/
│   ├── api/                    # FastAPI REST backend
│   │   ├── routes/
│   │   │   ├── health.py       # GET /health
│   │   │   ├── simulation.py   # POST /simulation/run, GET /simulation/status
│   │   │   ├── clients.py      # GET /clients, GET /clients/{id}
│   │   │   ├── rewards.py      # GET /rewards, GET /rewards/{id}
│   │   │   └── reports.py      # GET /reports/download/csv|json
│   │   └── main.py
│   └── dashboard/
│       └── streamlit_app.py    # Streamlit dashboard
├── core/
│   ├── config.py               # Pydantic config with YAML loading
│   └── logging.py              # Loguru structured logging
├── config/
│   └── default_config.yaml     # All tuneable parameters
├── data/
│   ├── demo/                   # Generated demo data
│   └── loaders/
│       ├── metadata_loader.py  # CSV loading, validation, partitioning
│       ├── image_dataset.py    # PyTorch Dataset with demo mode
│       └── preprocessing.py    # ImageNet transforms
├── models/
│   ├── densenet_wrapper.py     # DenseNet-121 inference wrapper
│   └── inference.py            # Batched inference runner
├── fl/
│   ├── clients/
│   │   └── hospital_client.py  # Simulated hospital client
│   ├── server/
│   │   └── central_server.py   # Central aggregation server
│   └── simulation.py           # Full simulation orchestrator
├── evaluation/
│   ├── metrics.py              # AUROC, F1, calibration, subgroup metrics
│   ├── bias_evaluator.py       # Sex/age fairness gap analysis
│   ├── contribution_evaluator.py # Shapley + utility scoring
│   └── plots.py                # Matplotlib chart generation
├── rewards/
│   └── reward_engine.py        # Reward distribution engine
├── tests/                      # Pytest test suite
├── scripts/
│   ├── prepare_demo_data.py    # Generate synthetic dataset
│   ├── run_simulation.py       # CLI simulation runner
│   ├── generate_report.py      # Markdown report generator
│   └── seed_results.py         # Seed sample results for dashboard
├── notebooks/                  # Jupyter analysis notebooks
├── results/                    # Output directory (auto-populated)
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
└── run.py                      # Main entry point
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/simulation/run` | Run federated simulation |
| GET | `/simulation/status` | Current simulation status |
| GET | `/simulation/results` | Latest results summary |
| GET | `/clients` | List all hospital clients |
| GET | `/clients/{client_id}` | Single client details |
| GET | `/rewards` | Reward distribution |
| GET | `/rewards/{client_id}` | Client reward breakdown |
| GET | `/reports/download/csv` | Download metrics CSV |
| GET | `/reports/download/json` | Download metrics JSON |
| GET | `/reports/download/rewards` | Download rewards CSV |
| GET | `/reports/download/report` | Download markdown report |

## Reward Formula

```
base_reward_i     = (contribution_i / sum_contributions) * pool * base_weight
fairness_bonus_i  = (1 - bias_i) * pool * fairness_weight / N
reliability_factor = clip(reliability_i, 0, 1)
final_reward_i    = (base_reward + fairness_bonus) * reliability_factor
```

## Contribution Scoring

**Utility method:**
```
score_i = w_perf * AUROC + w_fair * (1 - bias) + w_consist * (1 - pred_std) + w_quality * min(n/100, 1)
```

**Shapley method:**
Approximate Shapley values via permutation sampling. For each permutation, compute marginal contribution of adding a client to the ensemble.

**Hybrid method:**
```
final = 0.5 * normalize(utility) + 0.5 * normalize(shapley)
```

## Fairness Metrics

```
sex_gap   = |AUROC_male - AUROC_female|
age_gap   = max(AUROC_age) - min(AUROC_age)
overall_bias = (sex_gap + age_gap) / 2
utility   = global_auroc - lambda * bias_gap
```

## Configuration

Edit `config/default_config.yaml` to adjust:
- Number of hospitals and simulation rounds
- Contribution weights and method
- Reward pool size and distribution weights
- Fairness metric and bias penalty
- Age bins and protected attributes

## Docker

```bash
docker-compose up --build
```

## Make Commands

```bash
make install    # Install dependencies
make demo       # Generate demo data
make simulate   # Run simulation
make api        # Start API server
make dashboard  # Start dashboard
make all        # Start API + dashboard
make test       # Run tests
make report     # Generate report
make clean      # Clean generated files
```

## Future Improvements

- Plug in a medically-trained DenseNet-121 checkpoint (CheXpert, NIH)
- Support real chest X-ray datasets (NIH ChestX-ray14, CheXpert, MIMIC-CXR)
- Differential privacy for client submissions
- Multi-round adaptive contribution tracking
- Byzantine fault tolerance for malicious clients
- SQLite experiment tracking for historical comparison
- Federated gradient aggregation (FedAvg) for actual model training
- Multi-label classification (14 thoracic pathologies)
- Secure aggregation protocol
