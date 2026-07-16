"""
FastAPI application — exposes the federated simulation system via REST API.
"""

import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from core.logging import setup_logging
from app.api.routes import health, simulation, clients, rewards, reports

setup_logging()

app = FastAPI(
    title="Trustworthy Medical FL — Reward System",
    description=(
        "Federated evaluation and reward simulation for medical imaging. "
        "Evaluates hospital contributions, measures bias/fairness, "
        "and distributes rewards based on trustworthiness."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS for dashboard / frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route modules
app.include_router(health.router, tags=["Health"])
app.include_router(simulation.router, prefix="/simulation", tags=["Simulation"])
app.include_router(clients.router, prefix="/clients", tags=["Clients"])
app.include_router(rewards.router, prefix="/rewards", tags=["Rewards"])
app.include_router(reports.router, prefix="/reports", tags=["Reports"])
