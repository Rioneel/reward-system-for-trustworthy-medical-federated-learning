"""
Simulation endpoints — run and query the federated evaluation.
"""

import threading
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core.config import get_config
from fl.simulation import FederatedSimulation

router = APIRouter()

# ── Shared simulation state ──
_simulation: Optional[FederatedSimulation] = None
_sim_lock = threading.Lock()
_running = False


class SimulationRequest(BaseModel):
    num_rounds: Optional[int] = None
    demo_mode: Optional[bool] = True


class SimulationStatus(BaseModel):
    running: bool
    initialised: bool
    rounds_completed: int
    total_rounds: int


def _get_or_create_sim() -> FederatedSimulation:
    global _simulation
    if _simulation is None:
        _simulation = FederatedSimulation(get_config())
    return _simulation


@router.post("/run")
async def run_simulation(request: SimulationRequest) -> Dict[str, Any]:
    """
    Trigger a full federated simulation run.
    Returns the summary once complete.
    """
    global _running
    if _running:
        raise HTTPException(status_code=409, detail="Simulation already running")

    _running = True
    try:
        sim = _get_or_create_sim()
        if request.num_rounds:
            sim.cfg.federation.num_rounds = request.num_rounds

        sim.initialise()
        sim.run_all_rounds()

        return {
            "status": "completed",
            "summary": sim.get_results_summary(),
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {e}")
    finally:
        _running = False


@router.get("/status")
async def simulation_status() -> Dict[str, Any]:
    """Get current simulation status."""
    sim = _get_or_create_sim()
    return {
        "running": _running,
        **sim.get_status(),
    }


@router.get("/results")
async def simulation_results() -> Dict[str, Any]:
    """Get results from the most recent simulation."""
    sim = _get_or_create_sim()
    summary = sim.get_results_summary()
    if summary.get("status") == "no_results":
        raise HTTPException(status_code=404, detail="No simulation results available. Run a simulation first.")
    return summary
