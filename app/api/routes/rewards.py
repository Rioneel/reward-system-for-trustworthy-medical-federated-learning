"""
Reward endpoints — query reward distribution and breakdown.
"""

from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from app.api.routes.simulation import _get_or_create_sim

router = APIRouter()


@router.get("/")
async def get_rewards() -> Dict[str, Any]:
    """Get reward distribution from the latest round."""
    sim = _get_or_create_sim()
    if not sim.round_results:
        raise HTTPException(status_code=404, detail="No results available. Run a simulation first.")

    latest = sim.round_results[-1]
    return {
        "round": latest.round_num,
        "total_distributed": latest.reward_report.total_distributed,
        "reward_pool": sim.cfg.rewards.total_reward_pool,
        "breakdown": latest.reward_report.reward_breakdown,
        "contribution_scores": latest.contribution_scores,
    }


@router.get("/{client_id}")
async def get_client_reward(client_id: str) -> Dict[str, Any]:
    """Get reward details for a specific client."""
    sim = _get_or_create_sim()
    if not sim.round_results:
        raise HTTPException(status_code=404, detail="No results available")

    latest = sim.round_results[-1]
    breakdown = latest.reward_report.reward_breakdown.get(client_id)
    if breakdown is None:
        raise HTTPException(status_code=404, detail=f"No reward data for client '{client_id}'")

    return {
        "client_id": client_id,
        "round": latest.round_num,
        "contribution_score": latest.contribution_scores.get(client_id, 0),
        **breakdown,
    }
