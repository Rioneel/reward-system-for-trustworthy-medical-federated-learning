"""
Client endpoints — query individual hospital client metrics.
"""

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

from app.api.routes.simulation import _get_or_create_sim

router = APIRouter()


@router.get("/")
async def list_clients() -> List[Dict[str, Any]]:
    """List all hospital clients and their summaries."""
    sim = _get_or_create_sim()
    if not sim.clients:
        return []
    return [client.get_summary() for client in sim.clients.values()]


@router.get("/{client_id}")
async def get_client(client_id: str) -> Dict[str, Any]:
    """Get detailed info for a specific hospital client."""
    sim = _get_or_create_sim()
    client = sim.clients.get(client_id)
    if client is None:
        raise HTTPException(status_code=404, detail=f"Client '{client_id}' not found")

    summary = client.get_summary()

    # Add latest bias info if we have round results
    if sim.round_results:
        latest = sim.round_results[-1]
        if client_id in latest.contribution_scores:
            summary["contribution_score"] = latest.contribution_scores[client_id]
        if client_id in latest.reward_report.reward_breakdown:
            summary["reward"] = latest.reward_report.reward_breakdown[client_id]

    return summary
