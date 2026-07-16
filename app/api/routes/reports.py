"""
Report endpoints — download results as CSV/JSON.
"""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from core.config import get_config, resolve_path

router = APIRouter()


@router.get("/download/csv")
async def download_csv():
    """Download client metrics as CSV."""
    cfg = get_config()
    csv_path = resolve_path(cfg.logging.results_dir) / "metrics" / "client_metrics.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="No metrics CSV found. Run a simulation first.")
    return FileResponse(
        str(csv_path),
        media_type="text/csv",
        filename="client_metrics.csv",
    )


@router.get("/download/json")
async def download_json():
    """Download global metrics as JSON."""
    cfg = get_config()
    json_path = resolve_path(cfg.logging.results_dir) / "metrics" / "global_metrics.json"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="No metrics JSON found. Run a simulation first.")
    data = json.loads(json_path.read_text())
    return JSONResponse(content=data)


@router.get("/download/rewards")
async def download_rewards():
    """Download reward distribution as CSV."""
    cfg = get_config()
    csv_path = resolve_path(cfg.logging.results_dir) / "rewards" / "reward_distribution.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="No rewards CSV found. Run a simulation first.")
    return FileResponse(
        str(csv_path),
        media_type="text/csv",
        filename="reward_distribution.csv",
    )


@router.get("/download/report")
async def download_report():
    """Download the final markdown report."""
    cfg = get_config()
    report_path = resolve_path(cfg.logging.results_dir) / "reports" / "final_report.md"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="No report found. Run a simulation first.")
    return FileResponse(
        str(report_path),
        media_type="text/markdown",
        filename="final_report.md",
    )
