"""
JOBNOVA Part 2 – Job Source Agent API Server
=============================================
Run:   uvicorn server:app --reload --port 8001

Endpoints:
  POST /api/job-source/single   – one LinkedIn URL
  POST /api/job-source/batch    – list of LinkedIn URLs
  GET  /api/job-source/health   – liveness check
"""

import logging
import os
from typing import Optional
from dotenv import load_dotenv

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(dotenv_path=os.path.join(_root, ".env.local"))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from job_source_agent import run_pipeline, run_batch, JobSourceResult

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="JOBNOVA Job Source Agent",
    version="1.0.0",
    description="Pipeline: LinkedIn listing → career page → open position",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ──────────────────────────────────────────────────────────────────

class SingleRequest(BaseModel):
    linkedin_url: str

    class Config:
        json_schema_extra = {
            "example": {
                "linkedin_url": "https://www.linkedin.com/jobs/view/1234567890"
            }
        }


class BatchRequest(BaseModel):
    linkedin_urls: list[str]
    max_concurrency: int = 5


class JobSourceResponse(BaseModel):
    company_name: str
    company_website: str
    career_page_url: str
    open_position_url: str
    status: str
    stage_reached: int
    error: Optional[str]
    csv_row: str          # "company_name,career_page_url,open_position_url"


def _to_response(r: JobSourceResult) -> JobSourceResponse:
    return JobSourceResponse(
        company_name=r.company_name,
        company_website=r.company_website,
        career_page_url=r.career_page_url,
        open_position_url=r.open_position_url,
        status=r.status,
        stage_reached=r.stage_reached,
        error=r.error,
        csv_row=r.to_csv_row(),
    )


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/api/job-source/health")
async def health():
    return {"status": "ok", "service": "jobnova-job-source-agent"}


@app.post("/api/job-source/single", response_model=JobSourceResponse)
async def process_single(req: SingleRequest):
    """
    Process one LinkedIn job listing URL through the full pipeline.

    Returns company_name, career_page_url, open_position_url
    plus debug fields (status, stage_reached, error).
    """
    result = await run_pipeline(req.linkedin_url)
    return _to_response(result)


@app.post("/api/job-source/batch", response_model=list[JobSourceResponse])
async def process_batch(req: BatchRequest):
    """
    Process multiple LinkedIn job listing URLs concurrently.
    max_concurrency controls parallel requests (default 5).
    """
    if len(req.linkedin_urls) > 50:
        raise HTTPException(status_code=400, detail="Max 50 URLs per batch request.")
    results = await run_batch(req.linkedin_urls, req.max_concurrency)
    return [_to_response(r) for r in results]