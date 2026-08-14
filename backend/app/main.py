"""FastAPI application for the AI-Powered Email Reply Generator.

Endpoints
---------
POST /generate   Generate a reply for an email thread.
POST /feedback   Record thumbs / star-rating feedback for a generation.
GET  /health     Liveness + configuration probe.
GET  /stats      Aggregate usage statistics.

Run (from the ``backend/`` directory)::

    uvicorn app.main:app --reload --port 8000

Set ``EMAIL_MOCK=1`` to run without a Groq API key (returns canned replies).
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import db, groq_client, prompts

load_dotenv()  # load backend/.env if present

DEFAULT_MODEL = os.environ.get("GROQ_MODEL_DEFAULT", groq_client.MODEL_LARGE)


def _mock_enabled() -> bool:
    return os.environ.get("EMAIL_MOCK", "0").strip() in ("1", "true", "True", "yes")


app = FastAPI(
    title="AI-Powered Email Reply Generator",
    description=(
        "Backend for a browser-extension research artefact that generates "
        "tone-controlled, anti-hallucination email replies via the Groq LLM API."
    ),
    version="1.0.0",
)

# CORS: allow all origins for local development / the unpacked extension.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    db.init_db()


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    email_text: str = Field(..., min_length=1, description="The source email thread text.")
    tone: str = Field("professional", description="One of the supported tones.")
    model: Optional[str] = Field(None, description="Groq model id; defaults to server default.")
    sender_name: Optional[str] = Field(None, description="Name of the person being replied to.")
    my_name: Optional[str] = Field(None, description="The user's name, used for the sign-off.")
    temperature: float = Field(0.3, ge=0.0, le=1.5)


class GenerateResponse(BaseModel):
    reply: str
    model: str
    latency_ms: float
    request_id: str
    mock: bool


class FeedbackRequest(BaseModel):
    request_id: str
    rating: Optional[int] = Field(None, ge=1, le=5)
    thumbs: Optional[str] = Field(None, description="'up' or 'down'")
    comment: Optional[str] = None


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_default": DEFAULT_MODEL,
        "mock": _mock_enabled(),
        "supported_models": groq_client.SUPPORTED_MODELS,
        "supported_tones": prompts.SUPPORTED_TONES,
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest) -> GenerateResponse:
    tone = req.tone if req.tone in prompts.SUPPORTED_TONES else "professional"
    model = groq_client.resolve_model(req.model, DEFAULT_MODEL)
    request_id = str(uuid.uuid4())

    start = time.perf_counter()
    if _mock_enabled():
        reply = prompts.mock_reply(req.email_text, tone, req.sender_name, req.my_name)
        model = f"MOCK:{model}"
        mock = True
    else:
        if not groq_client.has_api_key():
            raise HTTPException(
                status_code=503,
                detail=(
                    "GROQ_API_KEY is not configured. Set it in backend/.env, or run in "
                    "demo mode with EMAIL_MOCK=1. Get a free key at "
                    "https://console.groq.com/keys"
                ),
            )
        system_prompt = prompts.build_system_prompt()
        user_prompt = prompts.build_user_prompt(
            req.email_text, tone, req.sender_name, req.my_name
        )
        try:
            reply = await groq_client.chat_completion(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=req.temperature,
            )
        except groq_client.GroqError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        mock = False

    latency_ms = (time.perf_counter() - start) * 1000.0

    try:
        db.insert_request(
            request_id=request_id,
            model=model,
            tone=tone,
            email_text=req.email_text,
            reply=reply,
            latency_ms=latency_ms,
        )
    except Exception:
        # Persistence failure must not break the user-facing response.
        pass

    return GenerateResponse(
        reply=reply,
        model=model,
        latency_ms=round(latency_ms, 2),
        request_id=request_id,
        mock=mock,
    )


@app.post("/feedback")
def feedback(req: FeedbackRequest) -> dict:
    if req.rating is None and req.thumbs is None:
        raise HTTPException(status_code=400, detail="Provide at least a rating or thumbs value.")
    if req.thumbs is not None and req.thumbs not in ("up", "down"):
        raise HTTPException(status_code=400, detail="thumbs must be 'up' or 'down'.")
    db.insert_feedback(req.request_id, req.rating, req.thumbs, req.comment)
    return {"ok": True}


@app.get("/stats")
def stats() -> dict:
    return db.get_stats()
