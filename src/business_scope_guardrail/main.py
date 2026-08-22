import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
import uvicorn

from .config import settings
from .schemas import (
    ClassifyRequest,
    ClassifyResponse,
    HealthResponse,
    ProfileCreateRequest,
    ProfileResponse,
    ProfileListResponse
)
from .model_manager import model_manager
from .classifier import scope_classifier
from .profiles.registry import profile_registry
from .memory import get_process_rss_mb

logging.basicConfig(
    level=settings.LOG_LEVEL.upper(),
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
)
logger = logging.getLogger("business_scope_guardrail.api")

_start_time = time.time()

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing BusinessScopeGuardrail service...")
    model_manager.start_idle_monitor()
    yield
    logger.info("Shutting down BusinessScopeGuardrail service...")
    model_manager.stop_idle_monitor()
    model_manager.unload()

app = FastAPI(
    title="BusinessScopeGuardrail",
    description="Domain-Agnostic CPU-optimized scope classifier with Dynamic Prototype and SetFit backends.",
    version="1.1.0",
    lifespan=lifespan
)

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint reporting uptime, RSS memory, loaded status,
    and registered domain profiles and SetFit heads.
    """
    uptime = time.time() - _start_time
    profiles = profile_registry.list_profiles()
    setfit_heads = scope_classifier.setfit_engine.list_available_heads()

    return HealthResponse(
        status="healthy",
        version="1.1.0",
        model_loaded=model_manager.is_loaded(),
        idle_seconds=round(model_manager.idle_seconds(), 2),
        idle_timeout=settings.BUSINESS_SCOPE_IDLE_TIMEOUT,
        rss_mb=round(get_process_rss_mb(), 2),
        uptime_seconds=round(uptime, 2),
        registered_profiles=len(profiles),
        registered_setfit_heads=len(setfit_heads)
    )

@app.post("/classify", response_model=ClassifyResponse)
async def classify_scope(request: ClassifyRequest):
    """
    Classify input text or conversation dialogue into candidate labels.
    Supports dynamic scope description, custom anchor examples, registered profile IDs,
    or specialized SetFit classification heads.
    """
    try:
        label, conf, scores, latency_ms, was_loaded, engine_type = scope_classifier.classify(
            text=request.text,
            business_scope=request.business_scope,
            profile_id=request.profile_id,
            examples=request.examples,
            setfit_model_id=request.setfit_model_id,
            candidate_labels=request.candidate_labels,
            messages=request.messages,
            context_turns=settings.BUSINESS_SCOPE_CONTEXT_TURNS
        )

        return ClassifyResponse(
            label=label,
            confidence=round(conf, 4),
            model=settings.BUSINESS_SCOPE_MODEL_NAME,
            engine=engine_type,
            latency_ms=round(latency_ms, 2),
            model_loaded=was_loaded,
            scores={k: round(v, 4) for k, v in scores.items()}
        )
    except Exception as e:
        logger.error(f"Error classifying request: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Classification error: {str(e)}"
        )

# --- Profile Management Endpoints ---

@app.get("/profiles", response_model=ProfileListResponse)
async def list_profiles():
    """List all registered business domain profiles."""
    profiles = profile_registry.list_profiles()
    return ProfileListResponse(
        profiles=[
            ProfileResponse(
                id=p["id"],
                name=p["name"],
                business_scope=p["business_scope"],
                examples=p.get("examples", {}),
                setfit_model_id=p.get("setfit_model_id")
            )
            for p in profiles
        ],
        total=len(profiles)
    )

@app.get("/profiles/{profile_id}", response_model=ProfileResponse)
async def get_profile(profile_id: str):
    """Get a specific business domain profile by ID."""
    p = profile_registry.get_profile(profile_id)
    if not p:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Profile '{profile_id}' not found."
        )
    return ProfileResponse(
        id=p["id"],
        name=p["name"],
        business_scope=p["business_scope"],
        examples=p.get("examples", {}),
        setfit_model_id=p.get("setfit_model_id")
    )

@app.post("/profiles", response_model=ProfileResponse, status_code=status.HTTP_201_CREATED)
async def create_or_update_profile(profile: ProfileCreateRequest):
    """Register or update a business domain profile dynamically."""
    saved = profile_registry.register_profile(
        profile_id=profile.id,
        name=profile.name,
        business_scope=profile.business_scope,
        examples=profile.examples,
        setfit_model_id=profile.setfit_model_id
    )
    return ProfileResponse(
        id=saved["id"],
        name=saved["name"],
        business_scope=saved["business_scope"],
        examples=saved.get("examples", {}),
        setfit_model_id=saved.get("setfit_model_id")
    )

@app.delete("/profiles/{profile_id}")
async def delete_profile(profile_id: str):
    """Delete a business domain profile."""
    success = profile_registry.delete_profile(profile_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Profile '{profile_id}' not found."
        )
    return {"status": "deleted", "profile_id": profile_id}

@app.get("/setfit/models")
async def list_setfit_models():
    """List available specialized SetFit classification heads."""
    return {"models": scope_classifier.setfit_engine.list_available_heads()}

@app.post("/admin/unload")
async def manual_unload():
    """Manually unload model and reclaim process memory."""
    rss_before = get_process_rss_mb()
    model_manager.unload()
    rss_after = get_process_rss_mb()
    return JSONResponse(content={
        "status": "unloaded",
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "freed_mb": round(max(0.0, rss_before - rss_after), 2)
    })

def run():
    uvicorn.run(
        "business_scope_guardrail.main:app",
        host=settings.HOST,
        port=settings.PORT,
        log_level=settings.LOG_LEVEL.lower()
    )

if __name__ == "__main__":
    run()
