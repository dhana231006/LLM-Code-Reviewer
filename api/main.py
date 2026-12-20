"""
FastAPI Backend for LLM Hallucination Firewall.
Provides a RESTful interface to the FirewallService.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import uvicorn
from contextlib import asynccontextmanager

from services.firewall_service import get_firewall_service, FirewallResponse
from utils.logger import logger

# ──────────────────────────────────────────────
# Lifespan Management (Startup/Shutdown)
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup and shutdown events."""
    logger.info("Starting up LLM Hallucination Firewall API...")
    
    # Pre-load embedding model to share across requests
    # Note: In a production environment with many workers, 
    # this might be handled differently (e.g. separate embedding service).
    try:
        logger.info("Initializing embedding model...")
        embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        # Initialize service instance
        get_firewall_service(embed_model=embed_model)
        logger.success("API initialization complete.")
    except Exception as e:
        logger.error(f"Failed to initialize embedding model: {e}")
        # We continue, service will try to load it lazily if needed
        
    yield
    
    logger.info("Shutting down API...")


# ──────────────────────────────────────────────
# API Initialization
# ──────────────────────────────────────────────

app = FastAPI(
    title="LLM Hallucination Firewall API",
    description="REST API for verifying LLM responses against grounded knowledge bases.",
    version="1.1.0",
    lifespan=lifespan
)

class VerifyRequest(BaseModel):
    query: str

@app.get("/")
async def root():
    return {"message": "LLM Hallucination Firewall API is active. Visit /docs for documentation."}

@app.post("/verify-response", response_model=FirewallResponse)
async def verify_response(request: VerifyRequest):
    """
    Process a query through the full hallucination firewall pipeline.
    """
    logger.info(f"API Request received: {request.query}")
    
    try:
        service = get_firewall_service()
        result = service.process_query(request.query)
        return result
    except Exception as e:
        logger.exception(f"Unhandled error in API: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal processing error")


# ──────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
