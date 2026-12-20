"""
Firewall Service — The orchestration layer of the LLM Hallucination Firewall.
This service ties together the LLM, Claim Extraction, Retrieval, and Decision modules.
Designed to be used by both Streamlit UI and FastAPI.
"""

from typing import List, Optional
from pydantic import BaseModel, Field
import time

from core.llm_gateway import get_llm
from core.claim_extractor import ClaimExtractor
from core.retrieval import WikipediaRetriever
from core.decision import DecisionEngine
from utils.logger import logger, log_performance


# ──────────────────────────────────────────────
# Pydantic Schemas (Data Contract)
# ──────────────────────────────────────────────

class ClaimSchema(BaseModel):
    """Schema for a single verified claim."""
    claim: str
    category: str
    status: str
    similarity_score: float
    evidence: Optional[str] = None
    source: str

class FirewallResponse(BaseModel):
    """The final standardized output for the Firewall system."""
    query: str
    llm_response: str
    claims: List[ClaimSchema]
    confidence_score: float
    verdict: str
    explanation: str
    latency_ms: float


# ──────────────────────────────────────────────
# Firewall Service Implementation
# ──────────────────────────────────────────────

class FirewallService:
    """
    Central service to process queries through the Hallucination Firewall.
    """

    def __init__(self, embed_model=None):
        """
        Initialize the pipeline components.
        
        Args:
            embed_model: Optional pre-loaded sentence-transformer model.
                         If None, the retriever will handle its own loading.
        """
        logger.info("Initializing FirewallService...")
        self.llm = get_llm("gemini")
        self.extractor = ClaimExtractor(self.llm)
        self.retriever = WikipediaRetriever(model=embed_model)
        self.decision_engine = DecisionEngine()
        logger.success("FirewallService initialized successfully.")

    def is_llm_configured(self) -> bool:
        """Check if the underlying LLM provider is configured."""
        if hasattr(self.llm, "is_configured"):
            return self.llm.is_configured()
        return True

    def reconfigure_llm(self, api_key: str):
        """Update the LLM provider with a new API key."""
        logger.info("Reconfiguring LLM with new API key...")
        if hasattr(self.llm, "_configure"):
            self.llm._configure(api_key)
            logger.success("LLM reconfigured successfully.")
        else:
            logger.warning("LLM provider does not support dynamic reconfiguration.")

    @log_performance
    def process_query(self, query: str) -> FirewallResponse:
        """
        Process a user query through the full firewall pipeline.
        
        Workflow:
        1. Query LLM for raw response.
        2. Extract atomic claims.
        3. Retrieve evidence for each claim.
        4. Verify claims using semantic similarity.
        5. Generate final verdict and explanation.
        """
        start_time = time.time()
        logger.info(f"Processing new query: '{query}'")

        try:
            # Step 1: Generate Response
            logger.debug("Step 1: Generating LLM response...")
            llm_text = self.llm.generate(prompt=query)
            
            # Step 2: Extract Claims
            logger.debug("Step 2: Extracting factual claims...")
            extraction_result = self.extractor.extract(llm_text)
            claims = extraction_result.claims
            
            # Step 3 & 4: Retrieval and Verification
            logger.debug(f"Step 3/4: Verifying {len(claims)} claims...")
            for claim in claims:
                if claim.category == "opinion":
                    claim.status = "SKIPPED"
                    logger.debug(f"Skipping opinion: '{claim.claim[:50]}...'")
                    continue
                
                logger.debug(f"Verifying claim: '{claim.claim[:50]}...'")
                evidence = self.retriever.get_evidence(claim.claim)
                score, status = self.retriever.verify(claim.claim, evidence)
                
                # Update claim object
                claim.evidence = evidence
                claim.similarity_score = score
                claim.status = status

            # Step 5: Decision Engine
            logger.debug("Step 5: Running decision engine...")
            confidence_score, verdict, explanation = self.decision_engine.evaluate(claims)

            # Map to standard schema
            processed_claims = [
                ClaimSchema(
                    claim=c.claim,
                    category=c.category,
                    status=c.status,
                    similarity_score=c.similarity_score,
                    evidence=c.evidence,
                    source=c.source
                )
                for c in claims
            ]

            latency = (time.time() - start_time) * 1000
            
            response = FirewallResponse(
                query=query,
                llm_response=llm_text,
                claims=processed_claims,
                confidence_score=confidence_score,
                verdict=verdict,
                explanation=explanation,
                latency_ms=latency
            )

            logger.success(f"Pipeline complete. Verdict: {verdict} | Score: {confidence_score:.2f}")
            return response

        except Exception as e:
            error_msg = str(e)
            logger.exception(f"Pipeline failure: {error_msg}")
            
            # User-friendly explanation for common API errors
            friendly_explanation = f"Critical system failure: {error_msg}"
            if "429" in error_msg or "quota" in error_msg.lower():
                friendly_explanation = (
                    "⚠️ **API Rate Limit Exceeded**: You've reached the free tier quota for Gemini. "
                    "Please wait 30-60 seconds before trying again."
                )
            elif "503" in error_msg or "overloaded" in error_msg.lower():
                friendly_explanation = (
                    "☁️ **Provider Overloaded**: The AI service is currently busy. "
                    "Please retry in a few seconds."
                )
            
            # Return a safe "BLOCK" response on total failure
            return FirewallResponse(
                query=query,
                llm_response="Error during processing.",
                claims=[],
                confidence_score=0.0,
                verdict="BLOCK",
                explanation=friendly_explanation,
                latency_ms=(time.time() - start_time) * 1000
            )


# Singleton instance for the service (to be shared)
_service_instance = None

def get_firewall_service(embed_model=None):
    """Return a singleton instance of the FirewallService."""
    global _service_instance
    if _service_instance is None:
        _service_instance = FirewallService(embed_model=embed_model)
    return _service_instance
