"""
Decision Engine for LLM Hallucination Firewall.

Aggregates individual claim results into a final response-level verdict 
(ALLOW, WARN, BLOCK) using weighted scoring and ratio-based guardrails.
"""

from typing import List, Tuple
# Importing Claim type hint (circular import check handled by string ref if needed, 
# but here we can just use the object attributes)

class DecisionEngine:
    """
    Computes confidence scores and applies safety guardrails.
    """

    def __init__(self):
        # Configuration for scoring and weighting
        self.weights = {
            'numerical': 1.5,
            'factual': 1.0,
            'temporal': 1.0,
            'definition': 1.0,
            'opinion': 0.0  # Opinions are filtered out but here for completeness
        }
        
        self.status_scores = {
            'LIKELY TRUE': 1.0,
            'LOW EVIDENCE': 0.3,
            'NO EVIDENCE': 0.0,
            'SKIPPED': 0.0  # Not used in calculations
        }

        # Thresholds
        self.THRESHOLD_ALLOW = 0.75
        self.THRESHOLD_WARN = 0.40

        # Guardrail Ratios
        self.RATIO_NO_EVIDENCE_CAP = 0.3 # If >30% claims have no evidence -> WARN
        self.RATIO_LOW_EVIDENCE_CAP = 0.4 # If >40% claims have low evidence -> WARN

    def evaluate(self, claims: List) -> Tuple[float, str, str]:
        """
        Evaluate all claims and produce a verdict.
        
        Returns:
            score (float): Weighted confidence score (0.0 - 1.0)
            verdict (str): ALLOW, WARN, or BLOCK
            explanation (str): Human-readable reasoning logic
        """
        # Step 1: Filter verifiable claims
        verifiable_claims = [c for c in claims if c.category != "opinion" and c.status != "SKIPPED"]
        
        if not verifiable_claims:
            return 1.0, "ALLOW", "No verifiable factual claims detected in the response."

        # Step 2: Compute Weighted Score
        total_weighted_points = 0.0
        total_weight = 0.0
        
        for c in verifiable_claims:
            w = self.weights.get(c.category, 0.8)
            s = self.status_scores.get(c.status, 0.0)
            total_weighted_points += (s * w)
            total_weight += w
            
        avg_score = total_weighted_points / total_weight if total_weight > 0 else 0.0
        
        # Step 3: Base Decision
        if avg_score >= self.THRESHOLD_ALLOW:
            base_verdict = "ALLOW"
        elif avg_score >= self.THRESHOLD_WARN:
            base_verdict = "WARN"
        else:
            base_verdict = "BLOCK"
            
        # Step 4: Apply Ratio-Based Guardrail Caps
        num_no_evidence = len([c for c in verifiable_claims if c.status == "NO EVIDENCE"])
        num_low_evidence = len([c for c in verifiable_claims if c.status == "LOW EVIDENCE"])
        
        no_ev_ratio = num_no_evidence / len(verifiable_claims)
        low_ev_ratio = num_low_evidence / len(verifiable_claims)
        
        final_verdict = base_verdict
        cap_reason = ""
        
        if base_verdict == "ALLOW":
            if no_ev_ratio > self.RATIO_NO_EVIDENCE_CAP:
                final_verdict = "WARN"
                cap_reason = f" (Capped: {no_ev_ratio:.0%} of claims have no evidence)"
            elif low_ev_ratio > self.RATIO_LOW_EVIDENCE_CAP:
                final_verdict = "WARN"
                cap_reason = f" (Capped: {low_ev_ratio:.0%} of claims have low evidence)"

        # Step 5: Explanation Generation
        explanation = self._generate_explanation(
            final_verdict, 
            avg_score, 
            num_no_evidence, 
            num_low_evidence, 
            len(verifiable_claims),
            cap_reason
        )
        
        return avg_score, final_verdict, explanation

    def _generate_explanation(self, verdict, score, no_ev, low_ev, total, cap_reason):
        """Build a clean markdown explanation."""
        status_msg = {
            "ALLOW": "🛡️ Response verified and grounded.",
            "WARN": f"⚠️ Potential grounding issues detected{cap_reason}.",
            "BLOCK": "🚫 Response contains significant unverified claims."
        }
        
        return f"""
{status_msg.get(verdict, "")}

**Verification Summary:**
- **Confidence Score:** `{score:.2f}/1.00`
- **Total Claims:** {total}
- **No Evidence Found:** {no_ev} ({no_ev/total:.0%})
- **Low Confidence:** {low_ev} ({low_ev/total:.0%})
""".strip()
