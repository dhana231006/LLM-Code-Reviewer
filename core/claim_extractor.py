"""
Hybrid Claim Extractor.

Two-pass system:
  Pass 1 (Primary):  LLM-based extraction — asks Gemini to decompose text into atomic claims.
  Pass 2 (Fallback): Rule-based extraction — regex for numbers, dates, sentence splitting.

Results are merged and deduplicated. Max claims capped by settings.MAX_CLAIMS.
"""

import json
import re
from dataclasses import dataclass, field

from core.llm_gateway import LLMProvider
from utils.prompts import CLAIM_EXTRACTION_SYSTEM, CLAIM_EXTRACTION_USER
from config.settings import MAX_CLAIMS


@dataclass
class Claim:
    """A single atomic factual claim extracted from LLM output."""
    id: int
    claim: str
    category: str  # factual, numerical, temporal, definition, opinion
    source: str = "llm"  # "llm" or "rule"
    evidence: str = ""
    similarity_score: float = 0.0
    status: str = "UNVERIFIED"


@dataclass
class ExtractionResult:
    """Result of the claim extraction process."""
    claims: list[Claim] = field(default_factory=list)
    raw_response: str = ""
    method: str = "llm"  # "llm", "rule", or "hybrid"


class RuleBasedExtractor:
    """
    Fallback extractor using regex and sentence splitting.
    Catches numerical and temporal claims the LLM might miss.
    """

    # Patterns for claims that are highly verifiable
    NUMERICAL_PATTERN = re.compile(
        r'\b\d[\d,.]*\s*(?:km|m|ft|kg|lb|million|billion|trillion|percent|%|'
        r'meters|miles|years|dollars|USD|EUR|INR|people|inhabitants|visitors)\b',
        re.IGNORECASE,
    )
    TEMPORAL_PATTERN = re.compile(
        r'\b(?:in|since|from|until|between|around|circa)\s+\d{4}\b',
        re.IGNORECASE,
    )
    DATE_PATTERN = re.compile(
        r'\b(?:January|February|March|April|May|June|July|August|September|'
        r'October|November|December)\s+\d{1,2},?\s+\d{4}\b',
        re.IGNORECASE,
    )

    def extract(self, text: str) -> list[Claim]:
        """Extract claims using regex patterns on the raw text."""
        claims: list[Claim] = []
        seen_sentences: set[str] = set()
        claim_id = 1

        sentences = self._split_sentences(text)

        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 10 or sentence in seen_sentences:
                continue

            category = self._categorize(sentence)
            if category:
                seen_sentences.add(sentence)
                claims.append(Claim(
                    id=claim_id,
                    claim=sentence,
                    category=category,
                    source="rule",
                ))
                claim_id += 1

        return claims

    def _categorize(self, sentence: str) -> str | None:
        """Return the category if the sentence contains a verifiable pattern, else None."""
        if self.NUMERICAL_PATTERN.search(sentence):
            return "numerical"
        if self.TEMPORAL_PATTERN.search(sentence) or self.DATE_PATTERN.search(sentence):
            return "temporal"
        return None

    def _split_sentences(self, text: str) -> list[str]:
        """Simple sentence splitter using punctuation boundaries."""
        # Split on period, exclamation, question mark followed by space or end
        parts = re.split(r'(?<=[.!?])\s+', text)
        return [p.strip() for p in parts if p.strip()]


class ClaimExtractor:
    """
    Hybrid claim extractor: LLM primary + rule-based fallback.

    Workflow:
      1. Try LLM-based extraction
      2. Always run rule-based extraction
      3. Merge results, deduplicate, cap at MAX_CLAIMS
    """

    def __init__(self, llm: LLMProvider):
        self.llm = llm
        self.rule_extractor = RuleBasedExtractor()

    def extract(self, text: str) -> ExtractionResult:
        """
        Extract atomic claims from the given text.

        Args:
            text: The LLM-generated response text to decompose.

        Returns:
            ExtractionResult with deduplicated, capped list of claims.
        """
        llm_claims: list[Claim] = []
        method = "llm"

        # Pass 1: LLM-based extraction
        try:
            llm_claims = self._extract_via_llm(text)
        except Exception as e:
            print(f"[ClaimExtractor] LLM extraction failed: {e}")
            method = "rule"

        # Pass 2: Rule-based extraction (always runs)
        rule_claims = self.rule_extractor.extract(text)

        # Merge and deduplicate
        if llm_claims and rule_claims:
            merged = self._merge(llm_claims, rule_claims)
            method = "hybrid"
        elif llm_claims:
            merged = llm_claims
        elif rule_claims:
            merged = rule_claims
            method = "rule"
        else:
            # Ultimate fallback: treat entire text as one claim
            merged = [Claim(id=1, claim=text[:500], category="factual", source="fallback")]
            method = "fallback"

        # Re-number IDs and cap
        for i, claim in enumerate(merged[:MAX_CLAIMS], start=1):
            claim.id = i

        return ExtractionResult(
            claims=merged[:MAX_CLAIMS],
            raw_response=text,
            method=method,
        )

    def _extract_via_llm(self, text: str) -> list[Claim]:
        """Use the LLM to extract structured claims."""
        system_prompt = CLAIM_EXTRACTION_SYSTEM.format(max_claims=MAX_CLAIMS)
        user_prompt = CLAIM_EXTRACTION_USER.format(text=text)

        raw = self.llm.generate(prompt=user_prompt, system_prompt=system_prompt)

        # Parse JSON — handle markdown code fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            # Remove ```json ... ``` wrapper
            cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
            cleaned = re.sub(r'\s*```$', '', cleaned)

        parsed = json.loads(cleaned)

        claims = []
        for item in parsed:
            claims.append(Claim(
                id=item.get("id", 0),
                claim=item.get("claim", ""),
                category=item.get("category", "factual"),
                source="llm",
            ))
        return claims

    def _merge(self, llm_claims: list[Claim], rule_claims: list[Claim]) -> list[Claim]:
        """
        Merge LLM and rule-based claims, deduplicating by token overlap.
        LLM claims take priority; rule claims are added only if not already covered.
        """
        merged = list(llm_claims)

        for rc in rule_claims:
            if not any(self._is_duplicate(rc, lc) for lc in merged):
                merged.append(rc)

        return merged

    def _is_duplicate(self, a: Claim, b: Claim) -> bool:
        """Check if two claims are semantically similar using token overlap."""
        tokens_a = self._tokenize(a.claim)
        tokens_b = self._tokenize(b.claim)

        if not tokens_a or not tokens_b:
            return False

        overlap = len(tokens_a & tokens_b)
        ratio = overlap / min(len(tokens_a), len(tokens_b))
        return ratio > 0.6

    def _tokenize(self, text: str) -> set[str]:
        """Simple tokenizer with stopword removal."""
        STOPWORDS = {
            'the', 'a', 'an', 'is', 'was', 'are', 'were', 'in', 'on', 'at',
            'to', 'for', 'of', 'and', 'or', 'it', 'its', 'by', 'with', 'as',
            'that', 'this', 'from', 'has', 'had', 'have', 'been', 'be',
        }
        words = {w.lower().strip('.,!?;:"\'()[]') for w in text.split()}
        return words - STOPWORDS
