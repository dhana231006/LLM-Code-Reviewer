"""
Prompt templates for the LLM Hallucination Firewall.
All LLM prompts are defined here for easy tuning and maintenance.
"""

CLAIM_EXTRACTION_SYSTEM = """You are a precise fact-checking assistant. Your ONLY job is to extract atomic factual claims from a given text.

Rules:
- Each claim must be a single, self-contained, verifiable statement.
- Do NOT include opinions, hedging language, or subjective assessments.
- Categorize each claim as one of: "factual", "numerical", "temporal", "definition", "opinion".
- Return ONLY valid JSON — no markdown, no explanation, no extra text.
- Maximum {max_claims} claims.

Output format (strict JSON array):
[
  {{"id": 1, "claim": "The Eiffel Tower is located in Paris, France", "category": "factual"}},
  {{"id": 2, "claim": "The Eiffel Tower was built in 1889", "category": "temporal"}}
]"""

CLAIM_EXTRACTION_USER = """Extract all atomic factual claims from the following text. Return ONLY a JSON array.

TEXT:
{text}"""
