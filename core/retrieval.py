"""
Retrieval Module for LLM Hallucination Firewall.

Uses Wikipedia to find evidence for claims and performs semantic similarity 
checking using sentence-transformers.
"""

import wikipedia
import re
from sentence_transformers import util

class WikipediaRetriever:
    """
    Search Wikipedia, extract multi-summary evidence, and compute similarity.
    """

    def __init__(self, model):
        """
        Initialize with a pre-loaded sentence-transformer model.
        """
        self.model = model
        # Wikipedia-API requires a user agent
        # (Though 'wikipedia' library doesn't strictly enforce it like 'wikipedia-api',
        # it's good practice to set it)
        wikipedia.set_lang("en")

    def get_evidence(self, claim: str) -> str:
        """
        Extract a query from the claim, search Wikipedia, and combine top summaries.
        """
        # Heuristic: Extract first 5 words or noun-phrase-like segment
        # Minimalist approach for Phase 2: first 5-7 words
        words = claim.split()
        query = " ".join(words[:min(len(words), 6)])
        
        # Strip trailing punctuation
        query = re.sub(r'[^\w\s]', '', query)
        
        print(f"DEBUG - CLAIM: {claim}")
        print(f"DEBUG - EXTRACTED QUERY: {query}")
        
        try:
            # Search for top 3 results
            search_results = wikipedia.search(query, results=3)
            if not search_results:
                print(f"DEBUG - NO WIKIPEDIA RESULTS FOR: {query}")
                return ""
            
            combined_evidence = []
            for title in search_results:
                try:
                    # Fetch first 2 sentences for each summary
                    summary = wikipedia.summary(title, sentences=2, auto_suggest=False)
                    combined_evidence.append(summary)
                except Exception as e:
                    print(f"DEBUG - FAILED FETCHING SUMMARY FOR {title}: {e}")
                    continue
            
            full_evidence = " ".join(combined_evidence).strip()
            return full_evidence
            
        except Exception as e:
            print(f"DEBUG - RETRIEVAL ERROR: {e}")
            return ""

    def verify(self, claim: str, evidence: str):
        """
        Compute semantic similarity between claim and combined evidence.
        
        Returns:
            score (float): 0.0 to 1.0 similarity score
            status (str): "LIKELY TRUE", "LOW EVIDENCE", or "NO EVIDENCE"
        """
        if not evidence:
            return 0.0, "NO EVIDENCE"
        
        # Encode claim and evidence
        embeddings = self.model.encode([claim, evidence])
        
        # Compute cosine similarity
        score = util.cos_sim(embeddings[0], embeddings[1]).item()
        
        # Ensure score is within 0.0-1.0 (cosine can be slightly negative)
        score = max(0.0, score)
        
        print(f"DEBUG - SIMILARITY SCORE: {score:.4f}")
        
        if score >= 0.4:
            return score, "LIKELY TRUE"
        else:
            return score, "LOW EVIDENCE"
