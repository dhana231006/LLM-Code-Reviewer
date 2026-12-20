"""
Centralized configuration for LLM Hallucination Firewall.
Loads environment variables and provides defaults.
"""

import os
from dotenv import load_dotenv

load_dotenv()


# --- LLM Settings ---
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = "gemini-2.0-flash"

# --- Claim Extraction ---
MAX_CLAIMS: int = 7  # Maximum claims to extract per response

# --- UI Settings ---
APP_TITLE: str = "🛡️ LLM Hallucination Firewall"
APP_ICON: str = "🛡️"
