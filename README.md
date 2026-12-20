# 🛡️ LLM Hallucination Firewall (v1.1.0)

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110.0+-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40.0+-FF4B4B.svg)](https://streamlit.io/)

A production-ready, model-agnostic middleware designed to intercept LLM responses, extract atomic factual claims, and ground them against reliable external sources (Wikipedia) using a hybrid retrieval and semantic similarity pipeline.

---

## 🚨 The Problem: LLM Hallucinations
Generative AI models often produce confident but factually incorrect information (hallucinations). For production systems, this creates significant reliability and safety risks.

## 💡 The Solution: A Real-time Verification Firewall
This project implements a multi-stage "Firewall" that sits between the LLM and the end user. It decomposes every response into verifiable claims and ensures each one is grounded in real-world evidence before allowing it through.

---

## ⚙️ System Architecture

```mermaid
graph TD
    User([User Query]) --> Gateway[LLM Gateway]
    Gateway --> Res[Raw Response]
    Res --> Extractor[Claim Extractor]
    
    subgraph Verification Pipeline
        Extractor --> Claims[Atomic Claims]
        Claims --> Search[Wiki Query Heuristics]
        Search --> Retrieval[Wikipedia API Retrieval]
        Retrieval --> Evidence[Evidence Aggregation]
        Evidence --> Verifier[Semantic Similarity Gate]
    end
    
    Verifier --> Results[Verification Status]
    Results --> Engine[Decision Engine]
    Engine --> Verdict[ALLOW / WARN / BLOCK]
    Verdict --> UI[Streamlit UI / FastAPI JSON]
```

### Key Components:
1.  **Hybrid Claim Extractor**: Combines LLM-based parsing with regex fallbacks to capture numerical and temporal data.
2.  **Semantic Similarity Gate**: Uses `all-MiniLM-L6-v2` to compute cosine similarity between claims and evidence, preventing circular "LLM-verifying-LLM" reasoning.
3.  **Intelligent Decision Engine**: Applies weighted scoring (Numerical > Factual) and ratio-based guardrails to determine final safety status.
4.  **Firewall Service Layer**: A modular orchestration layer that powers both the web dashboard and the REST API.

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.9+
- A Google Gemini API Key ([Get one here](https://aistudio.google.com/app/apikey))

### 2. Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/llm-hallucination-firewall.git
cd llm-hallucination-firewall

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Add your GEMINI_API_KEY to .env
```

### 3. Launch the System
You can run the interactive dashboard and the REST API simultaneously.

**Launch Web Dashboard:**
```bash
streamlit run app.py
```

**Launch REST API:**
```bash
uvicorn api.main:app --reload
```

---

## 🧠 Key Features
- **Deterministic Guardrails**: Ratio-based safety caps ensure precision without over-blocking.
- **Explainability**: Every decision includes a markdown report detailing which claims failed and why.
- **Production Logging**: Integrated `loguru` reporting for performance tracking and auditing.
- **Standardized Schema**: Fully typed Pydantic models for seamless integration into enterprise workflows.

## 🛠️ Tech Stack
- **AI Models**: Google Gemini 2.0 Flash, Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Backend**: FastAPI, Pydantic, Loguru
- **Frontend**: Streamlit (Reactive Architecture)
- **Knowledge Base**: Wikipedia API
- **Infrastructure**: Python-dotenv, Uvicorn

---

## 🔮 Roadmap (v2.0)
- [ ] **FAISS Persistence**: Hybrid vector store for long-term knowledge caching.
- [ ] **Multi-source Retrieval**: Integration with PubMed, ArXiv, and custom PDF uploads.
- [ ] **Asynchronous Processing**: `asyncio` implementation for parallel claim verification.
- [ ] **Feedback Loop**: User-corrected grounding to reinforce the local similarity model.

---
*Developed as a portfolio-grade project to demonstrate AI orchestration and safety engineering.*
