# Interview Preparation Guide: LLM Hallucination Firewall

This document provides concise explanations for discussing this project during technical interviews, highlighting architectural choices and engineering challenges.

---

## 🕒 1-Minute Elevator Pitch
"I built an **LLM Hallucination Firewall**, a production-ready middleware that sits between a language model and a user to prevent the spread of factual errors. My system decomposes LLM responses into individual claims, cross-references them against trusted knowledge bases like Wikipedia using **Semantic Similarity**, and applies a **weighted decision engine** to decide if a response is safe to show. It’s built with a clean service-oriented architecture using **FastAPI** and **Streamlit**, ensuring it can be used as both an interactive dashboard and a programmatic API."

---

## 🕒 3-Minute Deep Dive
### 1. The Core Architecture
"The project follows a modular pipeline: **LLM Gateway** → **Claim Extraction** → **Knowledge Retrieval** → **Verification Gate**. I implemented a hybrid extraction strategy that uses an LLM to find semantic claims but falls back to regex for critical numerical and temporal precision.

### 2. Solving the 'LLM-Checking-LLM' Circularity
A major challenge in AI safety is using an LLM to check another LLM, which can be circular and prone to the same hallucinations. I bypassed this by implementing a **Deterministic Similarity Gate**. I used the `all-MiniLM-L6-v2` embedding model to calculate the cosine similarity between the claim and the retrieved evidence. This provides a non-probabilistic, math-driven grounding check.

### 3. Engineering for Production
To make this project portfolio-grade, I refactored the monolith into a **Service-Oriented Architecture (`FirewallService`)**. This allowed me to expose the logic via a **FastAPI** backend while keeping the **Streamlit** UI functional. I also added structured logging with **loguru** and enforced standardized **Pydantic** schemas for robust IO."

---

## 🛠️ Key Challenges & Solutions

### Challenge 1: Heuristic Wikipedia Search
- **Issue**: Wikipedia searches fail if the query is a full, complex sentence.
- **Solution**: Developed a **Heuristic Query Extractor** that identifies the first 3–5 high-importance keywords from a claim to increase retrieval hit rates.

### Challenge 2: Performance Latency
- **Issue**: Running multiple retrieval and similarity checks per response adds significant wait time.
- **Solution**: Implemented **Singleton Loading** for the embedding model and drafted a roadmap for asynchronous parallel execution (`asyncio`) in v2.0.

### Challenge 3: Opinion vs. Fact
- **Issue**: You shouldn't try to 'verify' if someone says 'the color blue is nice.'
- **Solution**: Implemented **Claim Categorization** to filter out 'opinions' from the confidence score, ensuring the firewall only judges verifiable reality.

---

## 🌟 Why This Project is Unique
1. **Safety First**: It doesn't just 'detect' hallucinations; it acts as a **firewall** with a decision engine (Allow/Warn/Block).
2. **Explainability**: It doesn't give a binary 'yes/no'. It provides a human-readable evidence report for every decision.
3. **Hybrid Architecture**: It uses a balanced mix of Generative AI (extraction) and Discriminative AI (similarity checking).
