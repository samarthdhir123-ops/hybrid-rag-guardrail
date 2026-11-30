# Enterprise RAG with Hallucination Guardrails & Source Citations

A production-grade Retrieval-Augmented Generation (RAG) pipeline built with **LangChain**, **ChromaDB**, and **Pydantic** structured outputs to enforce hallucination prevention and verifiable source citations.

## 🚀 Key Features
- **Deterministic Source Citations:** Maps generated responses directly back to document chunks with metadata IDs.
- **Anti-Hallucination Guardrails:** Uses Pydantic structured schemas to force the LLM to verify context sufficiency before answering.
- **Vector Retrieval:** Employs dense vector embeddings (`text-embedding-3-small`) indexed in ChromaDB.

## 🛠️ Tech Stack
- **Orchestration:** LangChain
- **Vector Database:** ChromaDB
- **Validation:** Pydantic v2
- **Language:** Python 3.10+

## 📦 Quickstart
1. Install dependencies:
```bash
pip install -r requirements.txt
```
2. Set API key:
```bash
export OPENAI_API_KEY="your-key-here"
```
3. Run the engine:
```bash
python rag_engine.py
```
```

