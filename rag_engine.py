import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# 1. Pydantic Schema for Grounded Responses with Citations
class CitedAnswer(BaseModel):
    answer: str = Field(description="The direct answer based strictly on the provided context.")
    citations: List[str] = Field(description="List of exact document IDs or sections used to answer.")
    confidence_score: float = Field(description="Confidence score between 0.0 and 1.0 based on available context.")
    is_answerable: bool = Field(description="False if the provided context lacks sufficient information.")

# 2. In-Memory Vector Store Setup (Mocking Enterprise Knowledge Base)
SAMPLE_DOCUMENTS = [
    Document(
        page_content="CloudCorp provides a 30-day full refund policy for all SaaS enterprise subscriptions if reported within the first billing cycle.",
        metadata={"source": "refund_policy.pdf", "doc_id": "DOC-REF-01"}
    ),
    Document(
        page_content="Data retention policy dictates all customer PII must be encrypted using AES-256 and purged within 90 days of account termination.",
        metadata={"source": "security_compliance.pdf", "doc_id": "DOC-SEC-09"}
    ),
    Document(
        page_content="Remote work allowance provides employees up to $500 annually for home-office ergonomic equipment purchases.",
        metadata={"source": "hr_benefits.pdf", "doc_id": "DOC-HR-14"}
    )
]

def initialize_vector_store():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(
        documents=SAMPLE_DOCUMENTS,
        embedding=embeddings,
        collection_name="enterprise_knowledge"
    )
    return vector_store

# 3. Grounded RAG Generation with Strict Anti-Hallucination Guardrails
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", 
     "You are a strict Enterprise Compliance AI. Answer user queries ONLY using the retrieved context provided below. "
     "If the context does not contain the answer, set 'is_answerable' to false, give an empty answer, and do not speculate."),
    ("user", "Retrieved Context:\n{context}\n\nUser Question:\n{question}")
])

def query_rag_engine(question: str, vector_store):
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    retrieved_docs = retriever.invoke(question)

    context_str = "\n\n".join(
        [f"[ID: {doc.metadata['doc_id']} | Source: {doc.metadata['source']}]\n{doc.page_content}" 
         for doc in retrieved_docs]
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    structured_llm = llm.with_structured_output(CitedAnswer)
    
    chain = RAG_PROMPT | structured_llm
    result: CitedAnswer = chain.invoke({"context": context_str, "question": question})
    return result, retrieved_docs

if __name__ == "__main__":
    console.print(Panel("[bold cyan]Enterprise Hybrid RAG with Citation Guardrails[/bold cyan]", expand=False))
    
    db = initialize_vector_store()
    
    # Test Query 1: Valid Knowledge Question
    q1 = "What is the policy regarding home-office purchases?"
    console.print(f"\n[bold yellow]Query 1:[/bold yellow] {q1}")
    res1, _ = query_rag_engine(q1, db)
    console.print(f"[green]Answer:[/green] {res1.answer}")
    console.print(f"[blue]Citations:[/blue] {res1.citations} | [cyan]Confidence:[/cyan] {res1.confidence_score}")

    # Test Query 2: Out of Domain / Potential Hallucination Trap
    q2 = "Does the company pay for gym memberships?"
    console.print(f"\n[bold yellow]Query 2 (Hallucination Test):[/bold yellow] {q2}")
    res2, _ = query_rag_engine(q2, db)
    if not res2.is_answerable:
        console.print("[red]Guardrail Triggered:[/red] Information is not available in the internal documents.")
    else:
        console.print(f"[green]Answer:[/green] {res2.answer}")
