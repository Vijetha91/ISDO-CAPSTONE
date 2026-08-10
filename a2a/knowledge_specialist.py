"""
ISDO Lab C8 — A2A Knowledge Specialist (FastAPI server)
Exposed as an independent agent that the Resolution Agent calls via A2A
when ChromaDB confidence is LOW and a deeper knowledge search is needed.

Agent Card: GET /agent-card
Submit task: POST /tasks
Get result:  GET /tasks/{task_id}

Run with:  uvicorn knowledge_specialist:app --port 8001 --reload
"""

import anthropic
import chromadb
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

def extract_text(response):
    """Pull the text block, skipping any ThinkingBlock adaptive thinking may add first."""
    for block in response.content:
        if hasattr(block, "text"):
            return block.text.strip()
    return ""

app = FastAPI(title="ISDO Knowledge Specialist Agent")

# ── CHROMADB KB ───────────────────────────────────────────────────────────────

KB_DIR = Path("data/kb")

def chunk_article(text: str, filename: str) -> list[dict]:
    """Split a markdown article at ## headings (matches kb_setup.py / resolution_agent.py /
    supervisor.py chunking exactly). Embedding whole multi-topic articles as one document
    dilutes the match against a short query — chunking keeps confidence scores meaningful
    and comparable to the rest of the pipeline."""
    chunks = []
    current_lines = []
    current_heading = "Introduction"
    for line in text.split("\n"):
        if line.startswith("## ") and current_lines:
            chunks.append({"content": "\n".join(current_lines).strip(),
                            "heading": current_heading, "filename": filename})
            current_lines = []
            current_heading = line[3:].strip()
        current_lines.append(line)
    if current_lines:
        chunks.append({"content": "\n".join(current_lines).strip(),
                        "heading": current_heading, "filename": filename})
    return chunks

def load_kb():
    db = chromadb.Client()
    kb = db.create_collection("ks_kb")
    docs, ids, metas = [], [], []
    chunk_id = 0
    for f in sorted(KB_DIR.glob("*.md")):
        for chunk in chunk_article(f.read_text(), f.name):
            docs.append(chunk["content"])
            ids.append(f"kb_{chunk_id}")
            metas.append({"filename": f.name, "heading": chunk["heading"]})
            chunk_id += 1
    if docs:
        kb.add(documents=docs, ids=ids, metadatas=metas)
    return kb

KB = load_kb()

# ── IN-MEMORY TASK STORE ──────────────────────────────────────────────────────

tasks = {}   # task_id → task object

# ── REQUEST/RESPONSE MODELS ───────────────────────────────────────────────────

class TaskRequest(BaseModel):
    query: str                           # the ticket query to research
    ticket_number: str = ""
    context: str = ""                    # optional: triage results, category, etc.

class TaskResponse(BaseModel):
    task_id: str
    status: str
    created_at: str

# ── AGENT CARD ENDPOINT ───────────────────────────────────────────────────────

@app.get("/agent-card")
def agent_card():
    """A2A Agent Card — describes what this agent can do."""
    return {
        "agent_id": "isdo-knowledge-specialist-v1",
        "name": "ISDO Knowledge Specialist",
        "description": "Deep knowledge base lookup and past-incident analysis for IT support tickets. Called by the Resolution Agent when ChromaDB confidence is LOW.",
        "version": "1.0.0",
        "capabilities": ["kb_search", "past_incident_analysis", "resolution_drafting"],
        "input_schema": {
            "query": "string — describe the issue",
            "ticket_number": "string — optional reference",
            "context": "string — optional triage context (category, priority)"
        },
        "output_schema": {
            "articles_found": "int",
            "best_match": "string",
            "resolution": "string",
            "confidence": "HIGH | MEDIUM | LOW",
            "escalate_to_l2": "bool"
        },
        "endpoint": "http://localhost:8001",
        "task_endpoint": "/tasks"
    }

# ── TASK SUBMISSION ───────────────────────────────────────────────────────────

@app.post("/tasks", response_model=TaskResponse)
async def create_task(req: TaskRequest):
    """Accept a knowledge lookup task and process it immediately (sync for demo simplicity)."""
    task_id = str(uuid.uuid4())[:8]

    # Search across chunks (n_results=10 casts a wide net), then group by source
    # article and keep each file's single best (lowest-distance) chunk. Once we
    # know the best-matching article, hand Claude the FULL article text below —
    # same two-stage pattern the Resolution Agent uses, so this agent's "deeper"
    # search actually produces comparable (and often better) confidence, not worse.
    results = KB.query(query_texts=[req.query], n_results=10)
    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results.get("distances") else []

    best_per_file = {}
    for i in range(len(docs)):
        fname = metas[i].get("filename", "Unknown") if i < len(metas) else "Unknown"
        dist = distances[i] if i < len(distances) else 1.0
        if fname not in best_per_file or dist < best_per_file[fname]:
            best_per_file[fname] = dist

    if best_per_file:
        best_article, best_distance = min(best_per_file.items(), key=lambda kv: kv[1])
        full_path = KB_DIR / best_article
        best_content = full_path.read_text() if full_path.exists() else ""
    else:
        best_article, best_distance, best_content = "None", 1.0, ""

    articles_found = len(best_per_file)
    confidence_score = max(0, 1 - best_distance)

    if confidence_score > 0.6:
        confidence = "HIGH"
        escalate = False
    elif confidence_score > 0.3:
        confidence = "MEDIUM"
        escalate = False
    else:
        confidence = "LOW"
        escalate = True

    # Use Claude to draft a deep resolution based on KB content
    if best_content:
        prompt = (f"You are a Senior IT Knowledge Specialist.\n"
                  f"Based on the KB article below, provide a detailed expert resolution for:\n"
                  f"Issue: {req.query}\n"
                  f"Context: {req.context}\n\n"
                  f"KB Article ({best_article}):\n{best_content}\n\n"
                  f"Provide: 1) Root cause analysis 2) Step-by-step fix 3) Prevention advice. "
                  f"Be specific and technical — this goes to an L2 engineer.")

        llm_response = client.messages.create(
            model="claude-opus-5", max_tokens=500, output_config={"effort": "medium"},
            messages=[{"role": "user", "content": prompt}]
        )
        resolution = extract_text(llm_response)
    else:
        resolution = "No KB article found. Recommend manual investigation by L2 engineer."
        confidence = "LOW"
        escalate = True

    task_result = {
        "task_id": task_id,
        "ticket_number": req.ticket_number,
        "query": req.query,
        "status": "completed",
        "created_at": datetime.now().isoformat(),
        "result": {
            "articles_found": articles_found,
            "best_match": best_article,
            "confidence_score": round(confidence_score, 2),
            "confidence": confidence,
            "resolution": resolution,
            "escalate_to_l2": escalate
        }
    }
    tasks[task_id] = task_result

    print(f"[A2A] Task {task_id}: '{req.query[:50]}' → {confidence} ({confidence_score:.0%})")
    return TaskResponse(task_id=task_id, status="completed", created_at=task_result["created_at"])

# ── TASK RESULT RETRIEVAL ─────────────────────────────────────────────────────

@app.get("/tasks/{task_id}")
def get_task(task_id: str):
    """Retrieve the result of a completed task."""
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return task

@app.get("/health")
def health():
    return {"status": "ok", "agent": "Knowledge Specialist", "kb_articles": KB.count()}

# ── DEMO: CALL THE A2A SERVER FROM RESOLUTION AGENT ──────────────────────────
# To test from command line:
#   curl -X POST http://localhost:8001/tasks \
#     -H "Content-Type: application/json" \
#     -d '{"query": "VPN not connecting after password reset", "ticket_number": "INC0001001"}'