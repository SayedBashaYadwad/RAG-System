from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi import _rate_limit_exceeded_handler

from app.routes.health import router as health_router
from app.routes.query import router as query_router
from app.routes.upload import router as upload_router
from app.services.rate_limiter import limiter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = FastAPI(
    title="Local RAG QA System",
    version="1.0.0",
    description=(
        "Beginner-friendly API for document question answering.\n\n"
        "Quick start:\n"
        "1) `POST /upload` a PDF/TXT\n"
        "2) Wait a few seconds for background indexing\n"
        "3) `POST /query` with your question\n"
        "4) Use `GET /health` to check service dependencies"
    ),
    contact={"name": "RAG API Support"},
    swagger_ui_parameters={
        "displayRequestDuration": True,
        "docExpansion": "none",
        "defaultModelsExpandDepth": 1,
        "tryItOutEnabled": True,
    },
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

app.include_router(health_router)
app.include_router(upload_router)
app.include_router(query_router)


@app.get(
    "/",
    tags=["General"],
    summary="RAG Web UI",
    description="User-friendly web interface for upload, query, health, and pipeline testing.",
)
async def root() -> HTMLResponse:
    return HTMLResponse(
        content="""
<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Local RAG QA System</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #111827;
      --muted: #94a3b8;
      --text: #e2e8f0;
      --primary: #3b82f6;
      --ok: #10b981;
      --warn: #f59e0b;
      --err: #ef4444;
      --border: #1f2937;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Arial, sans-serif;
      background: linear-gradient(180deg, #020617, #0f172a);
      color: var(--text);
      min-height: 100vh;
      padding: 24px;
    }
    .container { max-width: 1000px; margin: 0 auto; }
    .title { margin: 0 0 8px 0; font-size: 28px; }
    .subtitle { margin: 0 0 20px 0; color: var(--muted); }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
    }
    .card {
      background: rgba(17, 24, 39, 0.95);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
    }
    .card h3 { margin: 0 0 10px 0; font-size: 17px; }
    label { display: block; margin: 8px 0 6px; color: var(--muted); font-size: 13px; }
    input, textarea, select, button {
      width: 100%;
      border-radius: 8px;
      border: 1px solid #334155;
      background: #0b1220;
      color: var(--text);
      padding: 10px;
      font-size: 14px;
    }
    textarea { resize: vertical; min-height: 96px; }
    button {
      border: none;
      background: var(--primary);
      margin-top: 10px;
      cursor: pointer;
      font-weight: 600;
    }
    button.secondary { background: #475569; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; }
    .row > * { flex: 1; min-width: 140px; }
    .note { font-size: 12px; color: var(--muted); margin-top: 8px; }
    .status {
      margin-top: 14px;
      background: #020617;
      border: 1px solid #1e293b;
      border-radius: 10px;
      padding: 12px;
      white-space: pre-wrap;
      font-family: Consolas, monospace;
      font-size: 13px;
      min-height: 70px;
    }
    .ok { color: var(--ok); }
    .warn { color: var(--warn); }
    .err { color: var(--err); }
    a { color: #93c5fd; text-decoration: none; }
  </style>
</head>
<body>
  <div class="container">
    <h1 class="title">Local RAG QA System</h1>
    <p class="subtitle">
      Upload PDF/TXT documents, ask questions, and get answers grounded in your data.
      <a href="/docs" target="_blank" rel="noopener">Open Swagger Docs</a>
    </p>

    <div class="grid">
      <section class="card">
        <h3>1) Upload Document</h3>
        <label for="fileInput">Choose PDF or TXT</label>
        <input id="fileInput" type="file" accept=".pdf,.txt" />
        <button id="uploadBtn">Upload and Index</button>
        <p class="note">Indexing runs in background. Wait a few seconds before querying.</p>
      </section>

      <section class="card">
        <h3>2) Ask Question</h3>
        <label for="questionInput">Question</label>
        <textarea id="questionInput" placeholder="Ask something from uploaded documents..."></textarea>
        <div class="row">
          <div>
            <label for="topKInput">Top K chunks</label>
            <select id="topKInput">
              <option value="1" selected>1 (fastest)</option>
              <option value="2">2</option>
              <option value="3">3</option>
            </select>
          </div>
          <div>
            <label for="modeInput">Answer mode</label>
            <select id="modeInput">
              <option value="fast" selected>fast</option>
              <option value="balanced">balanced</option>
            </select>
          </div>
          <div>
            <label for="modelInput">Model</label>
            <select id="modelInput">
              <option value="phi3:mini" selected>phi3:mini (very fast)</option>
            </select>
          </div>
          <div style="align-self: flex-end;">
            <button id="queryBtn">Get Answer</button>
          </div>
        </div>
        <p class="note">Smaller models are usually much faster on CPU.</p>
      </section>

      <section class="card">
        <h3>3) Quick Tools</h3>
        <button id="healthBtn" class="secondary">Check Health</button>
        <button id="testBtn" class="secondary">Run Test RAG</button>
        <p class="note">Use health check to confirm Ollama + embeddings are ready.</p>
      </section>
    </div>

    <div id="status" class="status">Ready.</div>
  </div>

  <script>
    const statusEl = document.getElementById("status");

    function setStatus(label, payload, type = "ok") {
      statusEl.className = "status " + type;
      const body = typeof payload === "string" ? payload : JSON.stringify(payload, null, 2);
      statusEl.textContent = `${label}\\n${body}`;
    }

    async function safeJson(response) {
      const text = await response.text();
      try { return JSON.parse(text); } catch { return { raw: text }; }
    }

    document.getElementById("uploadBtn").addEventListener("click", async () => {
      const fileInput = document.getElementById("fileInput");
      const file = fileInput.files[0];
      if (!file) {
        setStatus("Upload error", "Please select a PDF or TXT file first.", "warn");
        return;
      }

      const formData = new FormData();
      formData.append("file", file);
      setStatus("Uploading...", "Please wait.");

      try {
        const res = await fetch("/upload", { method: "POST", body: formData });
        const data = await safeJson(res);
        if (!res.ok) throw new Error(data.detail || "Upload failed.");
        setStatus("Upload successful", data, "ok");
      } catch (err) {
        setStatus("Upload failed", String(err), "err");
      }
    });

    document.getElementById("queryBtn").addEventListener("click", async () => {
      const question = document.getElementById("questionInput").value.trim();
      const topK = Number(document.getElementById("topKInput").value);
      const mode = document.getElementById("modeInput").value;
      const model = document.getElementById("modelInput").value;

      if (!question) {
        setStatus("Query error", "Please enter a question.", "warn");
        return;
      }

      setStatus("Running query...", "Retrieving chunks and generating answer.");
      try {
        const res = await fetch("/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, top_k: topK, mode, model }),
        });
        const data = await safeJson(res);
        if (!res.ok) throw new Error(data.detail || "Query failed.");
        setStatus("Answer", data, "ok");
      } catch (err) {
        setStatus("Query failed", String(err), "err");
      }
    });

    document.getElementById("healthBtn").addEventListener("click", async () => {
      setStatus("Checking health...", "Please wait.");
      try {
        const res = await fetch("/health");
        const data = await safeJson(res);
        if (!res.ok) throw new Error("Health request failed.");
        const statusType = data.status === "ok" ? "ok" : "warn";
        setStatus("Health", data, statusType);
      } catch (err) {
        setStatus("Health check failed", String(err), "err");
      }
    });

    document.getElementById("testBtn").addEventListener("click", async () => {
      setStatus("Running test pipeline...", "This can take a moment.");
      try {
        const res = await fetch("/test-rag", { method: "POST" });
        const data = await safeJson(res);
        if (!res.ok) throw new Error(data.detail || "Test pipeline failed.");
        setStatus("Test RAG Result", data, "ok");
      } catch (err) {
        setStatus("Test RAG failed", String(err), "err");
      }
    });
  </script>
</body>
</html>
""".strip()
    )


@app.get(
    "/api-info",
    tags=["General"],
    summary="API quick steps",
    description="Machine-readable quick usage guidance.",
)
async def api_info() -> dict:
    return {
        "message": "Welcome to Local RAG QA System",
        "steps": [
            "POST /upload with a PDF or TXT file",
            "Wait until indexing finishes (usually a few seconds)",
            "POST /query with question + optional top_k",
            "GET /health to verify dependencies",
        ],
        "docs_url": "/docs",
    }
