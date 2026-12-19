# VeriCite

**Live Demo:** [https://vericite-rag.mahirlokare.workers.dev](https://vericite-rag.mahirlokare.workers.dev) *(Cloudflare Workers + KV edge deployment)*

**VeriCite: Hybrid Retrieval-Augmented Generation with Claim-Level Hallucination Verification and Automated Evaluation**

VeriCite is an end-to-end, verifiable Retrieval-Augmented Generation (RAG) system designed for high-stakes domains (healthcare guidelines, regulatory compliance, credit underwriting, and engineering standards). Rather than treating RAG as an opaque "retrieve-and-pray" chatbot, VeriCite pairs **two-stage hybrid retrieval** (BM25Okapi + Dense Vectors + Reciprocal Rank Fusion + Cross-Encoder Reranking) with **post-hoc Natural Language Inference (NLI) claim verification**, **targeted re-retrieval guardrails**, and an **automated 4-mode ablation suite**.

---

## System Architecture

```mermaid
flowchart LR
    Docs["PDF / MD / TXT Corpus"] --> Ingest["Structure-Aware Chunker<br/>(200w, 40w overlap)"]
    Ingest --> BM25["BM25Okapi Index"]
    Ingest --> Dense["Dense Embedding Index<br/>(FastEmbed BGE / TF-IDF SVD)"]

    Q["User Query"] --> BM25
    Q --> Dense
    BM25 --> RRF["Reciprocal Rank Fusion<br/>k = 60"]
    Dense --> RRF
    RRF --> Rerank["Stage-2 Cross-Encoder<br/>Reranker (Top-15 -> Top-k)"]
    Rerank --> Gen["Grounded Generator<br/>(Extractive / Ollama / OpenAI / Gemini)"]
    Gen --> Split["Atomic Claim Decomposer<br/>+ Inline [n] Citations"]
    Split --> NLI["NLI & Numeric/Polarity Verifier<br/>(Entailment / Neutral / Contradiction)"]
    NLI -->|Supported| Out["Verified Response +<br/>Color-Coded Citations"]
    NLI -->|Unsupported / Contradicted| Guard["Guardrail: Re-retrieve<br/>or Redact / Abstain"]
    Guard --> Out
```

---

## Automated Evaluation & Ablation Results

Evaluated on the included **30-query benchmark** (`data/eval_benchmark.json`) spanning numeric threshold lookup, multi-section synthesis, adversarial contradiction traps, and out-of-scope unanswerable queries across 6 domain documents (26 indexed chunks):

| Pipeline Mode | Guardrail | Recall@3 | Recall@5 | MRR | NDCG@5 | Faithfulness | Abstain Acc | Catch Rate | Mean (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | Off | 1.000 | 1.000 | 1.000 | 1.000 | 0.954 | 0.967 | 1.000 | 4.03 | 10.59 |
| `dense` | Off | 0.981 | 1.000 | 1.000 | 1.000 | 0.954 | 0.967 | 1.000 | 2.69 | 4.34 |
| `hybrid` | Off | 1.000 | 1.000 | 1.000 | 1.000 | 0.954 | 0.967 | 1.000 | 2.92 | 4.71 |
| **`hybrid_rerank`** | **On** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **0.967** | **1.000** | **3.71** | **6.68** |

*Measured using `backend/scripts/run_eval.py` in deterministic offline mode (`VERICITE_OFFLINE=true`, `tfidf-svd-offline` embeddings + `cross-scorer-lexical` reranker + `nli-numeric-polarity` verifier + built-in grounded extractive synthesizer). When `VERICITE_OFFLINE=false`, VeriCite automatically upgrades to `BAAI/bge-small-en-v1.5`, `Xenova/ms-marco-MiniLM-L-6-v2`, and `Xenova/nli-deberta-v3-small` on CPU via ONNX Runtime.*

---

## Key Features

- **Pluggable Dual-Mode ML Stack:** Runs zero-key and offline out of the box, or automatically downloads CPU-optimized ONNX models (`fastembed` + `onnxruntime` + `tokenizers`) and connects to **Ollama**, **OpenAI**, or **Gemini**.
- **Two-Stage Hybrid Retrieval:** Combines sparse lexical `BM25Okapi` (preserving statutory codes like `45 CFR 164.312` and numeric dosages) with dense cosine similarity via Reciprocal Rank Fusion (`k=60`), followed by Stage-2 cross-scoring reranking.
- **Claim-Level NLI Verification:** Decomposes generated answers into atomic factual propositions, verifies each against cited passages (`SUPPORTED`, `UNSUPPORTED`, `CONTRADICTED`), and enforces numeric consistency and negation/antonym polarity checks.
- **Live Hallucination Demo & Guardrail:** Includes an interactive **Inject Hallucination (Demo)** toggle in the UI so reviewers can watch the NLI engine catch fabricated/mutated claims and redact or abstain in real time.
- **Full-Stack Web UI:** React + TypeScript + Tailwind dashboard with four workspaces:
  1. **Verify & Ask:** Color-coded claims, clickable `[1]` citation sync, NLI probability bars, and per-stage latency breakdown.
  2. **Corpus & Chunks:** Drag-and-drop `.pdf`/`.md`/`.txt` ingestion, deletion, and chunk metadata inspector.
  3. **Eval & Ablations:** Side-by-side SVG grouped bar charts, ablation table, and one-click live benchmark runner.
  4. **Architecture:** Active ML backend telemetry and recent query verification audit log.

---

## Quickstart (Local Development)

### 1. Backend (FastAPI)

```powershell
cd backend
.\.venv\Scripts\activate
# Fast deterministic offline mode (or omit VERICITE_OFFLINE to use ONNX FastEmbed/DeBERTa)
$env:VERICITE_OFFLINE="true"
uvicorn vericite.api:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend (React + Vite)

In a second terminal:

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173` (Vite proxies `/api/*` to `http://127.0.0.1:8000`).

### Single-Server Production Mode

Because `frontend/dist` is already built, running `uvicorn vericite.api:app --host 127.0.0.1 --port 8000` from `backend/` serves both the REST API and the production React UI directly at `http://127.0.0.1:8000`.

### Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

### Cloudflare Workers + KV Edge Deployment

The live public demo at **https://vericite-rag.mahirlokare.workers.dev** runs the full hybrid RAG, claim-level NLI verifier, corpus CRUD, and 30-query 4-mode ablation suite at the edge via `cloudflare/worker.js` and Cloudflare KV (`vericite-rag-store`), paired with a compact externalized React bundle (`frontend/vite.cf.config.ts`). For binary `.pdf` ingestion or local ONNX DeBERTa/FastEmbed/Ollama inference, run the FastAPI backend locally or via Docker Compose.

---

## Optional LLM Configuration

Copy `.env.example` to `.env` in `backend/` and set `VERICITE_LLM_BACKEND`:

- **`extractive`** (default): Zero-API-key sentence synthesizer that selects and cites high-relevance sentences directly from retrieved chunks.
- **`ollama`**: Local open-weight models (e.g., `llama3.2:3b`, `qwen2.5:3b`) via `OLLAMA_BASE_URL`.
- **`openai` / `gemini`**: Cloud frontier models via `OPENAI_API_KEY` or `GEMINI_API_KEY`.

---

## Testing & Benchmark Commands

```powershell
cd backend
$env:VERICITE_OFFLINE="true"
.\.venv\Scripts\pytest.exe tests -v
.\.venv\Scripts\python.exe scripts\run_eval.py
```

---

## Error Analysis & Limitations

1. **Extractive Synthesis Boundaries:** While the zero-key extractive generator prevents free-form hallucinations, complex cross-document comparisons read more smoothly when paired with an abstractive LLM backend (`ollama` / `openai` / `gemini`), where the NLI verifier provides the highest marginal safety value.
2. **Corpus Scale:** On a 6-document/26-chunk corpus, both BM25 and Hybrid achieve 1.000 Recall@5; larger multi-hundred-document corpora (e.g., full PubMed or SEC filings) widen the separation between single-stage retrieval and two-stage cross-encoder reranking.
3. **Abstention Calibration (96.7%):** Overly strict abstention thresholds trade off recall on borderline cross-section questions, whereas relaxed thresholds risk passing low-overlap chunks. Tuning the relevance threshold per domain remains an active engineering knob.

---

## API Endpoints

- `GET /api/health` — Service status, document/chunk counts, active ML backends
- `POST /api/query` — Execute retrieval, generation, claim NLI verification, and guardrail
- `GET /api/documents` — List indexed documents
- `GET /api/documents/{doc_id}/chunks` — Inspect chunk splits and metadata
- `POST /api/documents/upload` — Upload and index `.pdf`, `.md`, or `.txt`
- `DELETE /api/documents/{doc_id}` — Remove document and rebuild indices
- `GET /api/eval/results` — Fetch saved ablation report (`data/eval_results.json`)
- `POST /api/eval/run` — Re-run the 30-query benchmark live
- `GET /api/history` — Recent query verification audit log
