# Canto

Canto is a local-first career workspace that turns a resume and a job posting into a tailored resume, cover letter, ATS fit report, and interview prep guide. It pairs a React 19 and Vite web app with a FastAPI server, a LangGraph pipeline, a Chrome MV3 side panel extension, and an Astro marketing and legal site.

Every generated claim passes deterministic checks before export. You review missing skills before rewriting starts, inspect what changed per bullet, and export print-ready PDF, DOCX, LaTeX, or HTML files.

## Core features

1. **Multi-Format Resume and Job Ingestion**
   Ingests PDF, DOCX, Markdown, and pasted resumes alongside pasted job descriptions or allowlisted posting URLs, checking `robots.txt` and stripping prompt-injection patterns before text enters the pipeline. You spend less time cleaning copy-pasted listings and avoid untrusted page text steering model instructions.
   Source: `agent/url_fetch.py`, `agent/nodes/loader.py`, `agent/posting_guard.py`, `agent/robots_check.py`.

2. **Human-in-the-Loop Gap Analysis and Truth Review**
   Pauses the LangGraph workflow after scanning the job description so you confirm real skills, add project context, pull matching Proof Vault stories, or mark gaps as absent before rewriting begins. This prevents the writer from fabricating qualifications you cannot defend in an interview.
   Source: `agent/nodes/scanner.py`, `agent/review_intake.py`, `frontend/src/components/HumanReviewModal.tsx`.

3. **Deterministic Anti-Hallucination and Prose Guardrails**
   Runs code-level checks for unsupported metrics, unverified tool claims, dropped contact links, banned buzzwords, and em/en dashes while assembling the resume by pinned section IDs so the identity header and skipped sections stay verbatim. Output stays grounded in your source evidence and reads like plain English.
   Source: `agent/resume_integrity.py`, `agent/tool_claims.py`, `agent/prose_guard.py`, `agent/resume_units.py`, `agent/resume_lint.py`.

4. **Hybrid ATS Matching and Self-Correction Loop**
   Scores each draft with a 60% deterministic ATS match and 40% LLM rubric, grades achievement bullets against the Google XYZ format, and builds a requirement-fit table. A bounded polish loop (`MAX_ITERATIONS=2`) keeps the highest-scoring draft with a best-of guard so a second pass never lowers quality.
   Source: `agent/ats.py`, `agent/ats_assessment.py`, `agent/nodes/reviewer.py`, `agent/nodes/polisher.py`, `agent/nodes/ats_check.py`, `agent/bullet_impact.py`.

5. **Interactive Authorship Sheet and Before/After Diff**
   Links each tailored bullet back to its source bullet (`unchanged`, `reworded`, or `new`), flags any source metric dropped during rewriting, and shows a side-by-side resume diff. You can verify every edit in seconds before sending an application.
   Source: `agent/bullet_sources.py`, `frontend/src/components/AuthorshipSheet.tsx`, `frontend/src/components/DiffView.tsx`.

6. **Print-Ready Multi-Format Export (PDF, DOCX, LaTeX, HTML)**
   Exports a pure-Python Jake-styled `python-docx` file with clickable links (no Pandoc required), LaTeX PDFs via `pdflatex`, Chromium-printed HTML themes (`classic`, `serif`, `modern`), `xhtml2pdf` fallback PDFs, `.tex` source, and HTML print previews. A text-layer and page-geometry gate runs measured compaction tiers so documents stay readable and fit within page bounds.
   Source: `agent/document_export.py`, `agent/latex_render.py`, `agent/docx_render.py`, `agent/html_render.py`, `agent/fallback_pdf.py`, `agent/pdf_verify.py`.

7. **Tailored Cover Letter and R-STAR-L Interview Prep**
   Fans out in parallel after the final resume passes ATS review to write a hook-driven cover letter and an interview guide with 7 gap-targeted questions, STAR and R-STAR-L stories with reflection lines, a 60 to 90 second pitch, company-values answers, and an Interview Pocket Card. Both artifacts draw from the same verified facts as the resume.
   Source: `agent/nodes/cover_letter.py`, `agent/nodes/interview_prep.py`, `frontend/src/components/InterviewPocketModal.tsx`.

8. **Proof Vault (Reusable Evidence Library)**
   Stores tagged stories and achievements that match against Step 1 skill gaps via `/api/v1/vault/match`. You write a concrete project story once and reuse it across relevant applications without repeating context.
   Source: `server/workspace_store.py`, `frontend/src/components/VaultView.tsx`.

9. **Application Journey, Field-Gap Insights, and Follow-Ups**
   Tracks applications across 6 stages (`saved`, `tailored`, `applied`, `interviewing`, `offer`, `archived`) with recurring field gaps, funnel conversion rates, overdue follow-up nudges, and artifact regeneration. You see which skill gaps repeat across postings and keep follow-ups on schedule.
   Source: `server/workspace_store.py`, `frontend/src/components/JourneyView.tsx`, `frontend/src/lib/journeyFollowup.ts`.

10. **Chrome MV3 Side Panel Extension and Draft-Only Form Helper**
    Captures visible job postings on click for LinkedIn, Indeed, Greenhouse, Lever, Workday, and Ashby without blanket host permissions, and scans application forms on click while skipping password, file, SSN, card, and CAPTCHA fields. You stay in control of every capture and review every draft answer before typing or submitting.
    Source: `extension/src/content.ts`, `extension/src/background.ts`, `extension/src/formScanner.ts`, `extension/src/sites.ts`, `frontend/src/components/FormHelperPanel.tsx`.

11. **Multi-Provider BYOK and Local Model Support**
    Routes requests through Groq (default), Gemini, OpenAI, Anthropic, OpenRouter, or local Ollama and LM Studio via environment configuration or per-request BYOK headers. A three-tier within-vendor fallback ladder and schema-repair retries recover from rate limits and malformed JSON, while public binds block loopback SSRF endpoints unless explicitly enabled.
    Source: `agent/llm_gateway.py`, `agent/config.py`, `frontend/src/components/SettingsModal.tsx`.

12. **Dual Storage Modes, Polar Licensing, and Data Erasure**
    Runs with local SQLite (`data/profile.sqlite3`, checkpoints, and runs ledger) or in stateless hosted mode (`PROFILE_DB_PATH=off` disables persistent Journey and Vault storage in `profile.sqlite3`, keeping user drafts, Journey chapters, and Proof Vault stories in browser `IndexedDB` and `chrome.storage.local` with JSON backup; `CHECKPOINTER_DB_PATH=off` keeps LangGraph step checkpoints in memory via `MemorySaver`). Transient run payloads and generated artifacts still live in `OUTPUT_ROOT` and `runs.sqlite3` for the 24-hour retention window (`OUTPUT_RETENTION_HOURS = 24`). Includes optional Polar license checks with 2 free trial runs, per-IP sliding-window rate limits, optional HTTP Basic Auth, and full local and server data erasure.
    Source: `server/app.py`, `server/polar_license.py`, `frontend/src/lib/localWorkspaceStore.ts`.

## Project architecture

### Pipeline flow

![Canto LangGraph Pipeline Architecture](agent_diagram.png)

### System overview

```mermaid
flowchart TB
    subgraph Clients["Clients"]
        Web["frontend/ (React 19 + Vite SPA)"]
        Ext["extension/ (Chrome MV3 Side Panel)"]
        Site["site/ (Astro 7 + React Islands)"]
    end

    subgraph API["API Boundary"]
        Server["server/ (FastAPI SSE API)"]
        Polar["Polar License API (optional)"]
    end

    subgraph Engine["AI and Deterministic Engine"]
        Graph["agent/graphs.py + agent/nodes/ (LangGraph)"]
        Guards["ATS, integrity, prose, tool-claim guards"]
        Export["document_export.py + PDF/DOCX/LaTeX/HTML renderers"]
        Gateway["llm_gateway.py (BYOK + 3-tier ladder)"]
    end

    subgraph Providers["External Model Endpoints"]
        LLM["Groq / Gemini / OpenAI / Anthropic / OpenRouter / Local"]
    end

    subgraph Storage["Storage Modes"]
        SQLite["Local SQLite (profile, runs, checkpoints)"]
        LocalWeb["Browser IndexedDB / chrome.storage.local"]
    end

    Web --> Server
    Ext --> Server
    Web --> LocalWeb
    Ext --> LocalWeb
    Server --> Graph
    Server --> Polar
    Server --> SQLite
    Graph --> Guards
    Graph --> Export
    Graph --> Gateway
    Gateway --> LLM
    Site --> Web
```

### Component breakdown

- **`agent/` (including `agent/nodes/`):** Runs the LangGraph workflow (`agent/graphs.py`), handles provider dispatch and schema-repair retries (`agent/llm_gateway.py`, `agent/config.py`), enforces deterministic ATS, integrity, prose, and tool-claim checks, exports and verifies documents (`agent/document_export.py` and renderers), and supplies LangSmith trace redaction and evals (`agent/tracing.py`, `agent/evals.py`). Separating deterministic checks from LLM nodes keeps fabricated claims and broken PDFs out of shipped files.
- **`server/`:** Exposes HTTP and SSE endpoints in `server/app.py` (plus the static SPA mount at `/`) with typed contracts in `server/schemas.py`, pipeline generators in `server/runners.py`, SQLite workspace persistence in `server/workspace_store.py`, and optional license verification in `server/polar_license.py`. This layer enforces fail-closed CORS, rate limiting, request caps, queue bounds, and storage-mode guards before any job reaches the graph.
- **`frontend/` (React 19 + Vite + TypeScript + Tailwind CSS v4):** Powers both the web app and the Chrome side panel from one codebase, using Botanical Daylight and Deep Slate-Pine design tokens, two self-hosted variable Latin fonts (`Newsreader` and `Plus Jakarta Sans`), and `frontend/src/lib/localWorkspaceStore.ts` for stateless browser persistence. Sharing one UI eliminates drift between web and extension features.
- **`extension/` (Chrome MV3):** Contains the extension manifest, background service worker, click-only job and form content scripts, and store icons. Keeping permissions scoped to explicit user clicks lets users capture postings from supported boards without granting broad background access.
- **`site/` (Astro 7 + React Islands):** Serves the marketing site and legal pages (privacy, terms, refunds) built for Cloudflare Pages with CSP and security headers in `site/public/_headers`. Separating static public pages from the app server keeps landing pages fast and isolated from user workspace traffic.
- **Infrastructure and Ops:** Includes `Dockerfile`, `docker-compose.yml`, `.gcloudignore`, utility scripts in `scripts/` (packaging, backup/restore, trace export/analysis, eval building, icon generation, baseline generation), Python test suites in `tests/` (including `tests/conftest.py` and `tests/fake_groq_server.py`), Node test files in `frontend/tests/`, and `.github/workflows/ci.yml`.

## Quick start

### 1. Local Python backend and Vite frontend

Prerequisites: Python 3.11 or 3.12, Node.js 22, and optionally `pdflatex` (TeX Live or MiKTeX) or Chromium/Edge for PDF export. Without `pdflatex` or Chromium, Canto falls back to `xhtml2pdf` for PDFs and still emits `.docx`, `.tex`, and HTML files.

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
# Set GROQ_API_KEY in .env (or configure another provider / local Ollama)

uvicorn server.app:app --reload --port 8000
```

In a second terminal, start the frontend:

```bash
cd frontend
npm ci
npm run dev
```

Or build the frontend once and let FastAPI serve it directly from `frontend/dist`:

```bash
cd frontend && npm run build
```

### 2. Docker Compose

```bash
cp .env.example .env
# Fill in GROQ_API_KEY (or provider settings) in .env
docker compose up -d
```

The container binds to `127.0.0.1:8000` by default and mounts `./data` at `/app/data` so application history, runs, and checkpoints persist across restarts.

### 3. Chrome side panel extension

Build the extension bundle into `extension/dist`:

```bash
cd frontend
npm ci
npm run build:extension
```

Load `extension/dist` as an unpacked extension at `chrome://extensions` with Developer mode enabled. See [extension/README.md](extension/README.md) for setup details and run `python scripts/package_extension.py` from the repo root to build a validated Chrome Web Store zip in `dist/`.

### 4. Stateless hosted BYOK mode

For shared deployments where the server holds no persistent user database and no shared model key:

```bash
PROFILE_DB_PATH=off
CHECKPOINTER_DB_PATH=off
SKIP_STARTUP_HEALTHCHECK=1
ALLOW_LOCAL_LLM_PROVIDERS=false
ALLOWED_ORIGINS=https://your-frontend-origin.example
```

`PROFILE_DB_PATH=off` disables persistent Journey and Vault storage (`profile.sqlite3`), so user resume drafts, Journey records, and Proof Vault stories stay in browser `IndexedDB` or `chrome.storage.local` with JSON export/import in Settings. `CHECKPOINTER_DB_PATH=off` keeps LangGraph step checkpoints in memory (`MemorySaver`). Transient run payloads and generated artifacts still live in `OUTPUT_ROOT` and `runs.sqlite3` for the 24-hour retention window (`OUTPUT_RETENTION_HOURS = 24`). Users supply their own provider key per request; set `POLAR_LICENSE_REQUIRED=true` to gate runs after the 2 free trial runs.

## Key environment variables

Copy `.env.example` to `.env` for the complete list with comments. The main runtime settings in `agent/config.py`, `server/app.py`, and `server/polar_license.py` are:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `groq` | Provider family: `groq`, `gemini`, `openai`, `anthropic`, `openrouter`, `ollama`, `lmstudio`, or `openai-compatible`. |
| `GROQ_API_KEY` | empty | Shared server API-key slot across configured cloud providers (optional for unauthenticated local endpoints). |
| `PRIMARY_MODEL` | `openai/gpt-oss-120b` | Tier 1 model for `LLM_PROVIDER=groq`. |
| `FALLBACK_MODEL` | `openai/gpt-oss-20b` | Tier 2 fallback model within the same vendor. |
| `EMERGENCY_MODEL` | `qwen/qwen3.8-27b` | Tier 3 fallback model within the same vendor. |
| `INTERVIEW_PREP_MODEL` | `EMERGENCY_MODEL` | Model override for the interview prep branch. |
| `LLM_BASE_URL` | empty | Custom OpenAI-compatible endpoint URL (for example Ollama `http://localhost:11434/v1` or LM Studio `http://localhost:1234/v1`). |
| `MAX_ITERATIONS` | `2` | Maximum draft/polish iterations before fanning out to cover letter and interview prep. |
| `SCORE_THRESHOLD` | `80` | Target composite score for the ATS + LLM quality gate. |
| `PROFILE_DB_PATH` | `data/profile.sqlite3` | SQLite path for persistent Journey and Proof Vault storage; set to `off` to disable `profile.sqlite3`. |
| `CHECKPOINTER_DB_PATH` | `data/checkpoints/checkpoints.sqlite3` | SQLite path for LangGraph step checkpoints; set to `off` (`none`/`memory`) to use in-memory `MemorySaver`. |
| `ALLOW_LOCAL_LLM_PROVIDERS` | auto | Allows per-request loopback Ollama/LM Studio endpoints (`true`/`false`); defaults to `true` only on local binds. |
| `APP_BIND_HOST` | `127.0.0.1` | Host checked for local-vs-public bind safety warnings and SSRF defaults. |
| `ALLOWED_ORIGINS` | empty | Comma-separated allowlist of explicit `http://` or `https://` CORS origins (wildcards rejected). |
| `MAX_CONCURRENT_RUNS` | `1` | Maximum concurrent Step 1/Step 2 pipeline runs (clamped `1..16`). Keep `1` on local or shared-key hosts to protect TPM quota; raise (for example `4`) on pure-BYOK hosted servers. |
| `TRUSTED_PROXY_HOPS` | `0` (`1` on Cloud Run) | Number of proxy hops counted from the right of `X-Forwarded-For` for per-IP rate limiting. |
| `SKIP_STARTUP_HEALTHCHECK` | unset | Set to `1` to skip the startup provider check and enable hosted BYOK Settings copy. |
| `POLAR_LICENSE_REQUIRED` | `false` | Set to `true` on hosted deployments to require a Polar license key after free trial runs. |
| `APP_AUTH_USERNAME` | empty | HTTP Basic Auth username (both username and password required to enable auth). |
| `APP_AUTH_PASSWORD` | empty | HTTP Basic Auth password (both username and password required to enable auth). |

## Testing and verification

Run these checks from the repository root (Python) and subproject directories:

```bash
# Python test suite (with coverage gate matching CI)
pytest tests/ -v -n auto --dist loadfile --cov=agent --cov=server --cov-report=term --cov-fail-under=84 -rs

# Targeted Python subset (docs, server, extension readiness, API contract)
pytest tests/test_prose_guard.py tests/test_server.py tests/test_extension_readiness.py tests/test_privacy_copy.py tests/test_api_contract.py -q
```

```bash
# Frontend and Chrome extension checks (matching CI, plus standalone typecheck)
cd frontend
npx tsc -b --noEmit
npm run lint
npm run build
npm run typecheck:extension
npm run test
npm audit --omit=dev --audit-level=high
npm run build:extension
```

```bash
# Marketing and legal site checks
cd site
npm run check
npm run build
```

## License and attribution

Canto is released under the MIT License; see [LICENSE](LICENSE).

Resume template layouts draw from Jake Gutierrez's single-page LaTeX resume template (`jake`) and MIT-licensed `r3sume` layout inspiration for the Modern and Classic template options (`r3sume-modern`, `r3sume-classic`).
