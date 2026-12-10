# MediBot — Intelligent Classical NLP & IR Assistant for Cloud-Based Hospital Appointment System

**MediBot** is an LLM-style multi-turn, streaming conversational assistant integrated into a **Cloud-Based Hospital Appointment System** (FastAPI, SQLAlchemy, PostgreSQL/SQLite, Redis, Docker). It delivers modern ChatGPT-style UX—context carry-over, slot corrections, RAG-style FAQ answers, and token-by-token SSE streaming—powered **100% by classical NLP and Information Retrieval algorithms** with **zero dependency on paid external LLM APIs**.

---

## System Architecture

```mermaid
flowchart LR
    U["Patient / Guest Browser UI"] -->|"POST /chat or GET /chat/stream (SSE)"| API["FastAPI Chatbot Service (:8001)"]
    U -->|"Hospital Portal + widget.js"| HWEB["Hospital Site (/hospital-site)"]
    API -->|"JWT Verify"| AUTH["JWT Auth Bridge"]
    API --> PRE["1. Preprocessing (NFKC + rapidfuzz + spaCy)"]
    PRE --> INT["2. Intent Classifier (all-MiniLM-L6-v2 + SVM / TF-IDF Baseline)"]
    PRE --> NER["3. Hybrid NER (spaCy + Regex + dateparser + live rapidfuzz)"]
    INT --> FSM["4. FSM Dialogue Manager"]
    NER --> FSM
    FSM <-->|"Session State & Slots"| RED[("Redis Session Store")]
    FSM -->|"FAQ Intent"| RET["5. Hybrid FAQ Retriever (BM25 + Dense Cosine + RRF)"]
    FSM -->|"Book / Reschedule / Cancel / Doctors"| HAPI["Hospital Appointment API (:8000)"]
    HAPI <--> PG[("PostgreSQL / SQLite DB")]
    API -->|"Feedback & Session Index"| PG
    FSM --> NLG["6. Template NLG Composer (Markdown + Cards)"]
    NLG -->|"SSE Token Stream (25ms/token)"| U
```

---

## Implemented Core Algorithms

| # | Module | Algorithm / Technique | Code Path |
|---|---|---|---|
| 1 | Preprocessing | Unicode NFKC, contraction expansion, Damerau-Levenshtein spell correction (`rapidfuzz`) against medical/doctor vocab with safe-English whitelist, spaCy lemmatization (`en_core_web_sm`) | [preprocess.py](chatbot/app/nlp/preprocess.py) |
| 2 | Intent Classification | Baseline: TF-IDF `(1,2)`-grams + Logistic Regression; Upgraded: `all-MiniLM-L6-v2` (384-d) + Cosine Similarity centroids & Calibrated SVM across 11 intents | [intent.py](chatbot/app/nlp/intent.py) |
| 3 | Entity Extraction | Regex (`5pm`, `17:00`, `APT-xxxx`, phones) + `dateparser`/weekday resolution (`"tomorrow"`, `"Friday"`, `"next Monday"`) + spaCy NER + live DB fuzzy matching | [entities.py](chatbot/app/nlp/entities.py) |
| 4 | Dialogue Manager | Frame-based Finite-State Machine (`IDLE`, `BOOKING_COLLECTING`, `BOOKING_CONFIRMING`, `RESCHEDULING_*`, `CANCELLING_*`) with mid-flow slot correction & Redis session carry-over | [dialogue.py](chatbot/app/nlp/dialogue.py) |
| 5 | Hybrid FAQ Retrieval | Sparse `BM25Okapi` (`rank_bm25`) + Dense `all-MiniLM-L6-v2` cosine similarity fused via Reciprocal Rank Fusion ($k=60$) and confidence thresholding | [retrieval.py](chatbot/app/nlp/retrieval.py) |
| 6 | Response Composer | Deterministic template-based NLG with randomized paraphrase variants, patient-name personalization, Markdown formatting, and confirmation cards | [composer.py](chatbot/app/nlp/composer.py) |
| 7 | Confidence & Fallback | Probability/cosine confidence gating (`< 0.45`) surfacing top-2 actionable intents as quick-reply chips; word-boundary emergency safety override (`108 / +91-80-4000-0108`) | [intent.py](chatbot/app/nlp/intent.py), [dialogue.py](chatbot/app/nlp/dialogue.py) |

---

## Intent Classifier Evaluation Results

Dataset: **332** unique labeled examples across **11 intents** (`chatbot/data/intents.json`).

| Model | 5-Fold Stratified CV | 80/20 Hold-out Accuracy (n=67) | Macro F1 |
|---|---:|---:|---:|
| Baseline: TF-IDF + Logistic Regression | 71.71% (±5.45%) | 76.12% | 0.7631 |
| Prototype: `all-MiniLM-L6-v2` + Cosine Centroid | 85.54% (±4.42%) | 85.07% | 0.8520 |
| **Upgraded: `all-MiniLM-L6-v2` + Calibrated SVM** | **91.28%** (±3.81%) | **89.55%** | **0.8959** |

Re-run training and evaluation anytime:
```bash
python -m chatbot.training.train_intent
python -m chatbot.training.evaluate
```

---

## Healthcare Safety & Privacy Guardrails
- **No Diagnosis or Prescription**: Symptom-related queries explicitly state that MediBot does not diagnose or prescribe and guide the user to book the appropriate specialist.
- **Priority-0 Emergency Bypass**: Keywords like `chest pain`, `heavy bleeding`, `unconscious`, `not breathing`, `stroke`, `seizure` bypass all active flows and authentication gates to immediately display the emergency helpline (`108 / +91-80-4000-0108`).
- **PII Masking**: Phone numbers (`******3210`), emails, and IDs are masked via [privacy.py](chatbot/app/services/privacy.py) before logging, storing session history, or saving feedback.
- **Guest vs. Authenticated Access**: Guests can ask hospital FAQs, visiting hours, and browse doctors; booking, rescheduling, and cancelling require a valid Hospital JWT token.

---

## Quick Start (Local Development)

1. Activate the virtual environment and run tests:
   ```bash
   .\.venv\Scripts\python.exe -m pytest
   ```
2. Start the combined Hospital + MediBot FastAPI server:
   ```bash
   .\.venv\Scripts\python.exe -m uvicorn chatbot.app.main:app --host 127.0.0.1 --port 8001
   ```
3. Open in your browser:
   - **Full ChatGPT-style UI:** http://127.0.0.1:8001/
   - **Hospital Site + Floating Widget Demo:** http://127.0.0.1:8001/hospital-site
   - **Demo Patient Credentials:** `demo@medicare.local` / `medibot123` (or click **Demo Patient Sign In** in the sidebar)

## Docker Compose Deployment

```bash
docker compose up --build
```
Services started:
- `postgres` (`:5432`) — PostgreSQL 16 database
- `redis` (`:6379`) — Redis 7 session memory
- `hospital-api` (`:8000`) — Cloud-Based Hospital Appointment System API
- `chatbot` (`:8001`) — MediBot NLP Service + Web UI

---

## API Endpoints

- `POST /chat` — Synchronous turn `{ session_id, message }` returning reply, intent, confidence, entities, state, card, and explainability.
- `GET /chat/stream?message=...&session_id=...&token=...` — Server-Sent Events streaming `metadata`, token-by-token `token` chunks (~25ms/token), and `done`.
- `GET /chat/history/{session_id}` — Fetch Redis-backed turn history and active slots.
- `GET /chat/sessions` — List recent conversations for the sidebar.
- `POST /chat/feedback` — Save thumbs up/down ratings (masked) to SQLAlchemy DB for retraining.
- `POST /auth/login`, `POST /auth/register`, `GET /doctors`, `GET /appointments` — Hospital Appointment System endpoints.

---

## College Viva Q&A

**1. Why does Sentence-Embedding + SVM outperform TF-IDF + Logistic Regression here?**  
TF-IDF represents text as sparse word-overlap vectors. If a user says *"heart doctor"* when training used *"cardiologist"*, TF-IDF sees zero feature overlap. `all-MiniLM-L6-v2` maps paraphrases into nearby points in a 384-dimensional semantic space, lifting 5-fold CV accuracy from **71.71%** to **91.28%**.

**2. Why use Damerau-Levenshtein instead of plain Levenshtein for spell correction?**  
Damerau-Levenshtein treats adjacent character transpositions (like `cancle` → `cancel` or `apointment` → `appointment`) as **1 edit** instead of 2, improving accuracy on typing slips while a safe-English whitelist and length guard (`>= 4`) prevent over-correcting words like `make`, `bring`, or timestamps like `5pm`.

**3. Why combine BM25 + Cosine Similarity with Reciprocal Rank Fusion (RRF)?**  
BM25 excels at exact identifiers (`Aadhaar`, `OPD`, `ICU`, `UPI`), while dense cosine similarity captures paraphrases (`papers` ↔ `documents`). Because BM25 scores and cosine scores have incompatible numerical scales, RRF ($1 / (60 + \text{rank})$) fuses rankings robustly without hyperparameter-sensitive score normalization.

**4. Why doesn't `"tomorrow evening"` fill the `time` slot?**  
`"Evening"` is a coarse time-of-day preference, not a bookable clock time. `EntityExtractor` separates `time_preference="evening"` from explicit clock patterns (`5pm`, `17:00`), so `DialogueManager` correctly asks the user to choose a concrete evening slot (`5:00 PM`, `6:00 PM`, `7:00 PM`).

**5. How does MediBot handle `"actually make it Friday"` mid-booking without restarting?**  
In `DialogueManager`, when the FSM is in `BOOKING_COLLECTING` or `BOOKING_CONFIRMING` and receives slot updates or correction markers (`actually`, `make it`, `instead`), it merges only the changed slot (`date`) into the existing Redis `SessionContext` frame while preserving `specialty`, `doctor_id`, and `patient_name`.

**6. How do you ensure zero hallucination and patient safety without an LLM?**  
Every clinical answer comes either from verified hospital FAQ entries (gated by retrieval confidence) or live SQLAlchemy/API queries. Symptom queries trigger non-diagnostic specialist-booking guidance, and red-flag keywords (`chest pain`, `bleeding`, `unconscious`) bypass all flows immediately with emergency helpline instructions.
