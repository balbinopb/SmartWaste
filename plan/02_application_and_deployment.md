# Plan 02 — Web Application, Integration & Deployment Checklist

*Covers Rubric Criteria 5 (15%) and 7 (10%).*

---

## 1. Deployed Production Architecture

| Layer | Platform | URL / Location | Cost |
| :--- | :--- | :--- | :---: |
| **Frontend** | Vercel (Hobby · Next.js 16) | `https://smartwaste-ai-delta.vercel.app` | \$0 |
| **AI Backend** | Hugging Face Spaces (Gradio + FastAPI) | `https://dafatsq-smartwaste-api.hf.space` | \$0 |
| **Swagger Docs** | FastAPI OpenAPI | `https://dafatsq-smartwaste-api.hf.space/docs` | \$0 |
| **Source Repo** | GitHub | `https://github.com/balbinopb/SmartWaste` | \$0 |

---

## 2. Remaining Integration & Polish Tasks

### 2.1 Before Demo / Evaluation
- [ ] **Upload trained checkpoint (`best.onnx` or `best.pt`)** to `dafatsq/smartwaste-api/models/` and confirm `/health` returns `"model_loaded": true`.
- [ ] **Disable Vercel Deployment Protection** at `https://vercel.com/dafatsqs-projects/smartwaste-ai/settings/deployment-protection` so lecturers, graders, and teammates can open `https://smartwaste-ai-delta.vercel.app` without logging into Vercel.
- [ ] **Verify CORS lockdown:** Confirm `ALLOWED_ORIGINS` on HF Spaces contains only your Vercel URLs + `http://localhost:3000`.
- [ ] **Connect GitHub → Vercel (optional):** If you want auto-deploys on `git push`, connect the repo in Vercel project settings (Root Directory = `frontend`).

### 2.2 End-to-End QA Test Matrix (Run Once Model Is Uploaded)
Verify every user journey and error-handling path required by Rubric Section 4.4:

| Test Case | Steps | Expected Result |
| :--- | :--- | :--- |
| **Healthy Startup** | Open `https://smartwaste-ai-delta.vercel.app` | Sidebar pill turns green (**AI Engine Ready**). |
| **Image Upload** | Upload a JPG/PNG waste photo → click **Run detection** | Original + annotated `<canvas>` appear side-by-side; KPI cards, table & latency (ms) populate. |
| **Live Slider (0 ms)** | Drag confidence slider from `25%` → `60%` → `10%` | Bounding boxes, counts, and table filter instantly with zero network calls. |
| **Row Highlight** | Hover over any row in Prediction Details table | Corresponding bounding box highlights on `<canvas>` while others dim. |
| **Camera & Auto-Scan** | Switch to **Camera** → click **Start Camera** → **Capture & Detect** + **Live Auto-Scan** | Captures frame over HTTPS, draws live detections, stops cleanly on **Stop Auto-Scan**. |
| **Exports** | Click **Annotated PNG**, **Summary CSV**, **Report JSON** | All 3 files download cleanly and reflect the active confidence threshold. |
| **Analytics & Persistence** | Process 2–3 images → open **Dashboard** & **Analytics** → refresh page | Bar chart, SVG donut chart, and recent scan table persist via `localStorage`. |
| **Error: Invalid File** | Rename a `.txt` file to `fake.jpg` and upload | Frontend/backend rejects cleanly with a clear error message (`400`), no crash. |
| **Error: Oversized File** | Upload a file > 10 MB | Rejected with clear 10 MB limit message (`413`). |
| **Error: No Detections** | Upload a blank wall / raise threshold to `95%` | Friendly empty-state prompt suggesting a lower threshold. |
| **Error: Rate Limit** | Send >30 requests in 1 minute to `/api/v1/detect` | Returns HTTP `429` with `Retry-After` header. |

---

## 3. Repository Hygiene & Documentation Checklist (Rubric Criterion 7)

Before the **Week 14 LMS submission**, ensure `https://github.com/balbinopb/SmartWaste` contains:
- [ ] Updated root `README.md` with:
  - Project summary, live Vercel & HF Spaces links, and screenshots of the app
  - Clear setup & local run instructions for both `backend/` and `frontend/`
  - Training/evaluation notebook or scripts (reproducible!)
  - **Explicit Attribution & License section** crediting:
    - Ultralytics YOLOv8 (AGPL-3.0 / Ultralytics license)
    - TACO Dataset (Proença & Simões, 2020 — MIT License)
    - Next.js, FastAPI, ONNX Runtime, Gradio
- [ ] Clean folder structure (`backend/`, `frontend/`, `notebooks/` or `training/`, `plan/`, `systemDesign.md`) — remove stray `__pycache__/*.pyc` files currently tracked in `components/__pycache__` and `utils/__pycache__`!
- [ ] No secrets, tokens, or `node_modules/` committed anywhere in Git history.
