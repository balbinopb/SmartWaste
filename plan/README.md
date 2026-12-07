# SmartWaste AI — Full Final Project Plan

**Course:** Computer Vision (Elective — 4th-Year Undergraduate)  
**Track:** Object Detection  
**Weight:** 25% of Final Course Grade  
**Team Members:**
1. **Balbino Pedro Baptista**
2. **Maliki Kadafa Tsaqif**
3. **Almer Akbar Alqifari**

---

## 1. Plan Documents Index

| File | Scope | Rubric Criteria Covered |
| :--- | :--- | :--- |
| [01_dataset_and_model.md](./01_dataset_and_model.md) | TACO dataset curation, YOLOv8n training, ONNX export, quantitative & qualitative evaluation | Criteria 3 (25%), 4 (10%), 6 (15%) |
| [02_application_and_deployment.md](./02_application_and_deployment.md) | Next.js (Vercel) + FastAPI/Gradio (HF Spaces) integration, testing, security & repo hygiene | Criteria 5 (15%), 7 (10%) |
| [03_technical_report_outline.md](./03_technical_report_outline.md) | 4–8 page IEEE/academic report structure, ≥3 cited papers, tables, figures & individual contributions | Criteria 1 (15%), 2 (5%), 6 (15%), 7 (10%) |
| [04_presentation_and_demo_script.md](./04_presentation_and_demo_script.md) | 8-minute slide script, live demo runbook, pre-demo checks & 5-minute Q&A bank | Criterion 8 (5%) + Week 15 Demo (15%) |

---

## 2. Current Project Status (Snapshot)

| Component | Status | Notes / Action Needed |
| :--- | :---: | :--- |
| Project Proposal (Week 5) | Done | `computer vision proposal.pdf` |
| System Design (`systemDesign.md`) | Done | Decoupled Next.js + FastAPI/Gradio architecture |
| AI Backend (Hugging Face Spaces) | Live (`RUNNING`) | `https://dafatsq-smartwaste-api.hf.space` (rate-limited, CORS locked, waiting on `best.onnx`/`best.pt`) |
| Web Frontend (Vercel) | Live (`Ready`) | `https://smartwaste-ai-delta.vercel.app` (turn off Deployment Protection before demo) |
| Trained Model (`best.pt` / `best.onnx`) | Pending Upload | Obtain Balbino's trained `best.pt` (or finalize TACO training), export `best.onnx`, upload to HF Space `models/` |
| Evaluation Metrics & Failure Analysis | Pending | Run full test-set evaluation (`mAP@50`, `mAP@50–95`, confusion matrix, per-class P/R, latency, failure cases) |
| Source Code Repo Cleanup | Pending | Commit `frontend/`, `backend/`, `systemDesign.md`, `plan/`, updated `README.md` with attribution & licenses |
| Technical Report (4–8 pages PDF) | Pending | Draft & export PDF before Week 14 LMS deadline |
| Final Presentation & Live Demo | Pending | Build 8-min slide deck + rehearse live demo & Q&A for Week 15 |

---

## 3. Grading Rubric Target Map (100 Points → Aim for 4/4 Everywhere)

| # | Criterion | Weight | What Earns "4 – Excellent" |
| :---: | :--- | :---: | :--- |
| 1 | Idea Originality & Problem Definition | 15% | Clearly framed campus/community waste inspection workflow; justify why **object detection** (localization + multi-item counting) beats image classification; differentiate from generic Kaggle trash classifiers (interactive reporting, CSV/JSON audit export, live camera scan). |
| 2 | Related Work / Literature Grounding | 5% | Cite and compare **≥3 relevant papers/models** (TACO dataset paper, YOLOv8/YOLO family, Faster R-CNN/SSD or waste-sorting CV studies) and position SmartWaste clearly against them. |
| 3 | Technical Approach & Model Implementation | 25% | Justify YOLOv8n + ONNX Runtime; compare baseline vs. fine-tuned; document preprocessing, thresholds (`conf`, `iou`), EXIF orientation handling, and edge cases. |
| 4 | Dataset Handling & Preprocessing | 10% | Document TACO 60-to-6 category remapping, class imbalance mitigation, cleaning, augmentations, and strict Train/Val/Test split (+ optional local campus evaluation set). |
| 5 | Application Development (UI/UX & Integration) | 15% | Live deployed Next.js + FastAPI web app with upload + webcam capture, instant 0 ms confidence slider, `<canvas>` box inspection, PNG/CSV/JSON exports, and robust `400`/`413`/`429`/`503` error handling. |
| 6 | Evaluation & Analysis of Results | 15% | Report Precision, Recall, `mAP@50`, `mAP@50–95`, per-class AP, confusion matrix, latency (ms), model size (MB), AND insightful qualitative success + failure case analysis. |
| 7 | Technical Report & Documentation | 10% | Clean 4–8 page PDF report + reproducible GitHub README with setup instructions, dependency files, and explicit third-party citations/licenses. |
| 8 | Presentation & Live Demo | 5% | Smooth 8-minute presentation, rehearsed live demo (HF Space warmed up beforehand), confident individual answers to 5-minute Q&A. |

---

## 4. Recommended 3-Person Ownership Split

To ensure balanced contributions (required for the individual contribution statement and individual Q&A):

| Owner | Primary Responsibilities | Key Deliverables |
| :--- | :--- | :--- |
| **Balbino Pedro Baptista** | Dataset curation (TACO 6-class mapping), YOLOv8n training/fine-tuning, ONNX export (`best.onnx`), initial prototype reference | `best.pt` & `best.onnx`, training notebook/script, dataset stats & split documentation |
| **Maliki Kadafa Tsaqif** | System architecture, Next.js frontend (Vercel), FastAPI/Gradio backend (HF Spaces), security (CORS + rate limiting), end-to-end integration & QA | `backend/`, `frontend/`, `systemDesign.md`, live deployments, latency benchmarks |
| **Almer Akbar Alqifari** | Evaluation protocol (quantitative metrics, confusion matrix, per-class P/R, local campus test photos, failure-case analysis), Related Work & Technical Report assembly | Evaluation notebook/plots, 4–8 page Technical Report PDF, slide deck coordination |

*(All 3 members review the final report, write their own individual contribution paragraph, and rehearse their assigned speaking segment + Q&A.)*

---

## 5. Master Execution Timeline (Remaining Weeks → Week 15)

| Phase | Target Window | Concrete Checklist |
| :--- | :--- | :--- |
| **Phase 1: Model Finalization & Upload** | Immediate (Next 2–3 days) | Confirm final TACO `best.pt`, export `best.onnx`, upload to `dafatsq/smartwaste-api/models/`, verify green **AI Engine Ready** on Vercel & local app. |
| **Phase 2: Evaluation & Local Campus Test** | Week 12–13 | Run full test-set evaluation (`mAP@50`, `mAP@50–95`, confusion matrix, per-class metrics), benchmark `.pt` vs `.onnx` speed/size, test on 10–20 real campus photos, document 4+ failure cases. |
| **Phase 3: App Polish & Repo Freeze** | Week 13 | Disable Vercel Deployment Protection for public demo access, test all error cases (`400`/`413`/`429`), commit all code & update root `README.md` with attribution & licenses. |
| **Phase 4: Technical Report & LMS Submission** | End of Week 14 | Finalize 4–8 page PDF report with all plots, tables, citations, and individual contribution statements; submit PDF + GitHub link on LMS before deadline. |
| **Phase 5: Live Demo & Presentation** | Week 15 | Rehearse 8-min presentation + 5-min Q&A twice; warm up HF Space 3 minutes before presenting; run live demo with prepared upload & camera test cases. |
