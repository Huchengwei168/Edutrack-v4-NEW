# EduTrack · Learning Feedback Hub

> The **downstream analytics layer of a marking system**: the marking system does the "grading", while EduTrack explains "why you lost marks, how to fix it, and helps you truly understand it".
>
> Teachers upload a real exam paper and a scorebook, then publish it; students log in with **their own student ID** to see per-question breakdowns, wrong answers, and AI advice — **students type nothing**: their only input is describing their reasoning to the AI.

| | |
|---|---|
| Live app | https://edutrack-v4-new.streamlit.app/ |
| Course | INT6181 Applied Programming with Python · Group Project |
| Stack | Python · Streamlit · pandas / openpyxl · pdfplumber · Plotly · SQLite · DeepSeek |
| AI model | `deepseek-flash` (bring your own API Key; the Key is kept only in the current browser session) |
| Status | Deployed and end-to-end tested (upload → AI extraction → review → score import → publish → student AI Q&A) |

> This README is **walkthrough documentation**: the first half targets **users** (prerequisites, dependencies, how to run, how to use), the second half targets **contributors** (code architecture, conventions, known limitations).

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Dependencies](#2-dependencies)
3. [How to Run](#3-how-to-run)
4. [AI Configuration (DeepSeek Key)](#4-ai-configuration-deepseek-key)
5. [Usage Guide (for users)](#5-usage-guide-for-users)
6. [Developer Guide & Architecture (for contributors)](#6-developer-guide--architecture-for-contributors)
7. [Known Limitations](#7-known-limitations)
8. [Sample Data](#8-sample-data)
9. [Project Structure](#9-project-structure)
10. [Testing](#10-testing)
11. [References](#11-references)

---

## 1. Prerequisites

**Online only**: just a modern browser (Chrome / Edge / Safari / Firefox) and a **DeepSeek API Key** (see §4). Nothing to install.

**Local run / further development** additionally requires:

| Item | Requirement |
|---|---|
| Python | **3.10+** |
| Package manager | `pip` (a `venv` is recommended) |
| Streamlit | **≥ 1.37** (see `requirements.txt`; page navigation is done via a sidebar radio, not `st.navigation`) |
| Network | Ability to reach the DeepSeek API (`https://api.deepseek.com`) |
| AI Key | AI features (extraction / parsing / Q&A) require a DeepSeek API Key |

---

## 2. Dependencies

Managed by `Edutrack-v4-NEW-main/requirements.txt` (`pip install -r requirements.txt`):

| Package | Version | Purpose |
|---|---|---|
| `streamlit` | ≥1.37 | Web UI and page framework |
| `pandas` | ≥2.1 | Scorebook parsing, wide-to-long reshaping, statistics |
| `openpyxl` | ≥3.1 | Read `.xlsx` scorebooks |
| `xlrd` | ≥2.0 | Legacy `.xls` scorebooks |
| `pdfplumber` | ≥0.11 | Text-based PDF exam extraction |
| `plotly` | ≥5.22 | Radar / line / heatmap charts |

> Notes: **docx is parsed without python-docx** — the code reads `word/document.xml` directly with the standard library `zipfile` + `xml.etree`. DeepSeek is called with the standard library `urllib` (no `requests`/`openai` SDK). The database uses the standard library `sqlite3`.

---

## 3. How to Run

### Option A: Run online (recommended, zero install)

1. Open in a browser: **https://edutrack-v4-new.streamlit.app/**
2. Prepare a **DeepSeek API Key** (see §4).
3. Follow §5 "Usage Guide".

### Option B: Run locally (developer)

```bash
# 1) Enter the code directory (source lives in Edutrack-v4-NEW-main/)
cd Edutrack-v4-NEW-main

# 2) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 3) Install dependencies
pip install -r requirements.txt

# 4) Start the Streamlit app (entry point: app.py)
streamlit run app.py
```

The terminal prints a local URL (default `http://localhost:8501`); open it in your browser.

> On first run, a SQLite file `edutrack.db` is created automatically next to `app.py` (empty tables created by `init_db()`, no seeded data).

---

## 4. AI Configuration (DeepSeek Key)

This project ships **no server-side Key**; AI features require your own DeepSeek Key:

1. After login, find the **"DeepSeek AI 配置"** (DeepSeek AI configuration) card.
2. Enter your Key in **"DeepSeek API Key"**.
3. Keep the model name as `deepseek-flash` (or any model available to your account).
4. Click **"保存 AI 配置"** (Save) → **"测试连接"** (Test connection); `DeepSeek 已连接` means success.

> ⚠️ The Key is **kept only in the current browser session**: after a page refresh, account switch, or new window you must re-enter it.

---

## 5. Usage Guide (for users)

### 5.1 Teacher side (configure once per exam)

1. Register / log in to the **teacher** side and configure the DeepSeek Key (§4).
2. **"上传试卷" (Upload exam)**: fill in exam name / subject / class, upload the paper (docx / PDF / txt …), and click "Upload and extract with DeepSeek" — the system **extracts question numbers, stems, options, and per-question marks via AI** and creates the exam.
3. **"题目核对" (Review questions)**: verify the extracted structure and click "确认本卷题目" (Confirm questions) at the bottom.
4. **"导入成绩" (Import scores)**: select the exam, upload the scorebook (xlsx) exported by the marking system, and confirm the preview.
5. Click **"确认发布" (Publish)**; the exam becomes visible on the student side.

### 5.2 Student side (zero input)

1. Register / log in to the **student** side using a **student ID from the scorebook** (the ID must match a score record to see the exam).
2. See the teacher-published exam under **"我的考试" (My exams)**.
3. **"逐题答疑" (Per-question Q&A)**: view the question and score, then describe **your reasoning** in the input box (e.g., "For Q2 I chose B because …"). The AI uses **guiding questions** to help you locate the error (it does not hand out the answer) and gives study advice.

---

## 6. Developer Guide & Architecture (for contributors)

> This section helps new contributors understand the codebase quickly. The business source lives in `Edutrack-v4-NEW-main/app.py` — a single-file Streamlit app (~3000 lines, easy to deploy); styling is in `edutrack.css`, dependencies in `requirements.txt`. `app.py` starts with a module docstring and its functions are generally type-annotated (Type Hints).

### 6.1 Code structure (logical sections within one file)

`app.py` is organised into function groups:

| Concern | Key functions / objects |
|---|---|
| Config & database | `DB_PATH` (`edutrack.db`), `db_connect()`, `init_db()` (creates empty tables, no seeded data) |
| Accounts & auth | `hash_password()`, `create_user()`, `authenticate_user()` |
| AI (DeepSeek) | `get_ai_key()`, `get_ai_model()`, `deepseek_chat()` (auto-retry on 408/429/5xx), `parse_json_response()`, `normalize_questions()` |
| Exam parsing (upload) | `extract_exam_upload()` (docx / pdf / txt / image), `analyze_exam_upload()` |
| Exams & questions | `save_exam()`, `get_exams()`, `get_questions()`, `update_question()`, `update_questions_batch()`, `mark_exam_verified()` |
| Score import | `parse_scorebook()`, `read_xlsx_without_openpyxl()` (fallback when openpyxl is unavailable), `save_scores()`, `publish_exam()` |
| Answer sheets / reports / interventions | `save_answer_sheet()`, `get_topic_stats()`, `save_intervention()`, `build_wrong_book_docx()` |
| Page rendering (UI) | `render_*()`: login, teacher dashboard, upload exam, review questions, import scores, upload answer sheets, class report, teacher intervention, student dashboard, exam report, student profile, per-question Q&A, answer sheets, etc. |
| Routing & shell | `sidebar()` (radio navigation + AI status + logout), `main()` (`init_db` → `inject_css` → auth → dispatch by page) |

### 6.2 Database tables (SQLite, created at runtime)

`edutrack.db` lives next to `app.py` and is created on first run by `init_db()` — **6 tables**:

| Table | Purpose |
|---|---|
| `users` | Account, password hash, role (student / teacher) |
| `exams` | Exams (name, subject, class, publish status, …) |
| `questions` | Questions (number, type, stem, options, answer, marks, knowledge point, explanation) |
| `scores` | Score long table `(student_id, question_no, score)` |
| `answer_sheets` | Per-question answer-sheet cropped images (keyed by student ID + question number) |
| `interventions` | Teacher intervention records |

### 6.3 Core data flow

```
Exam file (docx/pdf/txt/image) ─ extract_exam_upload ─▶ text/image
                         │  deepseek_chat (AI extraction)
                         ▼
            normalize_questions ─▶ save_exam / update_questions_batch
Scorebook xlsx ─ parse_scorebook ─▶ (student_id, question_no, score) long table ─ save_scores
                         │  publish_exam
                         ▼
              SQLite (edutrack.db, 6 tables)
        ┌────────────────┴────────────────┐
        ▼                                  ▼
 Teacher (upload/review/import/report)   Student (per-question Q&A + render_ai_box guiding AI)
```

### 6.4 File parsing implementation (technical notes)

- **docx**: unzip with `zipfile`, read `word/document.xml`, extract paragraph text with `xml.etree` — **no python-docx dependency** (avoids cloud deployment failures from stale dependencies).
- **pdf**: `pdfplumber` `extract_text()` per page; if there is no text layer, it asks the user to upload a clear image instead.
- **xlsx**: prefer `openpyxl` / `pandas`; also provides a pure-standard-library fallback `read_xlsx_without_openpyxl()`; legacy `.xls` uses `xlrd`.
- **images**: encoded as `data:` URLs (base64) for the multimodal model.
- **AI calls**: standard-library `urllib` to `https://api.deepseek.com/chat/completions`, with exponential-backoff retry and Chinese error messages.

### 6.5 Coding conventions (aligned with the course documentation requirements)

- **Docstrings** describe purpose, arguments, and return values; **Type Hints** are used (`def f(x: int) -> bool:`).
- **Comments explain "why", not "what"** (e.g., noting why docx is read via zipfile).
- **DRY**: avoid restating what the code does; keep docs and code maintained together.
- Recommended: add `pytest` unit tests for `parse_scorebook` / `read_xlsx_without_openpyxl` / `normalize_questions` / `get_topic_stats` (see §10).

---

## 7. Known Limitations

- **Zero pre-seeding**: the platform seeds no exams/questions/scores/students; everything comes from teacher uploads and scorebook matching.
- **No handwriting recognition**: answers are shown as cropped reading-scanner images only; the student's own reasoning is the core input for AI diagnosis.
- **Bring-your-own AI Key**: no server-side Key; all AI features depend on the DeepSeek Key the user enters; the Key is session-only.
- **Non-persistent session**: refreshing or reopening the page requires logging in again and re-entering the Key (current behaviour).
- **AI context**: in per-question Q&A, if the stem/options are not fully included, the AI may ask for them (future improvement: inject stem, options, and the student's answer into the context).
- **Data persistence**: locally, data is written to `Edutrack-v4-NEW-main/edutrack.db`; on Streamlit Community Cloud this SQLite file is **instance-local temporary storage** and may be reset to an empty database after an app restart/redeploy.
- **Compatibility**: multi-browser compatibility and mobile responsiveness have not been specifically tested.

---

## 8. Sample Data

| File | Description |
|---|---|
| `例子-高考英语模拟卷(1).docx` | 45-question English mock paper (100 marks) — for "upload exam → AI extraction" |
| `例子-英语小题分成绩表-50人(1).xlsx` | 50-student scorebook (student IDs 2026030201–250) — for "import scores" |
| `2025-2026第二学期期中考试/` | Real mid-term papers (Grades 7–12, multiple subjects; 103 files: papers / answer sheets / keys) |

> Suggested demo: upload `例子-高考英语模拟卷` → import `例子-英语小题分成绩表-50人` → publish → log in as student ID `2026030201` to try the AI Q&A.

---

## 9. Project Structure

```
INT6181python—final project/
├── README.md / README_EN.md            # This file (app guide / how to run), Chinese / English
├── Edutrack-v4-NEW-main/               # Application source: app.py (entry) + edutrack.css + requirements.txt
├── EduTrack-功能流程规格-v3.md/.html    # Product positioning and functional flow spec (project docs)
├── EduTrack-网站测试文档.md/.html/.docx # System test document (incl. end-to-end AI test + screenshots)
├── EduTrack网址使用教程new(1).docx       # User tutorial
├── 例子-高考英语模拟卷(1).docx           # Sample exam paper
├── 例子-英语小题分成绩表-50人(1).xlsx    # Sample scorebook
├── 2025-2026第二学期期中考试/           # Real mid-term papers (multiple subjects)
└── 测试截图/                            # Test screenshots (01–11)
```

---

## 10. Testing

- Full testing is in **`EduTrack-网站测试文档` (md / html / docx)**: test cases, defect list, and screenshots.
- Key end-to-end results recorded: a real paper was extracted by the AI as **45/45 questions**; a 50-student scorebook was imported and published; the student side correctly showed the student's own score by ID; the student AI Q&A produced **guiding (Socratic) responses**.
- Recommended: add `pytest` unit tests for `parse_scorebook`, `read_xlsx_without_openpyxl`, `normalize_questions`, `get_topic_stats` (coverage ≥ 70%) and run `pylint`.
- Online test accounts:

| Role | Account | Password |
|---|---|---|
| Teacher | `qa_teacher_2026` | `Teacher123` |
| Student | `2026030201` (Zhang Xiaoming) | `Test123456` |

---

## 11. References

- Product positioning, two workflows, data-ingestion spec, AI intervention points, three-tier parsing fallback: see `EduTrack-功能流程规格-v3.md`.
- Evaluation dimensions (knowledge-point accuracy, import correctness, AI interaction effectiveness, code quality, etc.): see §9 of the spec document.
- Python documentation: PEP 257 (Docstring Conventions), PEP 484 (Type Hints).

---

This project is a Group Project submission for the INT6181 *Applied Programming with Python* course; any third-party sample papers/scorebooks are used only for system testing and demonstration.
