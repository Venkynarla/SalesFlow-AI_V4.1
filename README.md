# SalesFlow AI Dashboard

GitHub-ready version extracted from the Colab notebook.

## What this app contains

- FastAPI backend
- Single-page dashboard in `frontend/index.html`
- Campaign and contact APIs
- Manual enrichment field support
- NVIDIA OpenAI-compatible AI drafting
- Email sending service
- Background follow-up scheduler
- Playwright-based enrichment attempt

## Project structure

```text
salesflow-ai/
├── backend/
│   ├── models/
│   ├── routers/
│   └── services/
├── frontend/
│   └── index.html
├── main.py
├── requirements.txt
├── Dockerfile
├── render.yaml
├── .env.example
└── .gitignore
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate   # Mac/Linux
# .venv\Scripts\activate  # Windows

pip install -r requirements.txt
playwright install chromium

cp .env.example .env
# edit .env and add your NVIDIA_API_KEY

uvicorn main:app --reload --port 8000
```

Open:

```text
http://localhost:8000
```

Health check:

```text
http://localhost:8000/api/health
```

## Push to GitHub

```bash
cd salesflow-ai

git init
git add .
git commit -m "Initial SalesFlow AI app"

git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/salesflow-ai.git
git push -u origin main
```

## Deploy free on Render + Supabase (recommended for real use)

Render's free disk is ephemeral (wiped on every redeploy/restart), so SQLite
will lose your data. Supabase gives you a free, persistent Postgres database
instead — takes about 5 minutes to wire up.

**1. Create the Supabase project**
1. Go to https://supabase.com → New Project (free tier is fine).
2. Wait for it to finish provisioning (~2 minutes).
3. Go to **Project Settings → Database → Connection string** and copy the
   **URI** under "Connection pooling" (recommended for serverless/Render —
   it looks like `postgresql://postgres.xxxx:[PASSWORD]@aws-0-region.pooler.supabase.com:6543/postgres`).
4. Replace `[PASSWORD]` with your actual database password.

**2. Deploy on Render**
1. Push this repo to GitHub (see above).
2. Render → **New Web Service** → connect your repo → environment **Docker** → free plan.
3. Add these environment variables:
   - `DATABASE_URL` = the Supabase connection string from step 1
   - `NVIDIA_API_KEY` = your key (or leave blank for fallback templates)
   - `NVIDIA_MODEL=meta/llama-3.1-8b-instruct`
   - `EMAIL_DEV_MODE=true` (set to `false` once your SMTP settings are ready)
   - `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_HOST=smtp.gmail.com`, `SMTP_PORT=587`
   - `SENDER_NAME` = your name
4. Deploy. The app auto-creates all tables (and auto-migrates any new
   columns) against Supabase on first boot — no manual SQL needed.
5. The **first account you register** on the live URL automatically becomes
   the platform admin.

Your app URL will look like `https://salesflow-ai.onrender.com` and your data
now survives redeploys, restarts, and sleep/wake cycles.

## Important notes

Render free tier gives a permanent URL, but the app may sleep after inactivity. When you open it again, it will wake up automatically (first request after sleep takes ~30-60s).

LinkedIn scraping may be blocked frequently. Use manual enrichment or a compliant enrichment API for reliable production results.

Multi-user notes: the first account ever registered becomes admin automatically. Admins can promote/demote other admins, restrict (block login for) any account, and monitor all user activity from the sidebar's **Admin Panel**. Everyone else only sees their own contacts and campaigns.

## What's new in v4.0

**1. Human-toned objection-handling drafts**
Every pipeline step now has a matching objection library. `GET /api/contacts/objections/catalogue`
lists objection types (not interested, "send me an email," too expensive, wrong person, etc.)
and which channels each applies to. `POST /api/contacts/{id}/objections/draft` with
`{"step": "cold_call", "objection": "send_email"}` returns a ready-to-use, human-toned
reply scoped to that exact channel — e.g. what to say on a call if they ask for an email,
or what to send by email if they say "not interested."

**2. ICP-mandatory contact imports with a batch-level keep/skip decision**
Bulk uploads now require a campaign (which always has an ICP — see #3), and every row
is checked against it. Rows that don't match are imported but flagged `icp_pending`;
the upload response tells you how many didn't match, and a single decision —
`POST /api/contacts/import-batches/{id}/decision` with `{"decision": "keep"}` or
`{"decision": "skip"}` — resolves the whole batch at once (no need to review 1,000 rows
one by one).

**3. Mandatory ICP + auto-prefixed campaign names**
`POST /api/campaigns/` now requires a non-empty `icp` object (titles/industries/keywords —
at least one). Campaign names are silently prefixed with the creator's name server-side —
"Test Campaign" created by Priya is stored as "Priya - Test Campaign" (idempotent, won't
double-prefix on edits).

**4 & 5. Contacts Intelligence Dashboard**
New `backend/routers/dashboard.py`, mounted at `/api/dashboard/*`, parallel to the admin
panel:
- `GET /api/dashboard/contacts/stats` — total contacts, technical vs. non-technical split,
  sub-category breakdown (development/testing/cloud/devops/data/security/product for
  technical; executive/sales/marketing/hr/finance/operations/other for non-technical),
  per-user counts, and ICP match/pending numbers.
- `GET /api/dashboard/contacts` — filterable by tech category/sub-category, owner, campaign,
  custom list, ICP match, or free-text search.
- `POST /api/dashboard/contacts/bulk/delete`, `/bulk/resegregate` (re-run classification
  after edits), `/bulk/assign-list` (assign to an existing list or spin up
  `new_list_name` on the fly) — plus `GET/POST/DELETE /api/dashboard/lists` for managing
  custom lists directly.
- Classification (`backend/services/icp.py`) runs on job title + company first and
  refines with enrichment text (LinkedIn headline/summary/skills) when present, and also
  generates the `pitch_suggestion` shown on the enrich/draft page.

**6. Richer, spam-free personalization — without storing LinkedIn passwords**
We did **not** implement LinkedIn credential storage + automated sign-in: storing a
user's LinkedIn password to automate login is a real credential-security risk and breaks
LinkedIn's Terms of Service (the fallout — account bans, exposure — lands on your users).
Instead, `backend/services/enrichment.py` adds `enrich_via_apify()`, which uses your own
Apify API token (`APIFY_API_KEY` in `.env`) to run a public LinkedIn-profile actor and pull
richer columns (headline, About, experience, skills) with no stored third-party password.
If no Apify key is set, enrichment falls back to the existing public-page scrape + Google
snippet fallback exactly as before. All drafts continue to run through the existing
anti-spam word/tone rules in `ai_generator.py`.

### Migration notes
- All new columns/tables are added by the existing auto-migration in
  `backend/models/database.py` — just redeploy, no manual SQL needed.
- **Existing campaigns created before v4.0 have no ICP.** They'll keep working for
  everything except new contact uploads, which now require the campaign to have an ICP —
  edit the campaign once (`PATCH /api/campaigns/{id}` with an `icp` object) to unblock imports.

