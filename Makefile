# Login Anomaly Detection — common tasks. Run `make help` for the list.
PYTHON  ?= python3.12
PY      := $(CURDIR)/.venv/bin/python
PIP     := $(CURDIR)/.venv/bin/pip
UVICORN := $(CURDIR)/.venv/bin/uvicorn
export TF_CPP_MIN_LOG_LEVEL := 3

.PHONY: help install install-backend install-frontend dev-backend dev-frontend build serve test typecheck experiments train-rba train-lanl api-key create-admin clean \
        lint audit test-unit test-integration test-e2e test-components test-playwright test-all

help:  ## show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-18s %s\n", $$1, $$2}'

install: install-backend install-frontend  ## install backend (venv) and frontend (npm) dependencies

install-backend:
	test -d .venv || $(PYTHON) -m venv .venv
	$(PIP) install -q -r backend/requirements-dev.txt

install-frontend:
	cd frontend && npm ci

dev-backend:  ## API with auto-reload on :8000 (docs at /docs)
	cd backend && $(UVICORN) app.main:app --reload --port 8000

dev-frontend:  ## Next.js dev server on :3000, proxies /api to :8000
	cd frontend && npm run dev

build:  ## static export of the dashboard to frontend/out (served by FastAPI at /)
	cd frontend && npm run build

serve: build  ## production-style: one server on :8000 for API + dashboard
	cd backend && $(UVICORN) app.main:app --port 8000

test:  ## backend test suite + frontend type check and component tests
	cd backend && $(PY) -m pytest -q
	cd frontend && npm run typecheck && npm run test:components

typecheck:
	cd frontend && npm run typecheck

# ---------------------------------------------------------------- QA, in the order they are meant to run
lint:  ## 1. static analysis: ruff, mypy, bandit (backend) + ESLint, tsc (frontend)
	cd backend && ../.venv/bin/ruff check . && ../.venv/bin/mypy app && ../.venv/bin/bandit -q -c pyproject.toml -r app scripts
	cd frontend && npm run lint && npm run typecheck

audit:  ## dependency CVE scan (pip-audit, npm audit)
	cd backend && ../.venv/bin/pip-audit -r requirements.txt --progress-spinner off
	cd frontend && npm audit --omit=dev

test-unit:  ## 2. backend unit tests
	cd backend && $(PY) -m pytest -q -m unit

test-integration:  ## 3. backend integration tests (API + SQLite + jobs)
	cd backend && $(PY) -m pytest -q -m integration

test-e2e: build  ## 4. end-to-end: CLI workflow and a real server process over HTTP (incl. serving the built dashboard)
	cd backend && $(PY) -m pytest -q -m e2e

test-components:  ## 5. frontend component tests (Vitest + Testing Library)
	cd frontend && npm run test:components

test-playwright: build  ## 6. browser tests in Chrome against the production build
	cd frontend && npm run test:e2e

test-all: lint test-unit test-integration test-e2e test-components test-playwright  ## every stage above, in order
	cd backend && $(PY) -m pytest -q --cov --cov-report=term:skip-covered

experiments:  ## multi-seed validation experiments -> docs/EXPERIMENTS.md (~15 min)
	cd backend && $(PY) scripts/run_experiments.py --seeds 3

train-rba:  ## train and evaluate on the real RBA login data (needs data/external, see docs/DATASET_RBA.md)
	cd backend && PY=$(PY) sh scripts/train_real.sh rba

train-lanl:  ## train and evaluate on the real LANL login data (needs data/external, see docs/DATASET_LANL.md)
	cd backend && PY=$(PY) TRAIN_FLAGS=--no-activate sh scripts/train_real.sh lanl

api-key:  ## print the administrator API key (scripts and the CLI; people sign in with email + password)
	@cd backend && $(PY) -m app.cli api-key

create-admin:  ## create a sign-in account: make create-admin EMAIL=you@example.com NAME="Your Name" (asks for the password)
	@test -n "$(EMAIL)" && test -n "$(NAME)" || { echo 'usage: make create-admin EMAIL=you@example.com NAME="Your Name"'; exit 2; }
	@cd backend && $(PY) -m app.cli create-account --email "$(EMAIL)" --name "$(NAME)"

clean:  ## remove build output and caches (keeps data and models)
	rm -rf frontend/.next frontend/out frontend/playwright-report frontend/test-results
	find backend -name __pycache__ -type d -prune -exec rm -rf {} +
