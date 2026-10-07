.PHONY: setup check lint test fixture run-synthetic eval perf licence-report demo serve docs-contracts clean

UV ?= uv

# Ignore a VIRTUAL_ENV inherited from another project; uv uses ./.venv
unexport VIRTUAL_ENV

setup:
	$(UV) sync --extra api --extra video --group dev
	$(UV) run pre-commit install || true

lint:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

typecheck:
	$(UV) run mypy src/raasta/core src/raasta/api src/raasta/db

test:
	$(UV) run pytest

check: lint typecheck test

fixture:
	$(UV) run raasta fixture build

run-synthetic:
	$(UV) run raasta run --corridor synthetic

eval:
	$(UV) run raasta eval

perf:
	$(UV) run raasta perf

licence-report:
	$(UV) run raasta licence-report

docs-contracts:
	$(UV) run raasta docs contracts

serve:
	$(UV) run uvicorn raasta.api.app:app --reload

demo:
	@echo "make demo is implemented in the hosting task (E5)"

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache dist build
