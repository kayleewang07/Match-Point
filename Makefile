# Match Point: reproducible pipeline. Run `make all` after `make setup`.
PY := .venv/bin/python

.PHONY: setup db data ingest features train evaluate export tableau eda pipeline test app demo all clean-db

setup:            ## create virtualenv and install pinned dependencies
	python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt && .venv/bin/pip install -q -e .

db:               ## start PostgreSQL 16 in Docker (port 5544)
	docker compose up -d --wait

data:             ## download pinned source revision into data/raw and verify checksums
	bash scripts/download_data.sh

ingest:           ## parse, clean, load tables, run integrity checks (rerunnable)
	$(PY) -m matchpoint.ingest

features: ingest  ## SQL window-function features + chronological Elo -> model_rows
	$(PY) -m matchpoint.features

train:            ## tune on validation seasons, refit, predict holdout
	$(PY) -m matchpoint.modeling

evaluate:         ## five-pick simulation, bootstrap CI, calibration -> results/metrics.json
	$(PY) -m matchpoint.evaluate

export:           ## Pick Five demo JSON (results/ and docs/data/)
	$(PY) -m matchpoint.export_demo

tableau:          ## CSVs for the Tableau Public dashboard -> tableau/data/ (see tableau/README.md)
	$(PY) -m matchpoint.export_tableau

eda:              ## execute the EDA notebook in place
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb

pipeline: features train evaluate export eda

test:
	$(PY) -m pytest -q

app:              ## Streamlit "Pick Five"
	$(PY) -m streamlit run app/streamlit_app.py

demo:             ## serve the static GitHub Pages demo at http://localhost:8765
	$(PY) -m http.server 8765 --directory docs

all: db data pipeline test

clean-db:
	docker compose down -v
