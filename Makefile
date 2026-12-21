.PHONY: train eval report lint format test

train:
	@test -n "$(EXP)" || { echo "Set EXP=baseline|tcn|lookahead"; exit 2; }
	python -m src.train experiment=$(EXP)

eval:
	@test -n "$(MODEL)" -a -n "$(DATA)" -a -n "$(FEATURE_COLS)" -a -n "$(LABEL_COL)" || { \
		echo "Set MODEL, DATA, FEATURE_COLS, and LABEL_COL to trusted evaluation artifacts"; exit 2; }
	python -m src.eval.backtesting --model "$(MODEL)" --data "$(DATA)" \
		--feature-cols "$(FEATURE_COLS)" --label-col "$(LABEL_COL)"

report:
	python -m src.eval.report --input reports/metrics.json --output reports/eval_report.html

lint:
	ruff check src/ tests/ && black --check src/ tests/

format:
	ruff check --fix src/ tests/ && black src/ tests/

test:
	pytest tests/
