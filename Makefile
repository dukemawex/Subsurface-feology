.PHONY: train eval report lint format

train:
	python -m src.train experiment=$(EXP)

eval:
	python -m src.eval.backtesting

report:
	python -c "import reports; reports.generate()" 2>/dev/null || \
	python -c "
import os, datetime
os.makedirs('reports', exist_ok=True)
with open('reports/eval_report.html', 'w') as f:
    f.write('<html><body><h1>Eval Report</h1><p>Generated: ' + str(datetime.datetime.utcnow()) + '</p></body></html>')
print('Report written to reports/eval_report.html')
"

lint:
	ruff check src/ tests/ && black --check src/ tests/

format:
	ruff check --fix src/ tests/ && black src/ tests/
