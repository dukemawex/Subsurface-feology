"""Render an HTML report exclusively from real backtest metric JSON."""
from __future__ import annotations

import argparse
import html
import json
from datetime import UTC, datetime
from pathlib import Path


def generate_report(input_file: Path, output_file: Path) -> None:
    """Validate measured metrics and render them without inventing content."""
    metrics = json.loads(input_file.read_text(encoding="utf-8"))
    if not isinstance(metrics, dict):
        raise ValueError("Metric input must be a JSON object")
    required = ("backtest_f1", "backtest_inzone")
    values: dict[str, float] = {}
    for name in required:
        value = metrics.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a numeric measured metric")
        if not 0 <= float(value) <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
        values[name] = float(value)

    generated = datetime.now(UTC).isoformat()
    rows = "\n".join(
        f"<tr><th>{html.escape(name)}</th><td>{value:.6f}</td></tr>"
        for name, value in values.items()
    )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Backtest report</title></head>
<body><h1>Backtest report</h1>
<p>Generated {html.escape(generated)} from {html.escape(input_file.name)}.</p>
<table><tbody>{rows}</tbody></table>
<p>These values describe only the supplied evaluation artifacts.</p>
</body></html>
"""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/eval_report.html"))
    args = parser.parse_args()
    generate_report(args.input, args.output)


if __name__ == "__main__":
    main()
