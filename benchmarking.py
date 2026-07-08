"""Reusable benchmark report helpers for MiCoTile."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def write_report_json(report: dict[str, Any], path: str | Path) -> None:
    """Write a MiCoTile benchmark report as pretty JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def write_report_csv(report: dict[str, Any], path: str | Path) -> None:
    """Write per-layer and per-operator benchmark rows as a compact CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "section",
                "name",
                "type",
                "latency_ms",
                "selected_path",
                "uses_tilelang",
                "reason",
            ],
        )
        writer.writeheader()

        for layer in report.get("layers", []):
            writer.writerow(
                {
                    "section": "layer",
                    "name": layer.get("name"),
                    "type": layer.get("type"),
                    "latency_ms": layer.get("latency_ms"),
                    "selected_path": "",
                    "uses_tilelang": "",
                    "reason": "",
                }
            )

        for op in report.get("operators", []):
            decision = op.get("decision") or {}
            writer.writerow(
                {
                    "section": "operator",
                    "name": op.get("name"),
                    "type": op.get("type"),
                    "latency_ms": "",
                    "selected_path": decision.get("selected_path"),
                    "uses_tilelang": decision.get("uses_tilelang"),
                    "reason": decision.get("reason"),
                }
            )
