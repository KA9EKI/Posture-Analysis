"""Generate a Markdown calibration report with plots and suggested thresholds."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calibration.generate_config import SuggestionExplanation, suggest_parameters
from calibration.statistics import compute_feature_statistics, numerical_feature_columns


PERCENTILES = [5, 25, 50, 75, 90, 95, 99]


def _format_value(value: float) -> str:
    if not np.isfinite(value):
        return "0"
    if abs(value) >= 100:
        return f"{value:.1f}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _write_histograms(
    data: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for column in numerical_feature_columns(data):
        values = pd.to_numeric(data[column], errors="coerce").dropna().to_numpy()
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(values, bins=40, color="#4C78A8", edgecolor="white")
        ax.set_title(column)
        ax.set_xlabel("Raw value")
        ax.set_ylabel("Frame count")
        ax.grid(alpha=0.2)
        fig.tight_layout()

        path = output_dir / f"{column}_histogram.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths[column] = path

    return paths


def _markdown_table(data: pd.DataFrame) -> str:
    if data.empty:
        return "_No rows available._"

    display = data.copy()
    for column in display.columns:
        if pd.api.types.is_numeric_dtype(display[column]):
            display[column] = display[column].map(_format_value)
        else:
            display[column] = display[column].astype(str)

    headers = [str(column) for column in display.columns]
    rows = display.astype(str).values.tolist()
    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]

    def render_row(values: list[str]) -> str:
        cells = [value.ljust(widths[index]) for index, value in enumerate(values)]
        return "| " + " | ".join(cells) + " |"

    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join([render_row(headers), separator, *(render_row(row) for row in rows)])


def _percentile_table(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for column in numerical_feature_columns(data):
        values = pd.to_numeric(data[column], errors="coerce").dropna().to_numpy()
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        row: dict[str, float | str] = {"feature": column}
        for percentile in PERCENTILES:
            row[f"p{percentile}"] = float(np.percentile(values, percentile))
        rows.append(row)
    return pd.DataFrame(rows)


def _suggestion_sections(
    explanations: dict[str, SuggestionExplanation],
) -> list[str]:
    titles = {
        "motion_intensity_scale": "Motion Intensity Scale",
        "motion_energy_scale": "Motion Energy Scale",
        "active_velocity_px_s": "Active Velocity Threshold",
        "stability_variance_scale": "Stability Variance Scale",
        "frequency_scale_hz": "Frequency Scale Hz",
    }

    sections: list[str] = []
    for key, title in titles.items():
        explanation = explanations[key]
        sections.append(
            "\n".join(
                [
                    f"### {title}",
                    "",
                    explanation.statistic,
                    "",
                    f"Suggested value: `{_format_value(explanation.value)}`",
                    "",
                    f"Reason: {explanation.reason}",
                ]
            )
        )
    return sections


def generate_report(
    raw_features: str | Path = "raw_features.csv",
    statistics_csv: str | Path = "feature_statistics.csv",
    output: str | Path = "calibration_report.md",
    histogram_dir: str | Path = "calibration/histograms",
) -> Path:
    """Generate ``calibration_report.md`` from raw features and suggestions."""

    raw_path = Path(raw_features)
    data = pd.read_csv(raw_path)
    stats = compute_feature_statistics(raw_path)
    stats_output = Path(statistics_csv)
    stats_output.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(stats_output, index=False)

    _, explanations = suggest_parameters(raw_path)
    histograms = _write_histograms(data, Path(histogram_dir))
    percentiles = _percentile_table(data)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Calibration Report",
        "",
        f"Raw feature file: `{raw_path}`",
        f"Processed frames: `{len(data)}`",
        f"Videos: `{data['video'].nunique() if 'video' in data else 0}`",
        "",
        "## Summary Statistics",
        "",
        _markdown_table(stats),
        "",
        "## Suggested Parameter Values",
        "",
        *_suggestion_sections(explanations),
        "",
        "## Percentile Tables",
        "",
        _markdown_table(percentiles),
        "",
        "## Histograms",
        "",
    ]

    for column, path in histograms.items():
        relative = (
            path.relative_to(output_path.parent)
            if path.is_relative_to(output_path.parent)
            else path
        )
        lines.extend([f"### {column}", "", f"![{column}]({relative.as_posix()})", ""])

    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Generate a posture calibration report.")
    parser.add_argument("--raw-features", default="raw_features.csv")
    parser.add_argument("--statistics", default="feature_statistics.csv")
    parser.add_argument("--output", default="calibration_report.md")
    parser.add_argument("--histogram-dir", default="calibration/histograms")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    args = parse_args()
    output = generate_report(
        raw_features=args.raw_features,
        statistics_csv=args.statistics,
        output=args.output,
        histogram_dir=args.histogram_dir,
    )
    print(f"Calibration report saved to {output}")


if __name__ == "__main__":
    main()
