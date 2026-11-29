"""Pool the weights of the final models of many runs and report their distribution.

Finds `<run>/logs/models/model.pth` below a directory (one run per Slurm job) and
writes into the output directory

    combined_weight_metrics.json                  pooled metrics, per run, per weight type
    combined_histogram.csv                        histogram of all pooled weights
    combined_weight_distribution.png              histogram of all pooled weights
    combined_weight_distribution_by_type.png      one histogram per weight type
    per_run_weight_distribution_by_type.png       one line per run, one plot per weight type

Weight types: conv/linear weights, BN weight (gamma) and biases.

Example:
    uv run src/tools/combine_weight_distributions.py src.nn.model.smatable:FPModel \
        logs/hpc/smatable_fp32 logs/hpc/smatable_fp32/combined_weight_distribution
"""

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import matplotlib
import numpy as np
import typer
from torch.nn import Module
from torch.nn.modules.batchnorm import _BatchNorm

from src.tools.analyze_model_weights import _import_class, load_model

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_BINS = 50
GROUPS = ("conv/linear weights", "BN weight (gamma)", "biases")

app = typer.Typer()


def find_models(logs_dir: Path) -> dict[str, Path]:
    """Map the name of each run folder to its final `model.pth`."""
    models = {
        path.parents[2].name: path
        for path in sorted(logs_dir.glob("*/logs/models/model.pth"))
    }
    if not models:
        raise typer.BadParameter(f"No */logs/models/model.pth found in {logs_dir}")
    return models


def grouped_weights(model: Module) -> dict[str, np.ndarray]:
    """Flatten the parameters of a model into the weight types of `GROUPS`."""
    values: dict[str, list[np.ndarray]] = {group: [] for group in GROUPS}
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            if name == "bias":
                group = "biases"
            elif isinstance(module, _BatchNorm):
                group = "BN weight (gamma)"
            else:
                group = "conv/linear weights"
            values[group].append(parameter.detach().flatten().cpu().numpy())
    return {group: np.concatenate(arrays) for group, arrays in values.items() if arrays}


def summary(values: np.ndarray) -> dict[str, float]:
    return {
        "count": int(values.size),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std()),
    }


def histogram(
    values: np.ndarray, bins: int, value_range: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    return np.histogram(values, bins=bins, range=value_range)


def _bar(axis, values: np.ndarray, bins: int, title: str) -> None:
    counts, edges = histogram(values, bins, (values.min(), values.max()))
    axis.bar(edges[:-1], counts, width=np.diff(edges), align="edge")
    axis.axvline(values.mean(), color="red", linestyle="--", label="mean")
    axis.set_title(title, fontsize=10)
    axis.set_xlabel("weight value")
    axis.set_ylabel("count")
    axis.legend(fontsize=8)


def write_combined(
    model_class: Callable[[], Module], logs_dir: Path, output_dir: Path, bins: int
) -> None:
    models = find_models(logs_dir)
    per_run: dict[str, dict[str, np.ndarray]] = {}
    for run, path in models.items():
        per_run[run] = grouped_weights(load_model(model_class, path))

    pooled_by_group = {
        group: np.concatenate([weights[group] for weights in per_run.values()])
        for group in GROUPS
        if any(group in weights for weights in per_run.values())
    }
    pooled = np.concatenate(list(pooled_by_group.values()))

    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "pooled_all_runs": summary(pooled),
        "per_run": {
            run: summary(np.concatenate(list(weights.values())))
            for run, weights in per_run.items()
        },
        "groups": {group: summary(v) for group, v in pooled_by_group.items()},
    }
    (output_dir / "combined_weight_metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    counts, edges = histogram(pooled, bins, (pooled.min(), pooled.max()))
    with (output_dir / "combined_histogram.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["bin_lo", "bin_hi", "count"])
        writer.writerows(zip(edges[:-1], edges[1:], counts))

    figure, axis = plt.subplots(figsize=(8, 5))
    _bar(axis, pooled, bins, f"All weights of {len(per_run)} runs")
    figure.tight_layout()
    figure.savefig(output_dir / "combined_weight_distribution.png")
    plt.close(figure)

    figure, axes = plt.subplots(
        1, len(pooled_by_group), figsize=(4 * len(pooled_by_group), 3), squeeze=False
    )
    for axis, (group, values) in zip(axes.flat, pooled_by_group.items()):
        _bar(axis, values, bins, group)
    figure.tight_layout()
    figure.savefig(output_dir / "combined_weight_distribution_by_type.png")
    plt.close(figure)

    figure, axes = plt.subplots(
        1, len(pooled_by_group), figsize=(4 * len(pooled_by_group), 3), squeeze=False
    )
    for axis, (group, values) in zip(axes.flat, pooled_by_group.items()):
        value_range = (values.min(), values.max())
        for run, weights in per_run.items():
            if group in weights:
                counts, edges = histogram(weights[group], bins, value_range)
                axis.plot((edges[:-1] + edges[1:]) / 2, counts, linewidth=1, label=run)
        axis.set_title(group, fontsize=10)
        axis.set_xlabel("weight value")
        axis.set_ylabel("count")
    axes.flat[0].legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(output_dir / "per_run_weight_distribution_by_type.png")
    plt.close(figure)


@app.command()
def main(
    model_class: Annotated[
        Callable[[], Module],
        typer.Argument(
            help="Model class as 'package.module:ClassName'. It needs no arguments.",
            parser=_import_class,
            metavar="MODEL_CLASS",
        ),
    ],
    logs_dir: Annotated[
        Path,
        typer.Argument(
            help="Directory with one folder per run, each holding logs/models/model.pth.",
            exists=True,
            file_okay=False,
        ),
    ],
    output_dir: Annotated[Path, typer.Argument(help="Directory for the results.")],
    bins: Annotated[int, typer.Option(min=1, help="Bins of the histograms.")] = (
        DEFAULT_BINS
    ),
) -> None:
    """Pool the final weights of all runs and report their distribution."""
    write_combined(model_class, logs_dir, output_dir, bins)
    typer.echo(f"Wrote combined weight distribution to {output_dir}")


if __name__ == "__main__":
    app()
