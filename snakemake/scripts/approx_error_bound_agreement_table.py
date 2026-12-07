"""
Appendix table: the Figure 5 maps evaluated with diagonal and with exact patient distances.

All Figure 5 maps are trained with the diagonal Bures term (rule approx_error_bound_per_dataset).
The downstream evaluation (rule approx_error_bound_evaluate_dataset) scores each map with the
diagonal and with the exact Bures term and gives the Spearman correlation ``rho`` of the two
patient distance matrices. This script reports, per initialization and regularization setup,
rho, the relative approximation error, and KNN accuracy and ARI (average linkage) under both
evaluations: mean ± SD over the splits of each dataset, pooled over datasets as in the main
benchmark table.

Called via Snakemake ``script:`` directive. The ``snakemake`` object provides:
  snakemake.input.downstream_csvs — per-dataset Figure 5 downstream CSVs
  snakemake.params.inits          — initializations, in row order
  snakemake.params.variants       — variant name -> display name, in row order
  snakemake.params.train          — approx_error_bound.train (epochs for the caption)
  snakemake.params.weight         — regularization weight of the variants (for the caption)
  snakemake.params.n_datasets     — number of datasets (for the caption)
  snakemake.params.label          — LaTeX label
  snakemake.output.csv            — summary per init, variant and dataset (incl. "all")
  snakemake.output.table          — LaTeX table
  snakemake.log[0]
"""

import sys

sys.path.insert(0, snakemake.scriptdir)  # noqa: F821

from _benchmark_display import pooled_mean_std  # noqa: E402
from _utils import setup_logging  # noqa: E402

import pandas as pd  # noqa: E402

INIT_LABELS = {"orthonormal": "orthonormal", "random": "standard normal"}
# column -> (header, digits, scale); relative error in %
COLUMNS = {
    "rho": ("$\\rho$", 2, 1.0),
    "relative_approx_error": ("Rel. error (\\%)", 1, 100.0),
    "knn": ("Diag.", 2, 1.0),
    "knn_exact": ("Exact", 2, 1.0),
    "ari": ("Diag.", 2, 1.0),
    "ari_exact": ("Exact", 2, 1.0),
}


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over splits per dataset, then pooled over datasets (dataset "all")."""
    rows = []
    for (init, variant, dataset), group in frame.groupby(["init", "variant_name", "dataset"]):
        row = {"init": init, "variant_name": variant, "dataset": dataset, "n_splits": len(group)}
        for column, (_, _, scale) in COLUMNS.items():
            values = group[column] * scale
            row[f"{column}_mean"] = values.mean()
            row[f"{column}_sd"] = values.std(ddof=0) if len(values) > 1 else float("nan")
        rows.append(row)
    summary = pd.DataFrame(rows)

    pooled = []
    for (init, variant), group in summary.groupby(["init", "variant_name"]):
        row = {"init": init, "variant_name": variant, "dataset": "all", "n_splits": int(group["n_splits"].sum())}
        for column in COLUMNS:
            row[f"{column}_mean"], row[f"{column}_sd"] = pooled_mean_std(
                group[f"{column}_mean"].to_numpy(), group[f"{column}_sd"].to_numpy(),
                n=int(group["n_splits"].max()))
        pooled.append(row)
    return pd.concat([summary, pd.DataFrame(pooled)], ignore_index=True)


def latex_table(summary: pd.DataFrame, inits: list, variants: dict, epochs: int, weight: float,
                n_datasets: int, label: str) -> list[str]:
    pooled = summary[summary["dataset"] == "all"].set_index(["init", "variant_name"])
    body = []
    for init_idx, init in enumerate(inits):
        if init_idx:
            body.append("\\midrule")
        for variant_idx, (variant, display_name) in enumerate(variants.items()):
            if (init, variant) not in pooled.index:
                continue
            row = pooled.loc[(init, variant)]
            cells = [f"${row[f'{c}_mean']:.{d}f} \\pm {row[f'{c}_sd']:.{d}f}$" for c, (_, d, _) in COLUMNS.items()]
            init_label = INIT_LABELS.get(init, init) if variant_idx == 0 else ""
            body.append(f"{init_label} & {display_name} & " + " & ".join(cells) + " \\\\")
    n_splits = int(summary.loc[summary["dataset"] != "all", "n_splits"].max())
    return [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Maps learned with the diagonal Bures term (\\autoref{fig:regularization_ablation}, "
        f"weight {weight:g} for each regularizer, {epochs} epochs), evaluated with diagonal (Diag.) and exact "
        "(Exact) patient distances. $\\rho$ is the Spearman correlation between the two patient distance "
        "matrices, Rel. error the relative approximation error. Reported as mean$\\pm$SD over "
        f"{n_datasets} datasets with {n_splits} train-test splits.}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\linewidth}{!}{",
        "\\begin{tabular}{ll" + "c" * len(COLUMNS) + "}",
        "\\toprule",
        " & & & & \\multicolumn{2}{c}{KNN} & \\multicolumn{2}{c}{ARI} \\\\",
        "\\cmidrule(lr){5-6} \\cmidrule(lr){7-8}",
        "Init. & Regularization & " + " & ".join(header for header, _, _ in COLUMNS.values()) + " \\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]


def run(snakemake):
    logger = setup_logging(snakemake.log[0])
    frame = pd.concat([pd.read_csv(path) for path in snakemake.input.downstream_csvs], ignore_index=True)
    summary = summarise(frame)
    summary.to_csv(snakemake.output.csv, index=False)
    lines = latex_table(summary, list(snakemake.params.inits), dict(snakemake.params.variants),
                        int(snakemake.params.train["max_iter"]), float(snakemake.params.weight),
                        int(snakemake.params.n_datasets), str(snakemake.params.label))
    with open(snakemake.output.table, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"Wrote: {snakemake.output.csv}, {snakemake.output.table}")


run(snakemake)  # noqa: F821
