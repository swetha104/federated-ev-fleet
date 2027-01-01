"""MCP server over the MLflow runs: tools return facts about FL experiments, the assistant explains them.

Start it from the repo root (MLflow's default store is ./mlflow.db), or set MLFLOW_TRACKING_URI:
    uv run --extra mcp python -m evfl.mcp_server
"""

from fastmcp import FastMCP
from mlflow import MlflowClient

mcp = FastMCP("evfl")

# The params that tell runs apart in scripts/experiments.sh; the rest are the same in every run.
KEY_PARAMS = ("strategy", "num_clients", "rounds", "local_epochs", "finetune_epochs", "dropout", "dp_noise")


@mcp.tool(annotations={"readOnlyHint": True})
def list_runs(experiment: str = "evfl-ev") -> list[dict]:
    """List the federated runs of an experiment ("evfl-ev" for EVs, "evfl-cs" for charging stations),
    newest first: name, status, the settings that differ between runs, and the final-round median R²
    (global model, and fine-tuned if the run fine-tuned). dropout is the share of sampled clients that
    fail each round; dp_noise > 0 means the run used differential privacy (DP-SGD) with that noise multiplier."""
    client = MlflowClient()
    runs = client.search_runs([_experiment_id(client, experiment)], order_by=["attributes.start_time DESC"])
    rows = []
    for run in runs:
        metrics = run.data.metrics  # the last logged value of each metric, i.e. the final round
        row = {"name": run.info.run_name, "status": run.info.status}
        row |= {k: run.data.params[k] for k in KEY_PARAMS if k in run.data.params}
        for key in ("r2_median", "r2-ft_median"):
            if key in metrics:
                row[key] = round(metrics[key], 3)
        rows.append(row)
    return rows


@mcp.tool(annotations={"readOnlyHint": True})
def compare_runs(names: list[str], metric: str = "r2_median", experiment: str = "evfl-ev") -> dict:
    """Compare 2-4 runs on one metric over the federated rounds. Per run: the final value, the best value and
    its round, and the curve as [round, value] pairs. Metrics are medians over clients, e.g. r2_median,
    mae_median, mse_median; with fine-tuning also r2-ft_median and mae-ft_median. Use list_runs for the names."""
    if not 2 <= len(names) <= 4:
        raise ValueError(f"Give 2 to 4 run names, not {len(names)}.")
    client = MlflowClient()
    exp_id = _experiment_id(client, experiment)
    compared = []
    for name in names:
        # Newest run of that name: MLflow allows duplicate names, and a rerun should replace the old one.
        runs = client.search_runs(
            [exp_id], f"attributes.run_name = '{name}'", order_by=["attributes.start_time DESC"], max_results=1
        )
        if not runs:
            known = [r.info.run_name for r in client.search_runs([exp_id])]
            raise ValueError(f"No run {name!r} in {experiment!r}; runs: {known}")
        run = runs[0]
        if metric not in run.data.metrics:
            raise ValueError(f"Run {name!r} has no metric {metric!r}; it has: {sorted(run.data.metrics)}")
        curve = sorted((m.step, round(m.value, 3)) for m in client.get_metric_history(run.info.run_id, metric))
        best = (min if metric.startswith(("mae", "mse")) else max)(curve, key=lambda point: point[1])
        compared.append(
            {
                "name": name,
                "final": curve[-1][1],
                "best": best[1],
                "best_round": best[0],
                "curve": [list(point) for point in curve],
            }
        )
    return {"metric": metric, "lower_is_better": metric.startswith(("mae", "mse")), "runs": compared}


def _experiment_id(client: MlflowClient, experiment: str) -> str:
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        names = [e.name for e in client.search_experiments()]
        raise ValueError(f"No experiment {experiment!r}; available: {names}")
    return exp.experiment_id


if __name__ == "__main__":
    mcp.run()
