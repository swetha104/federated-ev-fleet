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
    (global model, and fine-tuned if the run fine-tuned)."""
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        names = [e.name for e in client.search_experiments()]
        raise ValueError(f"No experiment {experiment!r}; available: {names}")
    runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"])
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


if __name__ == "__main__":
    mcp.run()
