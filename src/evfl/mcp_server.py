"""MCP server over the MLflow runs: tools return facts about FL experiments, the assistant explains them.

Start it from the repo root (MLflow's default store is ./mlflow.db), or set MLFLOW_TRACKING_URI:
    uv run --extra mcp python -m evfl.mcp_server
"""

import json
import math
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import mlflow
import numpy as np
from fastmcp import FastMCP
from mlflow import MlflowClient

mcp = FastMCP("evfl")

# The params that tell runs apart in scripts/experiments.sh; the rest are the same in every run.
KEY_PARAMS = ("strategy", "num_clients", "rounds", "local_epochs", "finetune_epochs", "dropout", "dp_noise")

# start_experiment runs `python -m evfl.run` from the repo root, writing to outputs/<name>.
ROOT = Path(__file__).resolve().parents[2]
ACTIVE = "outputs/mcp-active.json"  # the one run started through MCP that may still be going
# Guards: an assistant may start runs, but only small ones, one at a time, with known settings.
LIMITS = {"num_clients": (2, 50), "rounds": (1, 40), "local_epochs": (1, 5), "finetune_epochs": (0, 5)}
STRATEGIES = ("fedavg", "fedadam", "fault-tolerant")
_processes: dict[int, subprocess.Popen] = {}  # runs started by this server process, by PID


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
        if row.get("strategy") == "fedadam":  # the server-side learning rate only exists for FedAdam
            row["server_lr"] = run.data.params.get("server_lr")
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
        run = _run_by_name(client, exp_id, experiment, name)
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


@mcp.tool(annotations={"readOnlyHint": True})
def round_summary(run: str, server_round: int, experiment: str = "evfl-ev") -> dict:
    """Facts about one federated round of a run, to explain why its score changed: the median R² over clients
    against the previous round (and fine-tuned R² if present), whether the round updated the global model
    (FaultTolerantFedAvg skips the update when too few sampled clients reply), how many clients failed to
    train or evaluate, the median train loss, the median privacy budget epsilon for DP runs, and the 3 clients
    whose R² fell the most since the previous round. Client IDs are simulation IDs, not real vehicles."""
    found, rounds = _run_and_rounds(run, experiment, server_round)
    now, before = rounds[server_round - 1], rounds[server_round - 2] if server_round > 1 else None
    params = found.data.params
    facts = {
        "run": run,
        "round": server_round,
        "model_updated": bool(now["train"]),  # empty when FaultTolerantFedAvg rejected the round
        "clients_sampled_for_training": max(int(int(params["num_clients"]) * float(params["fraction_train"])), 2),
        "train_failures": now["failures"].get("train", 0),
        "evaluate_failures": now["failures"].get("evaluate", 0),
        "clients_evaluated": len(now["clients"]),
        "train_loss": _rounded(now["train"].get("train-loss")),
    }
    for key in ("r2", "r2-ft", "epsilon"):
        if now["clients"] and key in now["clients"][0]:
            facts[f"{key}_median"] = _median(now["clients"], key)
            if before is not None and before["clients"] and key != "epsilon":
                facts[f"{key}_median_previous_round"] = _median(before["clients"], key)
    if before is not None:
        previous = {c["client"]: c["r2"] for c in before["clients"]}
        drops = [
            {"client": c["client"], "r2_previous_round": round(previous[c["client"]], 3), "r2": round(c["r2"], 3)}
            for c in now["clients"]
            if c["client"] in previous and not math.isnan(c["r2"]) and c["r2"] < previous[c["client"]]
        ]
        # Only real drops: after a round that did not update the model, every client scores the same as before.
        facts["largest_r2_drops"] = sorted(drops, key=lambda d: d["r2"] - d["r2_previous_round"])[:3]
    return facts


@mcp.tool(annotations={"readOnlyHint": True})
def client_metrics(
    run: str, server_round: int | None = None, metric: str = "r2", limit: int = 5, experiment: str = "evfl-ev"
) -> dict:
    """How one metric is spread over the clients in one round (default: the last round): count, quartiles,
    min and max, and the `limit` worst clients with the size of their held-out test set. Metrics: r2, mae, mse,
    and with fine-tuning r2-ft, mae-ft, mse-ft; for r2 also how many clients score below 0 (worse than
    predicting their mean) and above 0.5. Use it to see whether a median hides a few very bad clients.
    Client IDs are simulation IDs, not real vehicles."""
    if not 1 <= limit <= 20:
        raise ValueError(f"limit must be 1 to 20, not {limit}.")
    _, rounds = _run_and_rounds(run, experiment, server_round)
    server_round = server_round or len(rounds)
    clients = [c for c in rounds[server_round - 1]["clients"] if metric in c and not math.isnan(c[metric])]
    if not clients:
        available = {k for c in rounds[server_round - 1]["clients"] for k in c} - {"client", "num-examples"}
        raise ValueError(f"No clients with {metric!r} in round {server_round}; metrics: {sorted(available)}")
    lower_is_better = metric.startswith(("mae", "mse"))
    values = np.array([c[metric] for c in clients])
    worst = sorted(clients, key=lambda c: c[metric], reverse=lower_is_better)[:limit]
    facts = {
        "run": run,
        "round": server_round,
        "metric": metric,
        "lower_is_better": lower_is_better,
        "clients": len(clients),
        "min": _rounded(values.min()),
        "quartile_1": _rounded(np.percentile(values, 25)),
        "median": _rounded(np.median(values)),
        "quartile_3": _rounded(np.percentile(values, 75)),
        "max": _rounded(values.max()),
        "worst_clients": [
            {"client": c["client"], metric: round(c[metric], 3), "test_examples": c.get("num-examples")} for c in worst
        ],
    }
    if metric.startswith("r2"):
        facts["clients_below_0"] = int((values < 0).sum())
        facts["clients_above_0.5"] = int((values > 0.5).sum())
    return facts


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False})
def start_experiment(
    name: str,
    kind: str = "ev",
    strategy: str = "fedavg",
    num_clients: int = 10,
    rounds: int = 10,
    local_epochs: int = 2,
    finetune_epochs: int = 0,
    dropout: float = 0.0,
    dp_noise: float = 0.0,
) -> dict:
    """Start one federated run in the background and return at once; it takes minutes, and appears in MLflow
    (under its name, prefixed "mcp-") only when it has finished. Check it with experiment_status. Limits:
    2-50 clients, 1-40 rounds, 1-5 local epochs, 0-5 fine-tuning epochs, dropout 0-0.9, dp_noise 0-5 (0 = no DP);
    strategy fedavg, fedadam or fault-tolerant; kind "ev" or "cs". Only one run at a time. Name: lowercase
    letters, digits and hyphens, not used before."""
    _check_name(name)
    if kind not in ("ev", "cs"):
        raise ValueError(f"kind must be 'ev' or 'cs', not {kind!r}.")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, not {strategy!r}.")
    settings = {"num_clients": num_clients, "rounds": rounds, "local_epochs": local_epochs}
    settings |= {"finetune_epochs": finetune_epochs}
    for key, (low, high) in LIMITS.items():
        if not low <= settings[key] <= high:
            raise ValueError(f"{key} must be {low} to {high}, not {settings[key]}.")
    if not (0 <= dropout <= 0.9 and 0 <= dp_noise <= 5):
        raise ValueError("dropout must be 0 to 0.9 and dp_noise 0 to 5.")
    active = _active_run()
    if active is not None:
        raise ValueError(f"Run {active['name']!r} is still going; wait for it (experiment_status) first.")
    run_name = f"mcp-{name}"
    out_dir = ROOT / "outputs" / run_name
    if out_dir.exists():
        raise ValueError(f"{run_name!r} exists already; choose another name.")
    args = [
        sys.executable,
        "-m",
        "evfl.run",
        "--kind",
        kind,
        "--strategy",
        strategy,
        "--out-dir",
        f"outputs/{run_name}",
    ]
    if kind == "cs":
        args += ["--data-dir", "data/cs"]
    for key, value in {**settings, "dropout": dropout, "dp_noise": dp_noise}.items():
        args += [f"--{key.replace('_', '-')}", str(value)]
    out_dir.mkdir(parents=True)
    with open(out_dir / "run.log", "w") as log:
        # A new session, so the run survives the MCP server (and the assistant's session) ending.
        process = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    _processes[process.pid] = process
    # Collect its exit status as soon as it ends: an ended child that nobody has waited for stays a zombie,
    # and every other process (a new session's server too) would see it as still running.
    threading.Thread(target=process.wait, daemon=True).start()
    (ROOT / ACTIVE).write_text(json.dumps({"name": run_name, "pid": process.pid}))
    return {"name": run_name, "status": "started", "command": " ".join(args[1:]), "log": f"outputs/{run_name}/run.log"}


@mcp.tool(annotations={"readOnlyHint": True})
def experiment_status(name: str) -> dict:
    """Whether a run started with start_experiment is running, finished or failed. Give its name with or
    without the "mcp-" prefix. A failed run comes with the last lines of its log."""
    name = name.removeprefix("mcp-")
    _check_name(name)  # the name becomes a path: no "../"
    run_name = f"mcp-{name}"
    out_dir = ROOT / "outputs" / run_name
    if not out_dir.exists():
        raise ValueError(f"No run {run_name!r} was started through MCP.")
    active = _active_run()
    if active is not None and active["name"] == run_name:
        return {"name": run_name, "status": "running"}
    if (out_dir / "results.json").exists():
        rounds = json.loads((out_dir / "results.json").read_text())["rounds"]
        in_mlflow = bool(
            MlflowClient().search_runs(
                [e.experiment_id for e in MlflowClient().search_experiments()], f"attributes.run_name = '{run_name}'"
            )
        )
        return {"name": run_name, "status": "finished", "rounds": len(rounds), "in_mlflow": in_mlflow}
    log = (out_dir / "run.log").read_text(errors="replace").splitlines() if (out_dir / "run.log").exists() else []
    return {"name": run_name, "status": "failed", "log_tail": log[-10:]}


def _check_name(name: str) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", name):
        raise ValueError(f"name must be 1-40 lowercase letters, digits and hyphens, e.g. 'fedavg-test', not {name!r}.")


def _active_run() -> dict | None:
    """The run in outputs/mcp-active.json if its process is still alive; a finished run frees the slot."""
    path = ROOT / ACTIVE
    if not path.exists():
        return None
    active = json.loads(path.read_text())
    if active["pid"] in _processes:
        alive = _processes[active["pid"]].poll() is None
    else:  # started by an earlier server process
        try:
            os.kill(active["pid"], 0)  # signal 0 only checks that the process exists
            alive = True
        except ProcessLookupError:
            alive = False
    if not alive:
        path.unlink()
        return None
    return active


def _run_and_rounds(run: str, experiment: str, server_round: int | None):
    """The newest run of that name and the per-round records from its results.json; checks the round number."""
    client = MlflowClient()
    found = _run_by_name(client, _experiment_id(client, experiment), experiment, run)
    rounds = _results(found.info.run_id)["rounds"]
    if server_round is not None and not 1 <= server_round <= len(rounds):
        raise ValueError(f"Run {run!r} has rounds 1 to {len(rounds)}, not {server_round}.")
    return found, rounds


def _results(run_id: str) -> dict:
    """The run's results.json artifact: per round the aggregated train/evaluate metrics, failures and clients."""
    return json.loads(
        Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="results.json")).read_text()
    )


def _median(clients: list[dict], key: str) -> float | None:
    return _rounded(float(np.nanmedian([c[key] for c in clients])))


def _rounded(value: float | None) -> float | None:
    return None if value is None or math.isnan(value) else round(float(value), 3)  # float: NumPy scalars to JSON


def _run_by_name(client: MlflowClient, exp_id: str, experiment: str, name: str):
    # Newest run of that name: MLflow allows duplicate names, and a rerun should replace the old one.
    runs = client.search_runs(
        [exp_id], f"attributes.run_name = '{name}'", order_by=["attributes.start_time DESC"], max_results=1
    )
    if not runs:
        known = [r.info.run_name for r in client.search_runs([exp_id])]
        raise ValueError(f"No run {name!r} in {experiment!r}; runs: {known}")
    return runs[0]


def _experiment_id(client: MlflowClient, experiment: str) -> str:
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        names = [e.name for e in client.search_experiments()]
        raise ValueError(f"No experiment {experiment!r}; available: {names}")
    return exp.experiment_id


if __name__ == "__main__":
    mcp.run()
