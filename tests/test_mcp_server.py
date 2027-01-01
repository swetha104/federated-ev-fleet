"""The MCP tools, called through an in-memory MCP client the way an assistant would call them."""

import asyncio

import mlflow
import pytest

fastmcp = pytest.importorskip("fastmcp")  # the optional "mcp" extra; CI installs it

from evfl.mcp_server import mcp


def call(tool: str, **args):
    async def go():
        async with fastmcp.Client(mcp) as client:
            return (await client.call_tool(tool, args)).data

    return asyncio.run(go())


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.chdir(tmp_path)
    mlflow.set_experiment("evfl-ev")
    for name, strategy, r2 in [("ev50-fedavg", "fedavg", [0.1, 0.5]), ("ev50-fedadam", "fedadam", [-0.2, 0.4])]:
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"strategy": strategy, "num_clients": 50, "batch_size": 32})
            for step, value in enumerate(r2, start=1):
                mlflow.log_metric("r2_median", value, step=step)


def test_list_runs_reports_final_round_and_distinguishing_params(store):
    runs = call("list_runs", experiment="evfl-ev")
    assert [r["name"] for r in runs] == ["ev50-fedadam", "ev50-fedavg"]  # newest first
    assert runs[1] == {
        "name": "ev50-fedavg",
        "status": "FINISHED",
        "strategy": "fedavg",
        "num_clients": "50",
        "r2_median": 0.5,
    }


def test_list_runs_names_the_experiments_that_exist(store):
    with pytest.raises(Exception, match="evfl-ev"):
        call("list_runs", experiment="no-such-experiment")
