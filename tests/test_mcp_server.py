"""The MCP tools, called through an in-memory MCP client the way an assistant would call them."""

import asyncio
import json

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


def test_compare_runs_gives_final_best_and_curve(store):
    result = call("compare_runs", names=["ev50-fedavg", "ev50-fedadam"])
    fedavg, fedadam = result["runs"]
    assert result["metric"] == "r2_median" and not result["lower_is_better"]
    assert fedavg == {"name": "ev50-fedavg", "final": 0.5, "best": 0.5, "best_round": 2, "curve": [[1, 0.1], [2, 0.5]]}
    assert fedadam["final"] == 0.4


def test_compare_runs_explains_bad_input(store):
    with pytest.raises(Exception, match="2 to 4"):
        call("compare_runs", names=["ev50-fedavg"])
    with pytest.raises(Exception, match="ev50-fedadam"):  # lists the runs that exist
        call("compare_runs", names=["ev50-fedavg", "ev50-typo"])
    with pytest.raises(Exception, match="r2_median"):  # lists the metrics the run has
        call("compare_runs", names=["ev50-fedavg", "ev50-fedadam"], metric="accuracy")


@pytest.fixture
def ftavg_run(store, tmp_path):
    """A FaultTolerantFedAvg run whose round 2 was rejected and whose round 3 hurt two of three clients."""

    def clients(*r2):
        return [{"client": str(i), "r2": v, "mae": 1.0, "num-examples": 10} for i, v in enumerate(r2)]

    rounds = [
        {
            "round": 1,
            "train": {"train-loss": 0.2},
            "failures": {"train": 0, "evaluate": 0},
            "clients": clients(0.1, 0.2, 0.3),
        },
        {"round": 2, "train": {}, "failures": {"train": 20, "evaluate": 0}, "clients": clients(0.1, 0.2, 0.3)},
        {
            "round": 3,
            "train": {"train-loss": 0.1},
            "failures": {"train": 1, "evaluate": 1},
            "clients": clients(-0.5, 0.0, 0.6),
        },
    ]
    (tmp_path / "results.json").write_text(json.dumps({"rounds": rounds}))
    with mlflow.start_run(run_name="ev50-ftavg"):
        mlflow.log_params({"strategy": "fault-tolerant", "num_clients": 50, "fraction_train": 0.5})
        mlflow.log_artifact(str(tmp_path / "results.json"))


def test_round_summary_reports_a_rejected_round(ftavg_run):
    facts = call("round_summary", run="ev50-ftavg", server_round=2)
    assert facts["model_updated"] is False
    assert facts["train_failures"] == 20 and facts["clients_sampled_for_training"] == 25
    assert facts["r2_median"] == facts["r2_median_previous_round"] == 0.2
    assert facts["largest_r2_drops"] == []  # nothing changed, so nothing dropped


def test_round_summary_names_the_clients_that_got_worse(ftavg_run):
    facts = call("round_summary", run="ev50-ftavg", server_round=3)
    assert facts["model_updated"] is True and facts["train_loss"] == 0.1
    assert facts["largest_r2_drops"] == [
        {"client": "0", "r2_previous_round": 0.1, "r2": -0.5},
        {"client": "1", "r2_previous_round": 0.2, "r2": 0.0},
    ]  # client 2 improved, so it is not listed
    with pytest.raises(Exception, match="rounds 1 to 3"):
        call("round_summary", run="ev50-ftavg", server_round=4)


def test_client_metrics_shows_the_spread_and_the_worst_clients(ftavg_run):
    facts = call("client_metrics", run="ev50-ftavg", limit=2)  # default: the last round
    assert facts["round"] == 3 and facts["clients"] == 3 and not facts["lower_is_better"]
    assert (facts["min"], facts["quartile_1"], facts["median"], facts["quartile_3"], facts["max"]) == (
        -0.5,
        -0.25,
        0.0,
        0.3,
        0.6,
    )
    assert facts["worst_clients"] == [
        {"client": "0", "r2": -0.5, "test_examples": 10},
        {"client": "1", "r2": 0.0, "test_examples": 10},
    ]
    assert facts["clients_below_0"] == 1 and facts["clients_above_0.5"] == 1


def test_client_metrics_explains_bad_input(ftavg_run):
    assert call("client_metrics", run="ev50-ftavg", metric="mae")["lower_is_better"]
    with pytest.raises(Exception, match="'mae', 'r2'"):  # lists the metrics that exist
        call("client_metrics", run="ev50-ftavg", metric="accuracy")
    with pytest.raises(Exception, match="1 to 20"):
        call("client_metrics", run="ev50-ftavg", limit=0)


class FakeProcess:
    """Stands in for the training subprocess; `running` is flipped by the test."""

    def __init__(self, args, **kwargs):
        self.args, self.pid, self.running = args, 4242, True
        FakeProcess.last = self

    def poll(self):
        return None if self.running else 0

    def wait(self):
        return None  # the reaper thread calls this; the test decides when the run ends


@pytest.fixture
def sandbox(store, tmp_path, monkeypatch):
    import evfl.mcp_server as server

    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setattr(server.subprocess, "Popen", FakeProcess)
    (tmp_path / "outputs").mkdir()
    return tmp_path


def test_start_experiment_refuses_what_the_guards_forbid(sandbox):
    for bad, reason in [
        ({"name": "Bad Name!"}, "lowercase"),
        ({"name": "ok", "num_clients": 500}, "num_clients must be 2 to 50"),
        ({"name": "ok", "rounds": 0}, "rounds must be 1 to 40"),
        ({"name": "ok", "strategy": "fedprox"}, "strategy must be one of"),
        ({"name": "ok", "dp_noise": 10}, "dp_noise 0 to 5"),
    ]:
        with pytest.raises(Exception, match=reason):
            call("start_experiment", **bad)
    with pytest.raises(Exception, match="lowercase"):  # a name becomes a path: no way out of outputs/
        call("experiment_status", name="../../etc")
    assert not FakeProcess.__dict__.get("last")


def test_start_experiment_runs_one_at_a_time_and_reports_status(sandbox):
    started = call("start_experiment", name="quick", num_clients=5, rounds=3)
    assert started["name"] == "mcp-quick" and started["status"] == "started"
    assert "--num-clients 5" in started["command"] and "--out-dir outputs/mcp-quick" in started["command"]
    assert call("experiment_status", name="quick")["status"] == "running"
    with pytest.raises(Exception, match="still going"):
        call("start_experiment", name="second")

    FakeProcess.last.running = False  # it ended without results.json: a failure
    (sandbox / "outputs/mcp-quick/run.log").write_text("step 1\nInsufficientDataError: client 7\n")
    failed = call("experiment_status", name="mcp-quick")
    assert failed["status"] == "failed" and failed["log_tail"][-1] == "InsufficientDataError: client 7"

    (sandbox / "outputs/mcp-quick/results.json").write_text(json.dumps({"rounds": [{}, {}, {}]}))
    assert call("experiment_status", name="quick") == {
        "name": "mcp-quick",
        "status": "finished",
        "rounds": 3,
        "in_mlflow": False,  # results.json is written just before the MLflow logging
    }
    with pytest.raises(Exception, match="exists already"):
        call("start_experiment", name="quick")
