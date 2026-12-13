import sqlite3

from mlflow.tracking import MlflowClient

from src.posttraining.sft import sft_job
from src.posttraining.sft.watch_run import mirror, published_checkpoints


def client(path):
    return MlflowClient(f"sqlite:///{path}")


def test_mirror_copies_params_and_only_new_metric_points(tmp_path):
    source, dashboard = client(tmp_path / "source.db"), client(tmp_path / "dashboard.db")
    run_id = source.create_run(source.create_experiment(sft_job.MLFLOW_EXPERIMENT), run_name="gemma-x").info.run_id
    source.log_param(run_id, "learning_rate", "1e-05")
    source.log_metric(run_id, "eval_loss", 0.9, timestamp=1, step=0)

    assert mirror(source, dashboard, "gemma-x") == "RUNNING"
    source.log_metric(run_id, "eval_loss", 0.5, timestamp=2, step=10)
    source.set_terminated(run_id)
    assert mirror(source, dashboard, "gemma-x") == "FINISHED"
    mirror(source, dashboard, "gemma-x")

    copied = dashboard.search_runs([dashboard.get_experiment_by_name(sft_job.MLFLOW_EXPERIMENT).experiment_id])
    assert len(copied) == 1 and copied[0].data.params == {"learning_rate": "1e-05"}
    history = dashboard.get_metric_history(copied[0].info.run_id, "eval_loss")
    assert sorted((m.step, m.value) for m in history) == [(0, 0.9), (10, 0.5)]


def test_mirror_waits_for_a_run_the_snapshot_lacks(tmp_path):
    assert mirror(client(tmp_path / "source.db"), client(tmp_path / "dashboard.db"), "gemma-x") is None


def test_snapshot_database_copies_a_consistent_database_and_replaces_the_old_one(tmp_path):
    source, target = tmp_path / "live.db", tmp_path / "out" / "sft_job.db"
    con = sqlite3.connect(source)
    con.execute("CREATE TABLE t (v INTEGER)")
    con.execute("INSERT INTO t VALUES (1)")
    con.commit()
    sft_job.snapshot_database(source, target)
    con.execute("INSERT INTO t VALUES (2)")
    con.commit()
    sft_job.snapshot_database(source, target)
    con.close()

    assert sqlite3.connect(target).execute("SELECT count(*) FROM t").fetchone() == (2,)
    assert not target.with_suffix(".partial").exists()


def test_only_checkpoints_whose_state_file_landed_count_as_published():
    listing = "\n".join(
        [
            "  10  2026-12-11 19:00:00  checkpoints/gemma-x/checkpoint-50/model-00001-of-00031.safetensors",
            "  10  2026-12-11 19:00:01  checkpoints/gemma-x/checkpoint-50/trainer_state.json",
            "  10  2026-12-11 19:30:00  checkpoints/gemma-x/checkpoint-100/model-00001-of-00031.safetensors",
            "  10  2026-12-11 19:30:00  checkpoints/gemma-y/checkpoint-7/trainer_state.json",
        ]
    )

    assert published_checkpoints(listing, "gemma-x") == [50]
