from pathlib import Path
from types import SimpleNamespace

from src.posttraining.sft import bucket_upload


class FakeApi:
    def __init__(self, drop=()):
        self.batches, self.stored, self.drop = [], {}, set(drop)

    def batch_bucket_files(self, bucket, add):
        self.batches.append([remote for _, remote in add])
        for local, remote in add:
            if remote not in self.drop:
                self.stored[remote] = Path(local).stat().st_size

    def list_bucket_tree(self, bucket, prefix, recursive):
        return [SimpleNamespace(path=p, size=s) for p, s in self.stored.items() if p.startswith(prefix)]


def checkpoint(tmp_path):
    source = tmp_path / "checkpoint-50"
    (source / "sub").mkdir(parents=True)
    (source / "sub" / "model.safetensors").write_bytes(b"x" * 10)
    (source / "trainer_state.json").write_text("{}")
    return source


def test_upload_sends_the_last_file_in_its_own_final_batch_and_verifies(tmp_path, monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(bucket_upload, "HfApi", lambda: api)

    missing = bucket_upload.upload("me/b", checkpoint(tmp_path), "checkpoints/run/checkpoint-50", "trainer_state.json")

    assert missing == []
    assert api.batches == [
        ["checkpoints/run/checkpoint-50/sub/model.safetensors"],
        ["checkpoints/run/checkpoint-50/trainer_state.json"],
    ]


def test_upload_reports_a_file_that_did_not_land(tmp_path, monkeypatch):
    lost = "checkpoints/run/checkpoint-50/sub/model.safetensors"
    monkeypatch.setattr(bucket_upload, "HfApi", lambda: FakeApi(drop={lost}))

    assert bucket_upload.upload("me/b", checkpoint(tmp_path), "checkpoints/run/checkpoint-50", None) == [lost]
