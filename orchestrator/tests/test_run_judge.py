"""What a judge run records (evaluation/run_judge.py), without a model.

python -m pytest orchestrator/tests/test_run_judge.py
"""

import json

import pytest

from orchestrator.evaluation import run_judge


@pytest.mark.parametrize("used", [["cuda:0", "cuda:1"], ["cuda:1"]])
def test_the_protocol_names_the_gpus_that_were_used(monkeypatch, tmp_path, used):
    package = {"modalities": {"text": {"items": [{"item_id": "2503.1_1"}]}}}
    record = {
        "query_id": "Q1",
        "question_type": "text",
        "query": "Why?",
        "package": package,
    }
    (tmp_path / "packages.jsonl").write_text(json.dumps(record) + "\n")
    monkeypatch.setattr(run_judge, "pick_devices", lambda *a: ["cuda:0", "cuda:1"])
    monkeypatch.setattr(
        run_judge,
        "map_on_devices",
        lambda load, run, work, on: (used, iter([{"text:2503.1_1": {"p_yes": 0.5}}])),
    )
    out = tmp_path / "run"
    folders = ["--judge-set", str(tmp_path), "--model", str(tmp_path)]
    run_judge.main([*folders, "--output", str(out)])
    assert json.loads((out / "protocol.json").read_text())["device"] == " ".join(used)
    assert json.loads((out / "scores.jsonl").read_text())["scores"] == {
        "text:2503.1_1": {"p_yes": 0.5}
    }
