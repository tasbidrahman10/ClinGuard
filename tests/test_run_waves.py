import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import run_waves  # noqa: E402

FAKE = """import json, os, sys
with open(os.environ["WAVES_LOG"], "a") as f:
    f.write(json.dumps(dict(cwd=os.getcwd(), argv=sys.argv[1:])) + "\\n")
"""


def test_waves_run_in_order_from_their_own_checkouts(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("WAVES_LOG", str(log))
    dirs = []
    for name in ("w1", "w2"):
        d = tmp_path / name / "scripts"
        d.mkdir(parents=True)
        (d / "run_queue.py").write_text(FAKE)
        dirs.append(str(tmp_path / name))
    codes = run_waves.main(["--wave", dirs[0], "q1.yaml", "--wave", dirs[1], "q2.yaml", "--hours", "5",
                            "--hf-repo", "org/repo", "--work-dir", "/w"])
    assert codes == [0, 0]
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [os.path.normcase(c["cwd"]) for c in calls] == [os.path.normcase(d) for d in dirs]
    assert calls[0]["argv"][:2] == ["--queue", "q1.yaml"] and calls[1]["argv"][:2] == ["--queue", "q2.yaml"]
    assert float(calls[0]["argv"][3]) <= 5 and calls[0]["argv"][4:] == ["--hf-repo", "org/repo", "--work-dir", "/w"]


def test_no_wave_starts_without_time(tmp_path, monkeypatch):
    monkeypatch.setenv("WAVES_LOG", str(tmp_path / "log.jsonl"))
    assert run_waves.main(["--wave", str(tmp_path), "q1.yaml", "--hours", "0.2"]) == []
