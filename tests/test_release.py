import json
from pathlib import Path
import subprocess
import sys

import pytest

from shse.assets import RESOURCES, fetch
from shse.cli import task_ids
from shse.results import saved, summarize


@pytest.mark.parametrize("text", ["-1", "50", "0,0", "4:4", "0:51", "a", "0:5:0"])
def test_invalid_task_selection(text):
    with pytest.raises(Exception):
        task_ids(text)


def test_standard_library_entrypoint(tmp_path):
    result = subprocess.run([sys.executable, "-m", "shse", "evaluate", "--environment", "pusht",
                             "--method", "shse_r", "--tasks", "1:3", "--output", str(tmp_path), "--dry-run"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["tasks"] == [1, 2]
    assert not list(tmp_path.iterdir())


def test_saved_results(capsys):
    saved()
    assert "78.67" in capsys.readouterr().out


def test_smoke_and_failures_excluded(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"status": "smoke_completed", "success": True}))
    with pytest.raises(ValueError, match="No complete"):
        summarize(tmp_path)


def test_corrupt_asset_does_not_replace_existing_file(tmp_path, monkeypatch):
    import shse.assets as assets
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "file").write_bytes(b"wrong")
    (target / "file").write_bytes(b"preserve")
    monkeypatch.setattr(assets, "selected", lambda *args: {"file": {"sha256": "0" * 64}})
    with pytest.raises(ValueError, match="SHA256"):
        fetch(target, "antmaze", source=source)
    assert (target / "file").read_bytes() == b"preserve"
    assert not (target / "file.part").exists()


def test_rendering_deviations_excluded(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"status": "completed", "protocol": "software-rendering-deviation", "success": True}))
    with pytest.raises(ValueError, match="No complete"):
        summarize(tmp_path)
