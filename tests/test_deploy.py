"""The public page gets only the files that space/deploy.py lists. A scan must work with exactly those."""
import shutil
import subprocess
import sys

import trimesh

from space.deploy import ROOT, app_files


def test_scan_runs_with_only_the_uploaded_files(tmp_path):
    for name, path in app_files().items():
        if not name.startswith("example/"):
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, tmp_path / name)
    assert tmp_path != ROOT
    trimesh.creation.box((1, 1, 1), trimesh.transformations.translation_matrix((5, 5, 0.5))).export(tmp_path / "box.stl")
    done = subprocess.run([sys.executable, "run.py", "--object", "box.stl", "--out", "out"], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    for name in ("scan.ply", "replay.html", "run_log.json"):
        assert (tmp_path / "out" / name).stat().st_size > 1000
