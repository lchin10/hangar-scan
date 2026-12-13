"""Upload the app to a Hugging Face Space. Log in first with: hf auth login

python run.py --out example   (the finished 787 scan behind the example button)
python space/deploy.py   (run again after every change; the Space rebuilds itself)

GitHub Actions also runs this after every push to main. A new Space starts private: change that in its Settings.
"""
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]
APP_FILES = ["app.py", "run.py", "replay.py", "hangar.py", "cloud_io.py", "requirements.txt", "config/*.yaml", "eval/*.py", "pipeline/*.py",
             "sim/*.py", "viewer/*.html", "viewer/models/*.json", "viewer/models/*.LICENSE", "data/Hangar_model.stl", "data/b787_10.stl", "example/*"]


def app_files():
    """{name on the Space: local path} of everything the app needs. tests/test_deploy.py runs a scan with only these files."""
    files = {p.relative_to(ROOT).as_posix(): p for pattern in APP_FILES for p in sorted(ROOT.glob(pattern))}
    return files | {name: ROOT / "space" / name for name in ("README.md", "packages.txt")}   # Space settings, Linux libraries


if __name__ == "__main__":
    assert (ROOT / "example" / "run_log.json").exists(), "no example run yet: python run.py --out example"
    api = HfApi()
    repo = f"{api.whoami()['name']}/hangar-scan"
    api.create_repo(repo, repo_type="space", space_sdk="gradio", private=True, exist_ok=True)   # never changes an existing Space
    files = app_files()
    api.create_commit(repo, [CommitOperationAdd(name, str(path)) for name, path in files.items()],
                      repo_type="space", commit_message="deploy app")
    print(f"uploaded {len(files)} files to https://huggingface.co/spaces/{repo}")
