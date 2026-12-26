"""Fetch public assets atomically and reject files with a different identity."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import urllib.request

RESOURCES = Path(__file__).parent / "resources"


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def manifest():
    return json.loads((RESOURCES / "assets.json").read_text())


def selected(environment, seeds):
    prefix = {"antmaze": "ant", "fourroom": "fourroom", "pusht": "pusht"}[environment]
    return {name: item for name, item in manifest().items()
            if name == f"tasks/{environment}.pt" or
            (name.startswith(f"models/{prefix}/") and any(f"/seed{seed}/" in name for seed in seeds))}


def check(root, environment, seeds):
    errors = []
    for name, item in selected(environment, seeds).items():
        path = Path(root) / name
        if not path.is_file():
            errors.append(f"Missing {name}")
        elif sha256(path) != item["sha256"]:
            errors.append(f"SHA256 mismatch: {name}")
    if errors:
        raise ValueError("\n".join(errors) + "\nRun: shse assets fetch --environment " + environment + " --assets " + str(root))


def fetch(root, environment, seeds=(42,), source=None):
    root = Path(root).expanduser().resolve()
    for name, item in selected(environment, seeds).items():
        destination = root / name
        if destination.is_file() and sha256(destination) == item["sha256"]:
            print(f"Verified {name}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            if source:
                origin = Path(source) / name
                if not origin.is_file():
                    raise FileNotFoundError(origin)
                shutil.copyfile(origin, temporary)
            else:
                repo = ("datasets/" if item["repo_type"] == "dataset" else "") + item["repo_id"]
                endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
                url = f"{endpoint}/{repo}/resolve/{item['revision']}/{item['filename']}"
                print(f"Downloading {name}", flush=True)
                request = urllib.request.Request(url, headers={"User-Agent": "SHSE/1.0"})
                with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
                    size = 0
                    while block := response.read(2**20):
                        size += len(block)
                        if item.get("bytes") and size > item["bytes"]:
                            raise ValueError(f"Oversized download: {name}")
                        output.write(block)
            if sha256(temporary) != item["sha256"]:
                raise ValueError(f"Historical SHA256 mismatch for {name}; existing assets were not replaced.")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Verified {name}")
