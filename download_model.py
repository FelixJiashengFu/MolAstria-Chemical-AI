"""Fetch and verify the parent and 1.4 inference assets from one public model revision."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
_OVERRIDE = os.environ.get("MOLASTRIA_MODEL_DIR")
_HUB_LAYOUT = (HERE / "artifacts/model.json").is_file()
DEST = Path(_OVERRIDE).expanduser().resolve() if _OVERRIDE else (HERE if _HUB_LAYOUT else HERE / ".models")
REPO = "felixfufu723/MolAstria-Chemical-AI"
REVISION = "v1.4.0"
PINNED_COMMIT = "01a597adeb0e7054911765d0d4db3d326ae5f64d"


def model_manifest():
    parent = json.loads((HERE / "model-files.json").read_text(encoding="utf-8"))
    extension = json.loads((HERE / "model-files-1.4.json").read_text(encoding="utf-8"))
    if len(parent) not in (30, 72) or len(extension) != 19 or parent.keys() & extension.keys():
        raise ValueError("Unexpected 1.4 model inventory")
    if any(not k.startswith("v14/") for k in extension):
        raise ValueError("Invalid extension path")
    return {**parent, **extension}


def inspect_files():
    manifest = model_manifest()
    wrong = []
    if not (_OVERRIDE or _HUB_LAYOUT) and (DEST.is_symlink() or DEST.resolve().parent != HERE):
        raise ValueError("Expected a local .models directory")
    for name, record in manifest.items():
        path = DEST / name
        if (Path(name).is_absolute() or any(s in name for s in ("..", "\\", "*", "?", "[", "]"))
                or not path.resolve().is_relative_to(DEST.resolve()) or path.is_symlink()):
            raise ValueError("Unexpected path in model directory")
        if not path.is_file() or path.stat().st_size != record["size"]:
            wrong.append(name)
            continue
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != record["sha256"]:
                wrong.append(name)
    return wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the local files without network access")
    args = parser.parse_args()
    missing = inspect_files()
    if missing and not args.check:
        from huggingface_hub import snapshot_download
        print(f"Downloading {len(missing)} pinned model files to {DEST}", flush=True)
        snapshot_download(repo_id=REPO, repo_type="model", revision=PINNED_COMMIT,
                          endpoint="https://huggingface.co", token=False,
                          local_dir=DEST, allow_patterns=missing, max_workers=4,
                          force_download=True, etag_timeout=35)
        missing = inspect_files()
    if missing:
        print("Missing or invalid model files: " + ", ".join(missing), file=sys.stderr)
        return 1
    print(f"Verified {len(model_manifest())} model files for {REVISION}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
