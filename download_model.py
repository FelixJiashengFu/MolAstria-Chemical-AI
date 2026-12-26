"""Anonymous download of non-code files from a pinned Hugging Face snapshot."""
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
REVISION = "v1.2.0"
PINNED_COMMIT = "561adccd4e93e15c5922af9166a3f1219ee9c8ea"


def inspect_files():
    manifest = json.loads((HERE / "model-files.json").read_text(encoding="utf-8"))
    wrong = []
    if not (_OVERRIDE or _HUB_LAYOUT) and (DEST.is_symlink() or DEST.resolve().parent != HERE):
        raise ValueError("Expected a local .models directory")
    for name, record in manifest.items():
        path = DEST / name
        if not path.resolve().is_relative_to(DEST.resolve()) or path.is_symlink():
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
    if not args.check and any(name.startswith('v13/') for name in missing):
        print('The 1.3 candidate is local. Extract its complete package to restore v13 files.',file=sys.stderr)
        return 1
    if missing and not args.check:
        from huggingface_hub import snapshot_download
        print(f"Downloading {len(missing)} pinned model files to {DEST}", flush=True)
        snapshot_download(repo_id=REPO, repo_type="model", revision=PINNED_COMMIT,
                          endpoint="https://huggingface.co", token=False,
                          local_dir=DEST, allow_patterns=missing, max_workers=4,
                          force_download=True, etag_timeout=35)
        missing = inspect_files()
    if missing:
        print("Missing or invalid files: " + ", ".join(missing), file=sys.stderr)
        return 1
    print("Model files verified against model-files.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
