#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${PORT:?Set PORT to the assigned TCP port}"
python3 - <<'PY'
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

weights = {
    "best_model.pkl": "7bb7d2da930c3211b79f022a2fd3e0575fbe7fbb8fcce06d57170d8c96f3826a",
    "baseline_bundle.pkl": "e828af2aa33eb0b23b7c1daee8361ac65589caaa44bc8563119f8b3f09a9853a",
}

def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()

directory = Path("artifacts")
directory.mkdir(exist_ok=True)
for name, expected in weights.items():
    path = directory / name
    if path.is_file() and digest(path) == expected:
        continue
    key = f"project/v1/{name}"
    if not os.environ.get("MINIO_URLS_FILE"):
        raise SystemExit(f"Provide {path} or set MINIO_URLS_FILE for {key}")
    urls = json.loads(Path(os.environ["MINIO_URLS_FILE"]).read_text())
    if key not in urls:
        raise SystemExit(f"Missing MinIO object: {key}")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as file:
        temp = Path(file.name)
    try:
        try:
            with urlopen(urls[key], timeout=60) as src, temp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        except Exception:
            raise SystemExit(f"Download failed: {key}") from None
        if digest(temp) != expected:
            raise SystemExit(f"SHA-256 mismatch: {key}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
PY

name="product-category-api-${PORT}"
docker build -t "$name" .
if docker container inspect "$name" >/dev/null 2>&1; then
    docker rm -f "$name" >/dev/null
fi
docker run -d --name "$name" -p "0.0.0.0:${PORT}:8000" \
    -v "$PWD/artifacts:/app/artifacts:ro" "$name"
