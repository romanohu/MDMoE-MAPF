#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

for required_command in git uv cmake; do
  if ! command -v "$required_command" >/dev/null 2>&1; then
    printf 'Required command not found: %s\n' "$required_command" >&2
    exit 1
  fi
done

git submodule update --init --recursive
uv sync --locked

cmake -S src/moe_mapf/interfaces/lacam3 -B src/moe_mapf/interfaces/lacam3/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build src/moe_mapf/interfaces/lacam3/build -j 4

uv run --no-sync python - <<'PY'
from pathlib import Path

from torch.hub import download_url_to_file

revision = "be5f4df437752fbbd379e0a8efe73c2864a30da9"
base_url = f"https://huggingface.co/Romanohu794/MDMoE-MAPF/resolve/{revision}"
for line in Path("scripts/weights.sha256").read_text().splitlines():
    checksum, name = line.split()
    path = Path("weights") / name
    if path.is_file():
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name}", flush=True)
    download_url_to_file(f"{base_url}/{name}", str(path), hash_prefix=checksum)
PY

printf '\nSetup complete. Model weights are in %s/weights.\n' "$PWD"
