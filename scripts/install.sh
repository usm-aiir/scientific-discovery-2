#!/usr/bin/env bash
# Deprecated entry point. Retain --tools only for the existing scidiscovery launchers.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  '') echo 'Deprecated: use bash scripts/setup.sh.' >&2; exec bash scripts/setup.sh ;;
  --tools) target_env=scidiscovery; echo 'Legacy tools setup; table retrieval now uses bash scripts/setup.sh.' >&2 ;;
  -h|--help)
    echo 'Usage: bash scripts/install.sh [--tools]'
    echo 'Deprecated. Use bash scripts/setup.sh for table retrieval. --tools retains legacy scidiscovery support.'
    exit 0 ;;
  *) echo 'Usage: bash scripts/install.sh [--tools]' >&2; exit 2 ;;
esac
if [ "$#" -gt 1 ]; then
  echo 'Usage: bash scripts/install.sh [--tools]' >&2
  exit 2
fi
command -v conda >/dev/null || { echo 'Install Conda first, then rerun bash scripts/install.sh --tools.'; exit 1; }
if conda env list --json | python -c 'import json,sys; from pathlib import Path; sys.exit(not any(Path(p).name == sys.argv[1] for p in json.load(sys.stdin)["envs"]))' "$target_env"; then
  echo "$target_env already exists; leaving it unchanged."
else
  conda create -y -n scidiscovery --override-channels -c conda-forge python=3.14.11 pip
  conda run -n scidiscovery python -m pip install -r requirements.txt
fi
echo "Activate it with: conda activate $target_env"
