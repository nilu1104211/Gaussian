#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
exec "${PYTHON:-python}" -u -B compare/phys_liquid/run_unified.py "$@"
