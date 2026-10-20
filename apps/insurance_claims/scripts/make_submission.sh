#!/usr/bin/env bash
# Zip the repository for submission, leaving out virtualenvs, caches, git data,
# node_modules, secrets (.env) and runtime output (mock outbox, handoffs, traces).
#
#   ./apps/insurance_claims/scripts/make_submission.sh [output.zip]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${1:-$ROOT/submission.zip}"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac

cd "$ROOT"
rm -f "$OUT"

python3 - "$OUT" <<'PY'
import os, sys, zipfile

out = sys.argv[1]
skip_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache",
             "var", "outbox", "logs", "traces"}
count = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for folder, dirs, files in os.walk("."):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        for name in sorted(files):
            path = os.path.join(folder, name)
            if name == ".env" or name.endswith((".pyc", ".zip")) or os.path.abspath(path) == out:
                continue
            zf.write(path, os.path.relpath(path, "."))
            count += 1
size = os.path.getsize(out)
print(f"wrote {out}: {count} files, {size / 1024:.0f} KB")
if size > 50 * 1024 * 1024:
    sys.exit("error: archive is over the 50 MB limit")
PY
