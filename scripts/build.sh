#!/bin/sh
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/scripts/env.sh"
cd "$ROOT"
blood check
blood test --all-reaching
blood build crucible.main -o "$ROOT/crucible"
ls -lh "$ROOT/crucible"
