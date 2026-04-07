#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OPENCLAW_HOME="$ROOT_DIR"
export OPENCLAW_STATE_DIR="$ROOT_DIR/.openclaw_local"

exec openclaw gateway --port 18789

