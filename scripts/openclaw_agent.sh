#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OPENCLAW_HOME="$ROOT_DIR"
export OPENCLAW_STATE_DIR="$ROOT_DIR/.openclaw_local"

if [ "$#" -eq 0 ]; then
  echo "Usage: $0 \"your message\""
  exit 1
fi

exec openclaw agent --local --agent main --message "$*"
