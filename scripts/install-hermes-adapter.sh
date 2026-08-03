#!/usr/bin/env bash
set -euo pipefail

command -v hermes >/dev/null || { echo 'hermes CLI is required' >&2; exit 1; }
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="$(hermes config path)"
HERMES_HOME="$(dirname -- "$CONFIG_PATH")"
SOURCE="$REPO_ROOT/integrations/hermes/minimax-h3-video"
TARGET="$HERMES_HOME/plugins/video_gen/minimax-h3-video"

if [[ ! -f "$SOURCE/plugin.yaml" || ! -f "$SOURCE/__init__.py" ]]; then
  echo "adapter source is incomplete: $SOURCE" >&2
  exit 1
fi

mkdir -p "$TARGET"
install -m 0644 "$SOURCE/__init__.py" "$TARGET/__init__.py"
install -m 0644 "$SOURCE/plugin.yaml" "$TARGET/plugin.yaml"
printf 'installed native video_generate backend adapter at %s\n' "$TARGET"
printf 'next: hermes plugins enable minimax-h3-video\n'
