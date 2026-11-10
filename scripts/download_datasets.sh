#!/usr/bin/env bash
# Download every dataset in datasets_link.yaml whose download flag is true.
# Each dataset's command runs from inside datasets/<dataset_name>. A dataset whose
# link is a Zenodo record needs no command: download_zenodo.py fetches and unzips it.
#
# Usage (from anywhere):  bash scripts/download_datasets.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# .venv/bin on Linux/macOS, .venv/Scripts on Windows (Git Bash)
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
elif [[ -f .venv/Scripts/activate ]]; then
    source .venv/Scripts/activate
else
    echo "No virtual environment at .venv. Run 'uv sync' in the project root first." >&2
    exit 1
fi

CONFIG_FILE="$PROJECT_ROOT/datasets_link.yaml"
DATASETS_DIR="$PROJECT_ROOT/datasets"

entries="$(python "$SCRIPT_DIR/list_datasets.py" "$CONFIG_FILE" | tr -d '\r')"

failed=()
while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    # cut keeps empty fields; 'read' with IFS=tab would merge consecutive tabs
    name="$(cut -f1 <<< "$line")"
    download="$(cut -f2 <<< "$line")"
    command="$(cut -f3 <<< "$line")"
    link="$(cut -f4 <<< "$line")"

    if [[ "$download" != "true" ]]; then
        echo "[skip] $name (download: false)"
        continue
    fi
    if [[ -z "$command" && "$link" =~ zenodo\.org/records?/[0-9]+ ]]; then
        command="python \"$SCRIPT_DIR/download_zenodo.py\" \"$link\""
    fi
    if [[ -z "$command" ]]; then
        echo "[skip] $name has download: true but no command." >&2
        continue
    fi

    target="$DATASETS_DIR/$name"
    mkdir -p "$target"

    echo "[download] $name -> datasets/$name"
    echo "           $command"
    if ! (cd "$target" && eval "$command"); then
        failed+=("$name")
    fi
done <<< "$entries"

deactivate

if (( ${#failed[@]} > 0 )); then
    echo "These downloads failed: ${failed[*]}" >&2
    exit 1
fi
echo "All requested downloads finished."
