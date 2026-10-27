"""Print each dataset in datasets_link.yaml as one tab-separated line.

Output format (one line per dataset):  <name>\t<true|false>\t<command>\t<link>
Used by download_datasets.ps1 and download_datasets.sh so neither shell has to
parse YAML itself.
"""

import sys
from pathlib import Path

import yaml

config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("datasets_link.yaml")
config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

for name, entry in config.items():
    entry = entry or {}
    download = "true" if entry.get("download") is True else "false"
    command = " ".join(str(entry.get("command") or "").split())
    link = str(entry.get("link") or "").strip()
    print(f"{name}\t{download}\t{command}\t{link}")
