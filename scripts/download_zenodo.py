"""Download the files of a Zenodo record into the current directory.

.zip files are verified, extracted into a folder named after the zip (sub-01.zip ->
sub-01/, whether or not the zip has that top-level folder) and deleted; other files
are kept as is. Files already present (or zips whose folder already exists) are
skipped, so an interrupted download can simply be rerun.

Usage:  python download_zenodo.py <https://zenodo.org/records/<id> | id> [PATTERN ...]
        PATTERNs (shell-style, e.g. "sub-0[12].zip" "*.pdf") select which files to
        fetch; without them every file of the record is downloaded.
Used by download_datasets.ps1 and download_datasets.sh for datasets whose link in
datasets_link.yaml is a Zenodo record and that have no command, and directly as a
dataset's command to fetch only some files (e.g. a few subjects).
"""

import fnmatch
import hashlib
import json
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

CHUNK = 1 << 20  # 1 MiB


def record_id(arg):
    match = re.search(r"(?:records?/)?(\d+)/?$", arg.strip())
    if not match:
        sys.exit(f"Not a Zenodo record URL or id: {arg}")
    return match.group(1)


def download(url, dest, size, md5):
    """Stream url to dest, printing progress, then check its size and md5."""
    digest, done = hashlib.md5(), 0
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as fh:
        while chunk := resp.read(CHUNK):
            fh.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            print(f"\r    {done / 1e6:7.1f} / {size / 1e6:.1f} MB", end="", flush=True)
    print()
    if done != size or (md5 and digest.hexdigest() != md5):
        dest.unlink(missing_ok=True)
        raise IOError(f"{dest.name}: size or md5 mismatch")


def extract(path):
    """Extract into a temporary folder, then move it into place as <zip stem>/, so an
    interrupted extraction never leaves a half-filled folder that looks done. A zip
    whose only top-level entry is already <stem>/ is not nested a second time."""
    tmp = Path(f".{path.stem}.partial")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(tmp)
    top = list(tmp.iterdir())
    if len(top) == 1 and top[0].is_dir() and top[0].name == path.stem:
        top[0].rename(path.stem)
        tmp.rmdir()
    else:
        tmp.rename(path.stem)
    print(f"    extracted into {path.stem}/")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rid, patterns = record_id(sys.argv[1]), sys.argv[2:]
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{rid}") as resp:
        files = json.load(resp)["files"]
    if patterns:
        files = [f for f in files if any(fnmatch.fnmatch(f["key"], p) for p in patterns)]
        if not files:
            sys.exit(f"No file of Zenodo record {rid} matches {patterns}")
        print(f"{len(files)} files match {patterns} "
              f"({sum(f['size'] for f in files) / 1e9:.2f} GB)")

    failed = []
    for i, f in enumerate(files, 1):
        name, size = f["key"], f["size"]
        md5 = f.get("checksum", "").removeprefix("md5:")
        dest = Path(name)
        print(f"[{i}/{len(files)}] {name}")

        is_zip = name.lower().endswith(".zip")
        # Subject zips unpack into a folder named after the zip (P01.zip -> P01/)
        if is_zip and Path(dest.stem).is_dir():
            print("    already extracted, skipping")
            continue
        if not is_zip and dest.exists() and dest.stat().st_size == size:
            print("    already downloaded, skipping")
            continue

        try:
            download(f["links"]["self"], dest, size, md5)
            if is_zip:
                extract(dest)
                dest.unlink()
        except Exception as err:  # keep going; report at the end
            print(f"    FAILED: {err}", file=sys.stderr)
            failed.append(name)

    if failed:
        sys.exit(f"Failed: {', '.join(failed)}")
    print(f"Zenodo record {rid}: {len(files)} files ready.")


if __name__ == "__main__":
    main()
