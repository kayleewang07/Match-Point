#!/usr/bin/env bash
# Download the pinned revision of SahilMotyar/bwf-match-data into data/raw/.
# Raw files are git-ignored; this script is the reproducible way to obtain them.
#
# Usage: bash scripts/download_data.sh
# Offline alternative: copy ms.csv, ws.csv, index.json from the same revision
# into data/raw/ by hand; the checksum step below still verifies them.
set -euo pipefail

REPO="SahilMotyar/bwf-match-data"
REV="0a6899162bf4b9639b76dcdbc0dca4c5d4800664"   # 2026-07-14, "Add .gitignore for raw match cache"
FILES=(ms.csv ws.csv index.json README.md)

HERE="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$HERE/data/raw"
mkdir -p "$RAW"

for f in "${FILES[@]}"; do
  if [[ ! -s "$RAW/$f" ]]; then
    echo "Downloading $f @ ${REV:0:7}"
    curl -fsSL --retry 3 -o "$RAW/$f" "https://raw.githubusercontent.com/$REPO/$REV/$f"
  fi
done

echo "Verifying checksums"
(cd "$RAW" && shasum -a 256 -c "$HERE/data/SHA256SUMS")
echo "$REV" > "$RAW/SOURCE_REVISION"
echo "Raw data ready in data/raw/"
