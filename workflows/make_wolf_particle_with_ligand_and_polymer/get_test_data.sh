#!/bin/bash
# Download this workflow's test data into ./data/ (run it in your run folder, not in workflows/).
# The link is in data_url.txt (one line: a direct download URL of a .zip).
set -euo pipefail
cd "$(dirname "$0")"
case "$PWD" in */workflows/*) echo "Run this in a copy under local_runs/ (see workflows/README.md), not in workflows/."; exit 1;; esac
URL=$(grep -v '^\s*#' data_url.txt | head -n 1 | tr -d '[:space:]')
if [ -z "$URL" ] || [ "$URL" = PUT_DRIVE_LINK_HERE ]; then
    echo "No test data link yet (data_url.txt). Put your own files in data/ (see README.md, section 2)."
    exit 1
fi
mkdir -p data
curl -L --fail -o data/test_data.zip "$URL"
unzip -o -q data/test_data.zip -d data
rm data/test_data.zip
echo "Test data in $PWD/data:"; ls data
