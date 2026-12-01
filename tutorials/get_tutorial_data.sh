#!/bin/bash
# Download the tutorial data (system0 ... system5) into this folder. Run it in your copy under
# local_runs/tutorials/<run>/ (start_tutorials.sh does that), not in the repository's tutorials/.
# The link is in data_url.txt (one line: a direct download URL of a .zip with the systemN/ folders).
set -euo pipefail
cd "$(dirname "$0")"
case "$PWD" in */local_runs/*) ;; *) echo "Run this in a copy under local_runs/ (bash tutorials/start_tutorials.sh), not in the repository."; exit 1;; esac
URL=$(grep -v '^\s*#' data_url.txt | head -n 1 | tr -d '[:space:]')
if [ -z "$URL" ] || [ "$URL" = PUT_DRIVE_LINK_HERE ]; then
    echo "No tutorial data link yet (data_url.txt). Copy the system0 ... system5 folders here by hand."
    exit 1
fi
curl -L --fail -o tutorial_data.zip "$URL"
unzip -o -q tutorial_data.zip -d .
rm tutorial_data.zip
echo "Tutorial data in $PWD:"; ls -d system*/
