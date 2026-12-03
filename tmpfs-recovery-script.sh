#!/usr/bin/env bash
# drain.sh: move finished shots to eric-desktop, freeing space as it goes
set -euo pipefail
BASE=/home/eric/documents/uni/1_simulation
REMOTE=eric@192.168.10.22:/mnt/storage/droplet_sims
cd "$BASE"

find output -mindepth 4 -maxdepth 4 -name exit_times.txt -printf '%h\n' \
  | sed 's|^output/||' | sort > /tmp/finished.txt
echo "$(wc -l < /tmp/finished.txt) finished shots"

while read -r rel; do
  for t in data output; do                       # output last: its exit_times.txt is the "done" marker
    [ -d "$t/$rel" ] || continue
    rsync -aRz --partial --remove-source-files "$t/./$rel" "$REMOTE/$t/"
    rmdir "$t/$rel" 2>/dev/null || true          # remove only this shot dir, never empty dirs of queued jobs
  done
  echo "[OK] $rel"
done < /tmp/finished.txt
df -h /mnt/data
