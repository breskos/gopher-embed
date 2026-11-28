#!/usr/bin/env bash
# Fails if a package with tests has less statement coverage than $1 percent
# (NFA-030). Packages without tests (not implemented yet) are skipped.
set -euo pipefail
min=${1:-85}
status=0
while read -r line; do
  pkg=$(awk '{print $2}' <<<"$line")
  pct=$(grep -oE 'coverage: [0-9.]+%' <<<"$line" | grep -oE '[0-9.]+' || true)
  [[ -z "$pct" ]] && continue
  case "$pkg" in */cmd/*) continue ;; esac
  if awk -v p="$pct" -v m="$min" 'BEGIN{exit !(p < m)}'; then
    echo "FAIL $pkg: $pct% < $min%"
    status=1
  else
    echo "ok   $pkg: $pct%"
  fi
done < <(go test -count=1 -timeout 60m -cover ./... 2>&1 | grep -E '^(ok|FAIL)\s')
exit $status
