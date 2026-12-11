#!/usr/bin/env bash
# Shmoo: array supply VDD vs. tRCD (wordline-rise to column-select) for a
# single activate/read cycle, at one process corner and temperature.
#
#   shmoo.sh CORNER TEMP OUT.csv
#
# A point passes when BOTH a stored '1' and a stored '0' are read correctly:
#   * the local I/O pair carries the right sign with |LIO - LIOB| >= 0.3 V
#     at the end of the column-select pulse, and
#   * the cell is restored to the right side (>= 0.8 VDD for '1',
#     <= 0.2 VDD for '0') when the wordline closes -- i.e. the read was
#     not destructive.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
corner=${1:?corner} temp=${2:?temperature} out=${3:?output csv}
JOBS=${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}

if [[ -n "${QUICK:-}" ]]; then
  VDD_LIST="1.3 1.6 1.9"; TRCD_LIST="3 6 9 12"
else
  VDD_LIST=$(seq 1.20 0.05 1.95); TRCD_LIST=$(seq 2 1 16)
fi

raw=$(mktemp)
trap 'rm -f "$raw"' EXIT

for vdd in $VDD_LIST; do
  for trcd in $TRCD_LIST; do
    echo "VDD=$vdd TRCD=${trcd}n VCELL0=$vdd"
    echo "VDD=$vdd TRCD=${trcd}n VCELL0=0"
  done
done | xargs -P "$JOBS" -L 1 "$HERE/run_point.sh" read_cycle.cir "$corner" "$temp" dv_lio,v_restore > "$raw"

# raw rows: vdd, trcd(with n suffix), vcell0, dv_lio, v_restore
awk -F, -v OFS=, '
  { sub(/n$/, "", $2)
    key = $1 OFS $2
    one = ($3 + 0 > 0)
    if (one) ok = ($4 >= 0.3 && $5 >= 0.8 * $1)
    else     ok = ($4 <= -0.3 && $5 <= 0.2 * $1)
    if ($4 == "nan" || $5 == "nan") ok = 0
    if (one) { p1[key] = ok; l1[key] = $4 } else { p0[key] = ok; l0[key] = $4 }
  }
  END {
    print "vdd_v,trcd_ns,lio_diff_read1_v,lio_diff_read0_v,pass_read1,pass_read0,pass"
    for (k in p1) print k, l1[k], l0[k], p1[k], p0[k], (p1[k] && p0[k])
  }' "$raw" | sort -t, -k1,1g -k2,2g > "$out"

echo "shmoo $corner ${temp}C: $(awk -F, 'NR>1 {n++; p+=$7} END {printf "%d/%d points pass", p, n}' "$out") -> $out"
