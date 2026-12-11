#!/usr/bin/env bash
# Charge-sharing signal vs storage capacitance (read_cycle.cir) and the effect
# of the boosted wordline level (write_read.cir).  Points run in parallel with xargs.
#
#   sweep_charge_share.sh OUT_DIR
# writes OUT_DIR/charge_share.csv and OUT_DIR/vpp_sweep.csv
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT=${1:?output directory}
JOBS=${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
mkdir -p "$OUT"

if [[ -n "${QUICK:-}" ]]; then CS_LIST="5 10 20 40"; VPP_LIST="2.0 2.6 3.3"
else CS_LIST="4 6 8 10 12 14 16 18 20 22 25 28 32 36 40"; VPP_LIST=$(seq 1.8 0.1 3.6)
fi

# Cs sweep for a stored '1' (VCELL0=VDD) and '0' (VCELL0=0); Cbl fixed at 85 fF.
{
  echo "cs_f,vcell0,dv_sense_v,v_restore_v"
  for cs in $CS_LIST; do
    for v in 1.8 0; do echo "CS=${cs}f VCELL0=$v"; done
  done | xargs -P "$JOBS" -L 1 "$HERE/run_point.sh" read_cycle.cir tt 25 dv_sense,v_restore \
       | sed 's/f,/e-15,/' | sort -t, -k1,1g -k2,2g
} > "$OUT/charge_share.csv"

# Wordline high level: '1' level written into a cell holding '0', and the
# signal that level develops on the next activate (write_read.cir).
{
  echo "vpp_v,v_written_v,dv_sense_v"
  for vpp in $VPP_LIST; do echo "VPP=$vpp"; done \
    | xargs -P "$JOBS" -L 1 "$HERE/run_point.sh" write_read.cir tt 25 v_written,dv_sense \
    | sort -t, -k1,1g
} > "$OUT/vpp_sweep.csv"

echo "charge sharing: $(($(wc -l < "$OUT/charge_share.csv") - 1)) points, VPP: $(($(wc -l < "$OUT/vpp_sweep.csv") - 1)) points -> $OUT"
