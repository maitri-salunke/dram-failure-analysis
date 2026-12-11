#!/usr/bin/env bash
# Run one ngspice point and print one CSV row.
#
#   run_point.sh DECK CORNER TEMP MEAS_LIST NAME=VALUE [NAME=VALUE ...]
#
# DECK       netlist in spice/netlists (e.g. read_cycle.cir)
# MEAS_LIST  comma-separated .meas names to report, in output order
# NAME=VALUE overrides of .param lines in defaults.inc (rewritten with sed)
#
# Output: the override values followed by the measurements, comma separated.
# A measurement that ngspice could not evaluate is printed as "nan".
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NETLISTS="$HERE/../netlists"
LIB="${LIB:-$HERE/../../build/sky130_dram.lib}"

deck=$1 corner=$2 temp=$3 meas=$4
shift 4

work=$(mktemp -d "${TMPDIR:-/tmp}/dramspice.XXXXXX")
trap 'rm -rf "$work"' EXIT

cp "$NETLISTS/$deck" "$NETLISTS/column.sub" "$work/"
printf '.lib %s %s\n.temp %s\n.option gmin=1e-15\n' "$LIB" "$corner" "$temp" > "$work/run.inc"

# Build params.inc: one sed expression per override; fail on unknown names.
sed_args=()
values=()
for kv in "$@"; do
  name=${kv%%=*} value=${kv#*=}
  grep -q "^\.param ${name}=" "$NETLISTS/defaults.inc" || { echo "unknown parameter $name" >&2; exit 2; }
  sed_args+=(-e "s|^\.param ${name}=.*|.param ${name}=${value}|")
  values+=("$value")
done
if ((${#sed_args[@]})); then
  sed "${sed_args[@]}" "$NETLISTS/defaults.inc" > "$work/params.inc"
else
  cp "$NETLISTS/defaults.inc" "$work/params.inc"
fi

(cd "$work" && ngspice -b "$deck" > ngspice.log 2>&1) || true

# .meas results look like "name   =  1.234e-01 ..." -- pick them with awk.
row=$(awk -v want="$meas" '
  BEGIN { n = split(want, keys, ","); for (i = 1; i <= n; i++) val[keys[i]] = "nan" }
  $2 == "=" && ($1 in val) { val[$1] = $3 }
  END { for (i = 1; i <= n; i++) printf "%s%s", val[keys[i]], (i < n ? "," : "\n") }
' "$work/ngspice.log")

(IFS=,; echo "${values[*]:+${values[*]},}$row")
