* Nominal operating point and geometry of the simulated DRAM column.
* Every run script copies this file and rewrites individual lines with sed,
* so keep exactly one ".param NAME=value" per line.
*
* --- supplies -------------------------------------------------------------
.param VDD=1.8
* array supply = core supply of the sky130 1.8 V devices
.param VBLP={VDD/2}
* bitline precharge level (VDD/2)
.param VPLATE={VDD/2}
* cell plate held at VDD/2 to halve the field across the storage dielectric
.param VPP=3.3
* boosted wordline high level (thick-oxide access device)
.param VNWL=-0.4
* negative wordline low level (standby)
.param VBB=0
* array p-well bias of the access transistor
*
* --- array parasitics ----------------------------------------------------
.param CS=20f
* storage capacitor
.param CBL=85f
* total bitline capacitance: 512 cells x 0.15 fF + 8 fF sense-amp/column load
.param RBL=2k
* total bitline resistance, split over 4 RC segments
.param CLIO=60f
* local I/O line capacitance
*
* --- device sizes (um) ---------------------------------------------------
.param WACC=0.42
.param LACC=1.0
.param WSN=1.0
.param LSN=0.3
.param WSP=1.0
.param LSP=0.3
.param WEQ=1.0
.param LEQ=0.15
.param WCSL=0.6
.param LCSL=0.15
*
* --- timing (s), all relative to the wordline-rise command at TWL ---------
.param TEQOFF=1n
.param TWL=2n
.param TWLR=1n
* wordline rise/fall time
.param TSEN=4n
* wordline-rise to NSET (n-latch) enable
.param TSEP=1n
* n-latch to p-latch (PSET) enable skew
.param TRCD=10n
* wordline-rise to column-select (read) command
.param TCSL=3n
* column-select pulse width
.param TRAS=30n
* wordline-rise to wordline-fall
.param TRP=12n
* wordline-fall to next activate
*
* --- stored data ---------------------------------------------------------
.param VCELL0={VDD}
* initial storage-node voltage
