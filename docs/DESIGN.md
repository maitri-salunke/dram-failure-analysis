# Design notes and model derivations

This document records the modelling decisions behind the two halves of the
project, the equations each analysis relies on, and where the simulated
structure differs from a production DRAM. Numbers quoted here are produced by
`make all` and stored under `results/`.

## Part 1 — 1T1C column in SKY130

### 1.1 Why SKY130, and what it cannot represent

SKY130 is an open 130 nm logic/mixed-signal process. It has no DRAM storage
capacitor, no recessed or buried-channel access transistor and no
DRAM-optimised storage-node junction. The study therefore uses

* an **explicit storage capacitor** `Cs` (ideal SPICE capacitor to a plate at
  VDD/2);
* an **explicit bitline capacitance** `Cbl` split into a 4-segment RC ladder;
* the real SKY130 BSIM4 models for every transistor, so that drive, leakage,
  junction and mismatch behaviour come from foundry-calibrated models rather
  than from assumptions.

Absolute retention times are therefore those of a SKY130 logic junction
(tens to hundreds of femtoamperes at 85 °C), not of a DRAM cell junction
(about 1 fA or less). The temperature dependence, the role of the negative
wordline, and the structure of the retention distribution carry over; the
absolute scale does not.

### 1.2 Operating point and sizing

| Quantity | Value | Reasoning |
|---|---|---|
| Array supply VDD | 1.8 V | core supply of the 1.8 V SKY130 devices used in the sense amplifier |
| Bitline precharge VBLP | VDD/2 = 0.9 V | half-VDD sensing: symmetric '1'/'0' signal, no reference cell needed |
| Cell plate | VDD/2 | halves the field across the storage dielectric |
| Wordline high VPP | 3.3 V | must exceed VDD + Vt of the body-biased access device to write a full '1' (see §1.4) |
| Wordline low VNWL | −0.4 V | negative wordline: suppresses subthreshold leakage of stored-'0' cells (see §1.6) |
| Cs | 20 fF | a design choice within the range of storage capacitances of DRAM generations with a 1.2–1.8 V array; Al-Ars (2005) uses a 40 fF example cell |
| Cbl | 85 fF | 512 cells per bitline × 0.15 fF per cell (bitline-to-wordline and bitline-to-storage-node overlap) + 8 fF of sense-amplifier, equaliser and column-select junctions |
| Rbl | 2 kΩ | lumped bitline resistance; with Cbl this gives an RC of ≈0.17 ns, small compared with the 3 ns charge-sharing window |
| Access device | `nfet_g5v0d10v5`, W/L = 0.42/1.0 µm | see §1.3 |
| Sense NMOS / PMOS | `nfet_01v8` / `pfet_01v8`, W/L = 1.0/0.3 µm | longer-than-minimum L to improve matching (Pelgrom), as DRAM sense amplifiers do |
| Equaliser | `nfet_01v8` W/L = 1.0/0.15 µm | sized so that the pair equalises to < 10 mV within tRP = 12 ns |

### 1.3 Choice of access transistor

A DRAM access transistor has to (a) withstand a wordline boosted above VDD,
(b) pass a full VDD level into the cell, and (c) leak as little as possible
when off. Production devices use a thicker gate oxide than the periphery, a
long effective channel (recessed or buried gate) and a high threshold voltage.

In SKY130 the 1.8 V thin-oxide `nfet_01v8` (tox ≈ 4.1 nm) is rated to
VGS ≤ 1.95 V, so its wordline cannot be boosted at all. The thick-oxide
`nfet_g5v0d10v5` (tox ≈ 11.6 nm, VGS up to 5.5 V) is the only SKY130 nMOS
that can take a 3.3 V wordline; it is the honest analogue of the DRAM access
device. Its channel length is set to 1.0 µm, twice the minimum, mirroring the
long effective channel of recessed-gate cells: at VGS = 0 the off-current
drops by an order of magnitude relative to L = 0.5 µm (see
`results/device_params.csv`).

The characterisation (`dramcell.devices`) also shows a less flattering fact:
the thick-oxide device has a worse subthreshold swing (≈130–160 mV/dec) than
the thin-oxide device (≈85–105 mV/dec), so at VGS = 0 it is *not* the lower
leakage device. Its leakage advantage comes entirely from the bias the cell
puts it at: with the bitline at VBLP the source of a stored-'1' cell sits at
0.9 V (VGS ≈ −1.3 V), and the negative wordline pushes a stored-'0' cell to
VGS = −0.4 V.

### 1.4 Charge sharing and the need for VPP

With the bitline precharged to VBLP and the cell at Vcell, opening the
wordline shares charge between Cs and Cbl. Charge conservation gives

    Cs·Vcell + Cbl·VBLP = (Cs + Cbl)·Vfinal
    ΔV_BL = Vfinal − VBLP = (Vcell − VBLP) · Cs / (Cs + Cbl).

In the simulation two effects modify this:

1. **Wordline coupling.** The 3.7 V wordline edge couples into the bitline
   through the access device's gate–drain overlap and shifts both data
   values in the same direction. Taking the differential half-signal
   (ΔV₁ − ΔV₀)/2 removes this common-mode term; the remainder is compared
   with the formula.
2. **Device junction capacitance on the bitline.** The equaliser, latch and
   column-select drains add capacitance that the explicit 85 fF does not
   include. Fitting the half-signal to the formula gives the effective Cbl.

To write a '1', the access device must still conduct when its source (the
cell) approaches VDD, i.e. VPP − VDD must exceed the threshold voltage raised
by body effect at VSB = VDD. The written level is therefore
min(VDD, VPP − Vt(VSB)). `write_read.cir` writes a '1' into a cell holding
'0' at each VPP and reads it back on the next activate.

### 1.5 Sense-amplifier offset and read-failure probability

The latch's input-referred offset Vos is the differential at which its
decision flips. In the Monte Carlo, every instance of the SA netlist draws
independent mismatch parameters from the SKY130 `tt_mm` models; a fixed seed
makes the draw reproducible, so each instance's offset is found by bisection
on its initial differential (10 steps, 0.12 mV resolution).

For NMOS-first sensing the offset is dominated by the n-pair threshold
mismatch, so Vos ≈ √2·σ(Vt,n) is a first-order (Pelgrom) estimate; the full
latch also includes p-pair, current-factor and subthreshold-slope mismatch.

A read of a '1' with signal ΔV fails when Vos > ΔV:

    P_fail(ΔV) = 1 − Φ((ΔV − μ)/σ).

The **sensing limit** is the signal at which P_fail = 10⁻⁹ per read,
ΔV_lim = |μ| + 6.0σ. The retention analysis adds a fixed 19 mV for
non-mismatch noise (bitline-capacitance imbalance 10 mV and coupling 9 mV,
the terms of the 16 Mb budget quoted by Al-Ars 2005).

### 1.6 Leakage paths and retention

In standby (wordline at VNWL, bitline at VBLP) the storage node loses or
gains charge through

| Path | Stored '1' (SN ≈ 1.76 V) | Stored '0' (SN ≈ 0 V) |
|---|---|---|
| Access-transistor subthreshold to the bitline | negligible: VGS = VNWL − VBLP ≈ −1.3 V | charges the node: VGS = VNWL = −0.4 V |
| SN junction (n+ to p-well), diffusion | discharges toward ground | ≈ 0 (no reverse bias) |
| SN junction, SRH generation / trap-assisted | discharges toward ground | ≈ 0 |
| GIDL | predicted negligible by the SKY130 model at these biases | — |

Because every junction current pulls toward the p-well (ground), the charged
state is the one that fails: retention of a true cell is retention of '1'.
A stored '0' is charged by subthreshold current from the bitline, but it
limits itself. The storage node is the transistor's source, so as it rises
its own VGS = VNWL − V_SN becomes more negative and the inflow falls
exponentially. It settles well below the '0' sensing limit (0.28 V) once
the inflow meets the junction outflow. In the Monte Carlo no cell, at any
temperature, was limited by its stored '0'. The negative wordline makes this
work: at VNWL = 0 the '0' leakage at 85 °C is 280× higher (3.9 pA vs
14 fA, `results/cell_leakage_vs_vnwl.csv`).

The SKY130 junction model contains only the diffusion term
(Js·exp(...), activation energy ≈ Eg). The generation term is added as a
behavioural source

    I_gen = q · n_i(T) · A_j · W_dep(V) / (2 τ_g) · Γ,
    W_dep(V) = W₀ · √((V + V_bi)/V_bi),
    n_i(T) ∝ T^1.5 · exp(−Eg(T)/2kT),   Eg(T) Varshni,

with A_j = 0.33 µm² (drain area plus sidewall), W₀ = 50 nm, V_bi = 0.9 V,
τ_g log-normal (median 1 µs, σ_ln = 0.7). A fraction p_tail = 10⁻³ of cells
carries a trap-assisted, field-enhanced multiplier Γ (log-normal, median
300, σ_ln = 1.2); this is the mechanism Hamamoto et al. (1998) and Kim & Lee
(2009) identify for the tail of the retention distribution. These parameters
are assumptions, chosen to be physically plausible, and are the main
non-SPICE input of the study.

The retention time is obtained from the simulated I(V) curve by integrating

    dV/dt = −I_out(V) / Cs,
    t_ret = ∫ Cs dV / I_out(V)   from V_restore to V_min,

where V_min is the cell voltage at which the read signal equals the
sensing requirement:

    ΔV_BL(V) = a·(V − VBLP) + b ≥ ΔV_lim + 19 mV,

with the transfer ratio a = Cs/(Cs + Cbl,eff) and the wordline-coupling
offset b taken from the charge-sharing simulation. A direct 2 s transient
of the nominal cell at 85 °C checks the integration.

The tail cells are simulated with importance sampling (500 tail and 2000
main cells); every cell carries a weight so that the plotted cumulative
distribution represents p_tail = 10⁻³.

### 1.7 Shmoo

`spice/scripts/shmoo.sh` sweeps the array supply (VPP fixed at 3.3 V, VBLP
and the plate tracking VDD/2) against tRCD, the time from wordline rise to
column select. Sense enable is self-timed 4 ns after the wordline. A point
passes only if both a stored '1' and a stored '0'

* reach the local I/O pair with the right sign and at least 0.3 V of
  differential at the end of the 3 ns column-select pulse, and
* are restored to the correct side of the cell (≥ 0.8·VDD or ≤ 0.2·VDD)
  when the wordline closes.

Two failure mechanisms shape the boundary: column select opening before the
latch has developed (LIO differential too small), and at low VDD the
n-latch overdrive VBLP − Vt,n shrinking towards zero, which slows the
resolution of a '0' far more than of a '1' (a '1' raises the gate of the
n-device that discharges BLB, a '0' lowers it).

### 1.8 Simulation hygiene

* `gmin`: ngspice's default 10⁻¹² S across every junction would add about
  1 pA of fictitious leakage — more than the real cell leakage. Transient
  runs use 10⁻¹⁵ S and leakage runs 10⁻²¹ S.
* The stock `sky130.lib.spice` takes about 14 s to parse; `spice/lib/mklib.sh`
  builds a lean library with only the four MOSFET families and the junction
  diode used here (under 1 s), keeping the PDK's own corner and mismatch
  files.
* Monte Carlo reproducibility: `.option seed=N` fixes the mismatch draws; the
  same seed at every temperature gives the same cells at every temperature.

## Part 2 — Array model assumptions

| Parameter | Value | Note |
|---|---|---|
| Bank | 16 subarrays × 512 rows × 1,024 columns | open bitline; odd subarrays store inverted data |
| Row scramble | bits 1–2 inverted when bit 3 is set | self-inverse; about half of logical neighbour pairs are not physical neighbours inside affected blocks |
| Hard defects per bank | negative binomial, mean 3, α = 2 | mix: single cell 40%, coupling 18%, particle 10%, WL open 7%, BL short 7%, sense amp 7%, WL short 6%, row decoder 5% |
| Weak-retention cells | Poisson, mean 60 per bank | lognormal at 85 °C, median 400 ms, σ(ln) = 1.1 |
| Temperature acceleration | 2.05× per 10 °C | fitted to the SPICE tail cells (`results/retention_mc_cells.csv`) |
| VRT | 15% of weak cells; seen in the good state on the tester half the time | good-state factor lognormal, median 3×, σ(ln) = 0.5 |
| Hammer-susceptible cells | Poisson, mean 25 per bank | flip dose lognormal, median 120k, σ(ln) = 0.35 (sum over both neighbours) |
| Field conditions | 85 °C, 64 ms refresh; effective hammer dose 40k | a defect "escapes" if it would fail under these and was neither found nor replaced |
| Spares | 4 rows + 4 columns per subarray (default) | repair is per subarray |
| Tester timing | tRC 45.75 ns, tCCD 2.5 ns, x8 BL8 | one bank, row-by-row passes |

Why the absolute retention median is assumed rather than taken from SPICE:
SKY130 junctions leak about 100× more than a DRAM storage junction, so the
SPICE tail sits at ~24 ms at 85 °C. Only the temperature dependence carries
over; the 400 ms median puts a few cells per bank under the 64 ms refresh
window, the regime a retention screen and repair are designed for.

Fault simulation is exact for unlinked faults: each primitive is evaluated
against the full operation sequence of a test in address order, with random
power-up contents. Results for stateless primitives are memoised by
(fault type, parameters, data-background bits, address order), which is what
makes 10,000 dies × 20 tests tractable.
