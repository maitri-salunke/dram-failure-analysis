# DRAM failure analysis: from the 1T1C cell to the fail bit map

Two connected studies of DRAM yield and quality:

1. **Cell and sense-amplifier circuits** — a 1T1C DRAM column simulated in
   ngspice with the SkyWater SKY130 device models: charge sharing, sense-amplifier
   offset Monte Carlo, retention versus temperature, and shmoo plots.
2. **Array test, electrical failure analysis and repair** — an array model with
   physical address scrambling, fault injection, march tests, fail-bit-map
   signature classification, redundancy allocation and test-flow optimisation.

## How to run

```bash
make pdk      # fetch the pinned SKY130 primitive library (ciel)
make lib      # build the lean ngspice model library
make all      # every simulation, table and figure
make test     # unit tests
```

## Part 1 — Cell and sense-amplifier circuits (SKY130, ngspice)

_In progress._

## Part 2 — Array test, EFA and repair

_To be added._

## References

_To be added._
