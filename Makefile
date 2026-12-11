# DRAM failure analysis -- reproducible flow.
#
#   make pdk      fetch the pinned SKY130 primitive library with ciel
#   make lib      build the lean ngspice model library from the PDK
#   make spice    Part 1: all circuit simulations, tables and figures
#   make array    Part 2: array test, EFA and repair analysis
#   make all      both parts
#   make test     unit tests
#   QUICK=1 make spice   reduced Monte Carlo sizes and sweep grids (CI)

SHELL        := /bin/bash
PDK_ROOT     ?= $(HOME)/.ciel
PDK_VERSION  ?= 4a46946ab0872695328d26f5b1900f3173c2cfdb
PYTHON       ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
JOBS         ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
LIB          := build/sky130_dram.lib

export JOBS QUICK

.PHONY: all pdk lib spice array test devices waveforms charge-share sa-offset retention shmoo docker clean

all: spice array

pdk:
	@if [ -f "$(PDK_ROOT)/sky130A/libs.tech/ngspice/sky130.lib.spice" ]; then \
	  echo "SKY130 already enabled under $(PDK_ROOT)"; \
	else \
	  ciel enable --pdk-root "$(PDK_ROOT)" --pdk-family sky130 -l sky130_fd_pr $(PDK_VERSION); \
	fi

lib: $(LIB)

$(LIB): spice/lib/mklib.sh
	bash spice/lib/mklib.sh "$(PDK_ROOT)" $@

# Order matters: the SA Monte Carlo reads the charge-sharing result, and the
# retention analysis reads both (sensing limit, transfer ratio, restore level).
spice: devices waveforms charge-share sa-offset retention shmoo

devices: $(LIB)
	$(PYTHON) -m dramcell.devices

waveforms: $(LIB)
	$(PYTHON) -m dramcell.waveforms

charge-share: $(LIB)
	bash spice/scripts/sweep_charge_share.sh results
	$(PYTHON) -m dramcell.charge_share

sa-offset: charge-share
	$(PYTHON) -m dramcell.sa_offset

retention: waveforms charge-share sa-offset
	$(PYTHON) -m dramcell.retention

shmoo: $(LIB)
	bash spice/scripts/shmoo.sh tt 25 results/shmoo_tt_25.csv
	bash spice/scripts/shmoo.sh ss 85 results/shmoo_ss_85.csv
	$(PYTHON) -m dramcell.shmoo

array:
	$(PYTHON) -m dramsim.run_all

test:
	$(PYTHON) -m pytest

docker:
	docker build -t dram-failure-analysis .
	docker run --rm -v "$(CURDIR)/docs/figures:/work/docs/figures" \
	  -v "$(CURDIR)/results:/work/results" dram-failure-analysis

clean:
	rm -rf build .pytest_cache
