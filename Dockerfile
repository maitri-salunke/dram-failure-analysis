# Reproduces the whole flow on Ubuntu: ngspice + SKY130 (via ciel) + Python.
#   docker build -t dram-failure-analysis .
#   docker run --rm dram-failure-analysis            # make all, then make test
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PDK_ROOT=/opt/pdk \
    PDK_VERSION=4a46946ab0872695328d26f5b1900f3173c2cfdb \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    MPLBACKEND=Agg

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ngspice make bash gawk sed coreutils python3 python3-venv python3-pip ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv "$VIRTUAL_ENV" \
 && pip install --no-cache-dir -r /tmp/requirements.txt ciel

# Only the primitive-device library is needed (~400 MB unpacked).
RUN ciel enable --pdk-root "$PDK_ROOT" --pdk-family sky130 -l sky130_fd_pr "$PDK_VERSION"

WORKDIR /work
COPY . /work

CMD ["bash", "-c", "make all PYTHON=python3 && make test PYTHON=python3"]
