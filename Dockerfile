# The environment the tables are made in: Python 3.13.7 and the libraries of requirements.lock, BLAS on one thread per
# process and OpenBLAS's Haswell kernels on every x86-64 machine (its choice by CPU would change the last digits); NumPy still
# picks its own instructions by CPU (see README.md, "Running"). The image is built for x86-64 on every host.
#   docker build -t rcbif .
#   docker run --rm -v "$PWD":/work rcbif python scripts/run.py configs/lorenz_full_observe/line.json line
FROM --platform=linux/amd64 python:3.13.7-slim

ENV OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    OPENBLAS_CORETYPE=Haswell \
    PYTHONPATH=/work/src \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg

COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir -r /tmp/requirements.lock

WORKDIR /work
