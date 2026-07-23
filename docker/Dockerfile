# hzrd — hazard-platform state runner.
#
# Two-stage build: a micromamba layer installs the geo stack from
# conda-forge (GDAL/PROJ/rasterio/etc.), then the project itself is pip-
# installed editable on top. Image stays under ~2 GB.
#
# Build:    docker build -t hzrd:latest -f docker/Dockerfile .
# Run:      docker run --rm -v hzrd-cache:/cache -v hzrd-out:/out hzrd:latest --state RI
# Teardown: docker rmi hzrd:latest && docker volume rm hzrd-cache hzrd-out
#
# Source data is downloaded on first run into /cache (a named volume so
# subsequent runs are fast). Gold parquet + HTML viz are written to /out.

ARG MAMBA_VERSION=1.5.8
FROM mambaorg/micromamba:${MAMBA_VERSION}

# Run as root only during install; switch back to the unprivileged
# micromamba user before EXPOSE/ENTRYPOINT.
USER root

# Quality-of-life utilities the geo stack expects.
RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        ca-certificates curl git make build-essential \
    && rm -rf /var/lib/apt/lists/*

# 1) conda environment
COPY --chown=$MAMBA_USER:$MAMBA_USER docker/environment.yml /tmp/environment.yml
RUN micromamba install -n base -y -f /tmp/environment.yml && \
    micromamba clean --all --yes

# 2) project source
ARG APP_HOME=/app
WORKDIR ${APP_HOME}
COPY --chown=$MAMBA_USER:$MAMBA_USER pyproject.toml ${APP_HOME}/pyproject.toml
COPY --chown=$MAMBA_USER:$MAMBA_USER README.md ${APP_HOME}/README.md

# pip-only runtime deps the conda env does not provide (the geo stack comes
# from conda-forge above). Installed BEFORE copying src so editing source does
# not bust this (heavy: pyspark) layer's cache. `--no-deps -e .` below then
# stays conflict-free with conda's numpy/pandas/geopandas.
ARG MAMBA_DOCKERFILE_ACTIVATE=1
RUN pip install \
        "pyspark>=3.5" "delta-spark>=3.1" "click>=8.0" \
        "structlog>=23.0" "sympy>=1.13"

COPY --chown=$MAMBA_USER:$MAMBA_USER src ${APP_HOME}/src
COPY --chown=$MAMBA_USER:$MAMBA_USER configs ${APP_HOME}/configs

# Editable install of the project + optional extras (e.g. INSTALL_EXTRAS="viz").
ARG INSTALL_EXTRAS=""
RUN pip install --no-deps -e . \
    && if [ -n "$INSTALL_EXTRAS" ]; then pip install -e ".[$INSTALL_EXTRAS]"; fi

# 3) cache + output volumes
RUN mkdir -p /cache /out && chown -R $MAMBA_USER:$MAMBA_USER /cache /out
VOLUME ["/cache", "/out"]
ENV HZRD_CACHE_DIR=/cache HZRD_OUT_DIR=/out

USER $MAMBA_USER
ENTRYPOINT ["micromamba", "run", "-n", "base", \
            "python", "-m", "hazard_platform.orchestration.state_runner"]
CMD ["--state", "RI", "--days", "365"]
