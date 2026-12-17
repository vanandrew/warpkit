# syntax=docker/dockerfile:1

# ── Builder: compile the extension, run the test suite, then reinstall a
# runtime-only (no dev group, non-editable) environment to copy out. ──────
FROM ubuntu:26.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

# C toolchain (Rust links through cc) + git (the build backend reads the
# version from .git) + curl for rustup. maturin comes from PyPI, Python from uv.
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential git ca-certificates curl && \
    rm -rf /var/lib/apt/lists/*

# Rust from rustup rather than apt, so the toolchain is current stable.
ENV RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/opt/cargo \
    PATH=/opt/cargo/bin:${PATH}
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
    sh -s -- -y --profile minimal --no-modify-path

# Pinned so image builds are reproducible; Dependabot bumps it.
COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /uvx /usr/local/bin/

# Python and the venv live at fixed paths so the runtime stage can copy them
# verbatim (the venv's interpreter symlink points into /opt/python).
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /src
# .git is deliberately included (see .dockerignore): the build backend
# (build_backend/maturin_git_version.py) reads the version from it.
COPY . .

# Build warpkit once as a regular (non-editable) package so the venv doesn't
# depend on /src, and install the dev group to test it. --import-mode=append
# makes pytest import the installed package rather than the source tree.
RUN uv sync --locked --group dev --no-editable
RUN uv run --locked --no-sync pytest -q --import-mode=append

# Drop the dev group. warpkit is already installed from the same source, so
# uv leaves it alone and nothing is recompiled.
RUN uv sync --locked --no-dev --no-editable


# ── Runtime: just the Python interpreter and the venv. ──────────────────────
FROM ubuntu:26.04
LABEL maintainer="Andrew Van <vanandrew77@gmail.com>"

COPY --from=builder /opt/python /opt/python
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:${PATH}

# Run as the base image's unprivileged `ubuntu` user (uid 1000). When writing
# to a bind mount, pass `--user "$(id -u):$(id -g)"` so outputs are owned by
# you; the interpreter and venv are world-readable, so any uid works.
USER ubuntu
WORKDIR /data

ENTRYPOINT ["wk-medic"]
