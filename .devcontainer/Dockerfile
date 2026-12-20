FROM mcr.microsoft.com/devcontainers/base:bookworm

# Building Rust and Python extensions (PyO3); ssh and rsync for the training server.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential pkg-config openssh-client rsync jq \
 && rm -rf /var/lib/apt/lists/*

# uv installs Python 3.12 and the training dependencies (PyTorch and the rest).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
