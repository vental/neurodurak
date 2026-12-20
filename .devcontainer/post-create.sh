#!/usr/bin/env bash
# Runs once after the container is created.
set -euo pipefail
cd "$(dirname "$0")/.."

# Volumes start out owned by root.
sudo chown -R vscode:vscode /home/vscode/.cache/uv /home/vscode/.claude

# The Python the training is tested with.
uv python install 3.12

# The bot for the browser (nn/wasm/build.sh): the wasm-bindgen program has to be of exactly
# the version of the wasm-bindgen crate in nn/Cargo.lock. Compiles for a few minutes.
bindgen=$(sed -n '/^name = "wasm-bindgen"$/{n;s/^version = "\(.*\)"$/\1/p;}' nn/Cargo.lock)
if [ -n "$bindgen" ] && [ "$(wasm-bindgen --version 2>/dev/null | cut -d' ' -f2)" != "$bindgen" ]; then
  cargo install wasm-bindgen-cli --version "$bindgen" --locked
fi

echo
echo "Ready: node $(node --version), $(cargo --version), $(uv --version), $("$(uv python find 3.12)" --version)."
