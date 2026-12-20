#!/bin/sh
# Build the bot's WebAssembly module: durak.js and durak_bg.wasm.
#   nn/wasm/build.sh [WEIGHTS [OUT]]
# WEIGHTS: a file of `python -m durak_train.export`, copied there as net.bin: the network the
# game plays with. OUT: the folder to write to, by default nn/wasm/pkg (not in git); the
# game keeps the three files in its web/wasm.
# Needs the rustup target wasm32-unknown-unknown and the wasm-bindgen program of the version
# in nn/Cargo.lock (.devcontainer installs both).
set -eu
weights=
[ $# -eq 0 ] || weights=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
out=
[ $# -lt 2 ] || { mkdir -p "$2"; out=$(cd "$2" && pwd); }
cd "$(dirname "$0")/.."
[ -n "$out" ] || out=$PWD/wasm/pkg
want=$(sed -n '/^name = "wasm-bindgen"$/{n;s/^version = "\(.*\)"$/\1/p;}' Cargo.lock)
have=$(wasm-bindgen --version 2>/dev/null | cut -d' ' -f2 || true)
if [ "$have" != "$want" ]; then
  echo "wasm-bindgen $want is needed, found ${have:-none}: cargo install wasm-bindgen-cli --version $want --locked" >&2
  exit 1
fi
cargo build --release -p durak-wasm --target wasm32-unknown-unknown
wasm-bindgen target/wasm32-unknown-unknown/release/durak_wasm.wasm --target web --out-dir "$out" --out-name durak
[ -z "$weights" ] || cp "$weights" "$out/net.bin"
ls -l "$out"
