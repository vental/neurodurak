# Dev container

## What is inside

| What | Why |
|---|---|
| Node 24 | checking the WebAssembly build (`nn/wasm/check.mjs`) |
| Rust (stable, rustfmt, clippy) | the engine, bots, the bot without Python |
| the `wasm32-unknown-unknown` target and `wasm-bindgen` | building the bot for WebAssembly (`nn/wasm/build.sh`) |
| uv and Python 3.12 | training |
| Claude Code | |
| ssh, rsync | working with the server where training runs |

The container is named `durak-nn` (`runArgs` in `devcontainer.json`).

To open it in VS Code: "Dev Containers: Reopen in Container". From a terminal:

```sh
devcontainer up --workspace-folder .
docker exec -it -u vscode -w "/workspaces/$(basename "$PWD")" durak-nn bash
```

## Things to know

- **The host GPU is not available in the container** (Docker on macOS does not expose it). This costs almost nothing: the network is small, most of the time goes into games, and those run on the CPU anyway. Long runs go on a machine with a GPU (`nn/k8s/`).
- **ssh from the container.** VS Code forwards the host's ssh-agent into the container by itself; with the `devcontainer` CLI forward the agent yourself (mount the agent socket in `mounts` and set its path in `containerEnv.SSH_AUTH_SOCK`).
- **The Claude Code login** is kept in the `durak-claude` volume and survives rebuilds. Log in once.
