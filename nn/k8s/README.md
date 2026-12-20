# Training on Kubernetes with a GPU

Manifests for long runs on a node with one NVIDIA GPU. Tested on single-node Kubernetes with an RTX 3090: training does ~17.5k decisions per second and is bound by the CPU (the game pool); GPU load is 2–31%. The more fast cores, the better.

## How it is laid out

Everything lives in the `durak` namespace; `kubectl delete ns durak` removes it all, volume included.

| What | File | Why |
|---|---|---|
| volume `durak-work` (25 GB), mounted at `/work` | `dev.yaml` | code (`/work/durak`), rustup and cargo, the Python environment (`/work/venv`, ~5 GB with PyTorch for CUDA), runs (`/work/runs`, ~0.7 GB per 12 hours) |
| pod `durak-dev` without a GPU | `dev.yaml` | installation, building `durak_rs`, tests, moving files; lives permanently (`sleep infinity`) |
| Job `durak-train-NAME` with a GPU | `train.yaml`, `render-train.sh` | one training run (`durak_train.dmc`); holds the GPU only while it runs |
| Job `durak-gpu-NAME` with a GPU | `gpu.yaml`, `render-gpu.sh` | any other `durak_train` module: the bench with search, training the hand guess |
| Job `durak-train-gpu-probe` | `probe.yaml` | 10 minutes of training to measure speed |

The image is `python:3.12-bookworm`, pinned by digest; it has gcc and git. CUDA need not be installed: the PyTorch package for CUDA ships its own libraries, and `runtimeClassName: nvidia` puts the driver into the pod.

**Change for your cluster:** the volume's storage class (`storageClassName: zfs-nvme` in `dev.yaml`), `runtimeClassName`, and the CPU and memory limits in the manifests.

**One volume, one pod.** A `ReadWriteOnce` volume on a local disk does not mount into two pods at once, even on one node: the Job hangs in `ContainerCreating`. Before starting a Job, delete the dev pod (`kubectl -n durak delete pod durak-dev`); afterwards create it again from `dev.yaml`. Everything needed lives on the volume.

## Order of work

1. **Pod and environment.** `kubectl apply -f nn/k8s/dev.yaml`, then inside the pod (`kubectl -n durak exec -it durak-dev -- bash`): `pip install --user uv`, rustup (stable, minimal profile), `uv venv /work/venv --python 3.12`, `uv pip install torch numpy maturin pytest` (PyTorch for your CUDA version), `git clone` the repository into `/work/durak`, `cd /work/durak/nn/py && maturin develop --release`, the tests.
2. **A run.** The scripts only print the manifest:
   ```sh
   kubectl -n durak delete pod durak-dev
   nn/k8s/render-train.sh NAME 600 --canonical --shuffle --lr 1e-4 --buffer 2000000 | kubectl apply -f -
   ```
   `MINUTES` is the training length; the Job is stopped after `MINUTES + 30` minutes. On SIGTERM training saves `last.pt` and exits; starting again with the same name continues the run (`--resume auto`) — delete the previous Job first. GPU load is written next to the run: `/work/runs/NAME.gpu.csv`.
3. **Results.** Create the dev pod again and fetch the run:
   ```sh
   kubectl -n durak exec durak-dev -- tar -cz -C /work/runs NAME | tar -xz -C nn/train/runs/
   ```

For `render-gpu.sh` the limit (`MINUTES`) counts from the Job's creation, including waiting for the GPU in the queue.
