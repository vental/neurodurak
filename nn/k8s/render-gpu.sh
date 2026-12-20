#!/bin/sh
# Print the Job manifest of a GPU run of a durak_train module; nothing is applied.
#   nn/k8s/render-gpu.sh NAME MINUTES MODULE [arguments...]
#   nn/k8s/render-gpu.sh rollouts 60 evaluate /work/runs/a/last.pt /work/runs/a/last.guess.pt+search:guess=1 \
#       --vs bot5:16 --games 1024 --device cuda | kubectl apply -f -
#   nn/k8s/render-gpu.sh guess-a 20 guess /work/runs/a/last.pt --minutes 10 | kubectl apply -f -
# MINUTES is the Job's deadline and counts from its creation: add the time it may wait
# for the GPU behind other Jobs.
set -eu
[ $# -ge 3 ] || { echo "usage: $0 NAME MINUTES MODULE [arguments...]" >&2; exit 2; }
name=$1 minutes=$2 module=$3
shift 3
case $name in *[!a-z0-9-]*) echo "NAME: lowercase letters, digits and '-' only" >&2; exit 2 ;; esac
case $module in *[!a-z_]*) echo "MODULE: a module of durak_train, such as evaluate" >&2; exit 2 ;; esac
sed -e "s|RUN_NAME|$name|g" -e "s|RUN_DEADLINE|$(( ${minutes%.*} * 60 ))|g" -e "s|RUN_MODULE|$module|g" -e "s|RUN_ARGS|$*|g" \
  "$(dirname "$0")/gpu.yaml"
