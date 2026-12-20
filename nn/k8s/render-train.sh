#!/bin/sh
# Print the Job manifest of a training run; nothing is applied.
#   nn/k8s/render-train.sh NAME MINUTES [dmc arguments...]
#   nn/k8s/render-train.sh b-long 600 --canonical --shuffle --opponents net:48,bot1:1,bot4:1 | kubectl apply -f -
# Re-running the same NAME continues the run from its last.pt (--resume auto); delete the
# finished Job first (kubectl -n durak delete job durak-train-NAME).
set -eu
[ $# -ge 2 ] || { echo "usage: $0 NAME MINUTES [dmc arguments...]" >&2; exit 2; }
name=$1 minutes=$2
shift 2
case $name in *[!a-z0-9-]*) echo "NAME: lowercase letters, digits and '-' only" >&2; exit 2 ;; esac
deadline=$(( ${minutes%.*} * 60 + 1800 ))
sed -e "s|RUN_NAME|$name|g" -e "s|RUN_MINUTES|$minutes|g" -e "s|RUN_DEADLINE|$deadline|g" -e "s|RUN_ARGS|$*|g" \
  "$(dirname "$0")/train.yaml"
