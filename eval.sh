#!/bin/bash
# Usage: [CUDA_VISIBLE_DEVICES=0,1] bash eval.sh configs/eval/8b.yaml [key=value ...]
# One process per GPU. The processes split the (job, set) units among themselves.
gpus=${CUDA_VISIBLE_DEVICES:-0}
for gpu in ${gpus//,/ }; do
  CUDA_VISIBLE_DEVICES=$gpu python evaluate.py config="$1" "${@:2}" &
done
wait
