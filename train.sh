#!/bin/bash
# Usage: CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh configs/train/8b_math.yaml [section.key=value ...]
torchrun --nproc_per_node gpu -m cd1.train config="$1" "${@:2}"
