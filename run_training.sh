#!/bin/bash
NUM_GPUS="${1:-2}"
cd /mnt
deepspeed --num_gpus="$NUM_GPUS" train.py
