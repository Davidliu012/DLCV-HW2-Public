#!/bin/bash

# TODO - run your inference Python3 code
noise_dir="$1"
output_dir="$2"
model_weight_dir="$3"

python3 p2_main.py --noise_dir "$noise_dir" --output_dir "$output_dir" --model_weight_dir "$model_weight_dir"