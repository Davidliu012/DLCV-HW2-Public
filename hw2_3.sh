#!/bin/bash

# TODO - run your inference Python3 code
input_json_path="$1"
output_dir="$2"
model_ckpt_dir="$3"

python3 p3_main.py  --input_json_path "$input_json_path" --output_dir "$output_dir" --ckpt "$model_ckpt_dir"