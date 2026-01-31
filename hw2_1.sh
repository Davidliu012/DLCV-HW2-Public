#!/bin/bash

# TODO - run your inference Python3 code
file_to_generated_images="$1"

python3 p1_main.py --output_folder "$file_to_generated_images"