#!/usr/bin/env bash
# Usage: scripts/run_demo.sh path/to/image.jpg [path/to/model.joblib]
python src/demo/run_demo.py --input "$1" ${2:+--model $2}