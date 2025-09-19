#!/bin/bash

set -e

CONFIG_FILE=${1:-"config.json"}

# Check Python environment
echo "Checking Python environment..."
python --version
echo "Checking required packages..."
python -c "import numpy, torch, faiss, sklearn, tqdm; print('All required packages are installed')"

# Check GPU
echo "Checking GPU status..."
python -c "
import faiss
if faiss.get_num_gpus() > 0:
    print(f'Detected {faiss.get_num_gpus()} GPUs')
else:
    print('No GPU detected, using CPU mode')
"

# Check configuration file
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Configuration file $CONFIG_FILE does not exist"
    exit 1
fi

echo "Using configuration file: $CONFIG_FILE"

# Build command
CMD="python hierarchical_clustering.py --config $CONFIG_FILE"

echo "Starting clustering..."
echo "Executing command: $CMD"

# Run clustering
eval $CMD

echo "Clustering completed!"
echo "Results saved in: $OUTPUT_DIR"
