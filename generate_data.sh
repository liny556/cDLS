#!/bin/bash
set -e
# Complete data generation before starting the learning command.
for DIM in 25
do
  for SIGMA in .25
    do
      output="./DATASETS/ising_dim_${DIM}_sigma_${SIGMA}"
      if [[ -f "$output/data.pkl" ]]; then
          echo "Reusing $output/data.pkl"
          continue
      fi
      python pcd.py \
            --save_dir "$output" --data_file "$output/data.pkl" \
            --model lattice_ising --data_model lattice_ising --dim "${DIM}" --sigma "${SIGMA}"
  done
done
