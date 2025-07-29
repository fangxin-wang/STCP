#!/bin/bash

# Activate conda environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate stcp

# Contaminated CP evaluation - Version 2: Force model to use contaminated adjacency
# This version uses pre-trained models and forces them to use contaminated adjacency matrices

echo "Starting contaminated CP evaluation (force adjacency version)..."

# Create results directory if it doesn't exist
mkdir -p result_csv

for DATASET in "PEMS03_top_12" "PEMS03_w12"
do
  for MODEL in  'AGCRN' #'AGCRN' 'ASTGCN' 'STGODE'
  do
    # Define the output file for contamination results
    OUTPUT_FILE="result_csv/contaminated_force_${DATASET}_${MODEL}.csv"
    echo "dataset,syn_seed,tinit,lambda,gamma,cov_type,noise_scale,contamination_seed,picp_mean,eff_mean,eff_var" > $OUTPUT_FILE
    
    echo "Processing $DATASET with $MODEL (force adjacency version)..."
    
    # Test with different contamination parameters
    for NOISE_SCALE in 0.0 0.5 1.0 2.0 3.0
    do
      for CONT_SEED in 0
      do
        for LMBD in 0.6
        do
          for GAMMA in 0 0.01
          do
            echo "Testing: NOISE=$NOISE_SCALE, SEED=$CONT_SEED, LMBD=$LMBD, GAMMA=$GAMMA"
            
            OUTPUT=$(python3 -W ignore model/Run_contaminate_force.py \
              --model $MODEL \
              --dataset $DATASET \
              --mode 'test' \
              --PCP_ellip_test \
              --lmbd $LMBD \
              --gamma $GAMMA \
              --Cov_type ellip \
              --tinit 500 \
              --noise_scale $NOISE_SCALE \
              --contamination_seed $CONT_SEED \
              --device cuda:0 \
              --weight_type 'offline')
            
            EXIT_CODE=$?
            if [ $EXIT_CODE -eq 0 ] && [ -n "$OUTPUT" ]; then
              # Extract the last line which contains the CSV format result
              RESULT_LINE=$(echo "$OUTPUT" | grep "^$DATASET," | tail -n1)
              if [ -n "$RESULT_LINE" ]; then
                echo $RESULT_LINE >> $OUTPUT_FILE
                echo "  ✓ Success: PICP=$(echo $RESULT_LINE | cut -d',' -f9 | xargs)%"
              else
                echo "  ✗ No valid result line found"
              fi
            else
              echo "  ✗ Test failed (exit code: $EXIT_CODE)"
            fi
          done
        done
      done
    done
    
    echo "Completed $DATASET with $MODEL (force adjacency). Results saved to $OUTPUT_FILE"
  done
done

echo "All contaminated adjacency forcing completed!"
echo "Results saved in result_csv/ directory with prefix 'contaminated_force_'"
