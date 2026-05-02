#!/bin/bash
# Job SLURM — fine-tuning léger du cross-encoder BGE sur ICE

#SBATCH --job-name=bge-reranker-train
#SBATCH --account=ens-h26-glo4030-eq29
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/bge-reranker-train-%j.out
#SBATCH --error=logs/bge-reranker-train-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ibrahim.hadjarab@gmail.com

module load enseignement/GLO-4030
module load gcc arrow

pip install sentence-transformers ir_datasets python-dotenv --user --quiet

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs results

mkdir -p $HOME/tmp $HOME/.ir_datasets
export TMPDIR=$HOME/tmp
export IR_DATASETS_HOME=$HOME/.ir_datasets
export WANDB_DISABLED=true

python scripts/train_cross_encoder.py \
    --model BAAI/bge-reranker-v2-m3 \
    --max_train_triplets 5000 \
    --epochs 1 \
    --batch_size 2 \
    --lr 2e-5 \
    --max_seq_length 256 \
    --seed 42 \
    --output_dir results/bge_reranker_ft
