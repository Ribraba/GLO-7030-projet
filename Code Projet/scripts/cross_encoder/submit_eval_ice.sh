#!/bin/bash
# Job SLURM — évaluation du cross-encoder BGE sur MS MARCO dev

#SBATCH --job-name=bge-reranker-eval
#SBATCH --account=ens-h26-glo4030-eq29
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/bge-reranker-eval-%j.out
#SBATCH --error=logs/bge-reranker-eval-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ibrahim.hadjarab@gmail.com

module load enseignement/GLO-4030
module load gcc arrow

pip install sentence-transformers ir_datasets bm25s python-dotenv --user --quiet

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs results

python scripts/cross_encoder/eval.py \
    --model_path results/bge_reranker_ft/best_checkpoint \
    --top_k_first 20 \
    --top_k_rerank 10 \
    --batch_size 8 \
    --max_length 256 \
    --run_name bge_reranker_ft_msmarco_dev
