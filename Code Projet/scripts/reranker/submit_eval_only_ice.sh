#!/bin/bash
# Job SLURM — évaluation Mistral reranker uniquement (pas d'entraînement)
# Évalue sur 500 requêtes pour tenir dans le temps imparti
# Soumettre avec : sbatch scripts/reranker/submit_eval_only_ice.sh

#SBATCH --job-name=mistral-eval
#SBATCH --account=ens-h26-glo4030-eq29
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/eval-%j.out
#SBATCH --error=logs/eval-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ibrahim.hadjarab@gmail.com

module load enseignement/GLO-4030
module load gcc arrow

pip install ir_datasets bm25s python-dotenv --user --quiet

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs results

if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

echo "=============================="
echo "Job eval Mistral | Début : $(date)"
echo "=============================="

# Évaluation sur 500 requêtes — ~1.3h par run, 4 runs = ~6h
for rank in 4 8 16; do
    echo "[eval] rank=$rank..."
    python scripts/reranker/eval.py \
        --adapter_path results/mistral_lora_r${rank}/best_checkpoint \
        --lora_rank    $rank \
        --top_k_first  50 \
        --batch_size   8 \
        --max_length   256 \
        --max_queries  500
done

echo "[eval] zero-shot..."
python scripts/reranker/eval.py \
    --zero_shot \
    --top_k_first 50 \
    --batch_size  8 \
    --max_length  256 \
    --max_queries 500

echo "=============================="
echo "Fin : $(date)"
echo "=============================="
