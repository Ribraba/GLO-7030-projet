#!/bin/bash
# Script SLURM pour le cluster ICE de l'Université Laval
# Soumettre avec : sbatch scripts/submit_ice.sh
# Surveiller     : sq
# Annuler        : scancel <JobID>
#
# Ressources : 4 shards GPU (~8-16 Go VRAM), 16 Go RAM, 4 CPUs, 24h

#SBATCH --job-name=mistral-reranker
#SBATCH --account=ens-h26-glo4030-eq29
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/ice-%j.out
#SBATCH --error=logs/ice-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ibrahim.hadjarab@gmail.com

# --- Environnement ---
module load enseignement/glo-7030   # à ajuster si le nom du module est différent

cd $SLURM_SUBMIT_DIR
mkdir -p logs results

# Charger le token HuggingFace depuis .env
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

echo "=============================="
echo "Job ID   : $SLURM_JOB_ID"
echo "Node     : $SLURM_NODELIST"
echo "Début    : $(date)"
echo "=============================="

# --- Étape 1 : BM25 baseline (si pas encore fait) ---
if [ ! -f "results/bm25_msmarco_dev/metrics.json" ]; then
    echo "[1/5] Construction index BM25..."
    python scripts/run_bm25_eval.py
fi

# --- Étapes 2-4 : Entraînement avec ablations sur le rang LoRA ---
# Paramètres ajustés pour tenir dans les shards ICE :
#   batch_size=1 + grad_accum=32 → batch effectif = 32
#   max_length=256 pour réduire la VRAM des activations

for rank in 8 4 16; do
    echo "[train] LoRA rank=$rank..."
    python scripts/reranker/train.py \
        --lora_rank      $rank \
        --epochs         2 \
        --batch_size     1 \
        --grad_accum     32 \
        --max_length     256 \
        --max_train_samples 500000 \
        --seed           42
done

# --- Étape 5 : Évaluation des 3 checkpoints + zero-shot ---
for rank in 4 8 16; do
    echo "[eval] rank=$rank..."
    python scripts/reranker/eval.py \
        --adapter_path results/mistral_lora_r${rank}/best_checkpoint \
        --lora_rank    $rank \
        --batch_size   4 \
        --max_length   256
done

echo "[eval] zero-shot (modèle de base sans fine-tuning)..."
python scripts/reranker/eval.py --zero_shot --max_length 256

echo "=============================="
echo "Fin : $(date)"
echo "=============================="
