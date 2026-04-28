#!/bin/bash
# Script SLURM pour Calcul Québec — grappe Narval
# Soumettre avec : sbatch scripts/submit_narval.sh
#
# Ressources : 1 GPU A100 40GB, 32 Go RAM, 8 CPUs, 12 heures
# Temps estimé : ~6h pour 2 époques sur 500k exemples avec Mistral-7B QLoRA

#SBATCH --job-name=mistral-reranker
#SBATCH --account=def-VOTRE_PROF          # à remplacer par le compte du groupe
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ibrahim.hadjarab@gmail.com

# --- Environnement ---
module load python/3.10
source $SLURM_TMPDIR/venv/bin/activate 2>/dev/null || python -m venv $SLURM_TMPDIR/venv && source $SLURM_TMPDIR/venv/bin/activate

pip install --quiet -r requirements.txt
pip install --quiet peft>=0.10.0 bitsandbytes>=0.43.0 accelerate>=0.29.0

# --- Répertoire de travail ---
cd $SLURM_SUBMIT_DIR
mkdir -p logs results

echo "=============================="
echo "Job ID   : $SLURM_JOB_ID"
echo "Node     : $SLURM_NODELIST"
echo "GPU      : $CUDA_VISIBLE_DEVICES"
echo "Début    : $(date)"
echo "=============================="

# --- Étape 1 : BM25 baseline (si pas encore fait) ---
if [ ! -f "results/bm25_msmarco_dev/metrics.json" ]; then
    echo "[1/4] Construction index BM25..."
    python scripts/run_bm25_eval.py
fi

# --- Étape 2 : Entraînement — run principal rank=8 ---
echo "[2/4] Entraînement Mistral-7B LoRA rank=8..."
python scripts/train_mistral_reranker.py \
    --lora_rank 8 \
    --epochs 2 \
    --batch_size 4 \
    --grad_accum 8 \
    --max_train_samples 500000 \
    --seed 42

# --- Étape 3 : Ablation rank=4 ---
echo "[3/4] Ablation LoRA rank=4..."
python scripts/train_mistral_reranker.py \
    --lora_rank 4 \
    --epochs 2 \
    --batch_size 4 \
    --grad_accum 8 \
    --max_train_samples 500000 \
    --seed 42

# --- Étape 4 : Ablation rank=16 ---
echo "[4/4] Ablation LoRA rank=16..."
python scripts/train_mistral_reranker.py \
    --lora_rank 16 \
    --epochs 2 \
    --batch_size 4 \
    --grad_accum 8 \
    --max_train_samples 500000 \
    --seed 42

# --- Évaluation des 3 checkpoints ---
for rank in 4 8 16; do
    echo "Évaluation rank=$rank..."
    python scripts/eval_mistral_reranker.py \
        --adapter_path results/mistral_lora_r${rank}/best_checkpoint \
        --lora_rank $rank
done

# --- Zero-shot baseline (modèle de base sans fine-tuning) ---
echo "Évaluation zero-shot..."
python scripts/eval_mistral_reranker.py --zero_shot

echo "=============================="
echo "Fin : $(date)"
echo "=============================="
