# ⚡ Membre 2 - Quick Start Guide

## What You Need to Do

You need to **fine-tune BGE-large-en-v1.5** as a dense bi-encoder for information retrieval on MS MARCO.

---

## 📐 Structure actuelle de la tâche Membre 2

### Architecture globale

```
TÂCHE MEMBRE 2: Dense Retrieval (Recherche dense)
═════════════════════════════════════════════════════════════

1. DONNÉES
   ├── Corpus: 8.8 million passages MS MARCO
   ├── Requêtes: ~7,000 questions
   └── Qrels: Labels de pertinence (qui répond à qui)

2. MODÈLE
   ├── Base: BGE-large-en-v1.5 (pré-entraîné)
   │   └── Déjà bon: MRR@10 ≈ 0.39
   └── Objectif: Fine-tune sur MS MARCO
       └── Pour améliorer: MRR@10 ≈ 0.42-0.45+

3. PIPELINE
   ├── Encodage
   │   ├── Query: "How to make pasta?" → Vector [0.23, -0.15, ..., 0.42]
   │   └── Passages: 8.8M texts → 8.8M vectors
   │
   ├── Similarité
   │   ├── Cosine similarity entre query vector et passage vectors
   │   └── Top-100 passages les plus similaires
   │
   └── Évaluation
       ├── MRR@10: Reciprocal rank du premier bon passage
       ├── Recall@k: Fraction de passages pertinents trouvés
       └── nDCG@10: Qualité du ranking

4. WORKFLOW
   ├── Phase 1: Test baseline
   │   └── Évaluer BGE pré-entraîné sur dev split
   │       → Résultat attendu: MRR@10 ≈ 0.39
   │
   ├── Phase 2: Fine-tuning
   │   └── Entraîner le modèle avec contrastive learning
   │       → Requête + passage pertinent = proche
   │       → Requête + passages non-pertinents = loin
   │
   └── Phase 3: Évaluation & Comparaison
       ├── Évaluer modèle fine-tuné
       ├── Comparer baseline vs fine-tuné
       └── Intégrer résultats au notebook d'équipe
```

### Structure des fichiers

```
Code Projet/
│
├── 📁 src/retrieval/dense/          ← TA TÂCHE
│   ├── dense_retriever.py           ✅ Déjà créé
│   │   ├── __init__()               Initialiser le modèle
│   │   ├── index()                  Encoder corpus
│   │   ├── retrieve()               Chercher top-k
│   │   └── load/save_index()        Cache embeddings
│   │
│   └── __init__.py
│
├── 📁 scripts/
│   ├── run_dense_eval.py            ✅ Déjà créé
│   │   └── Évaluer un modèle dense
│   │
│   ├── train_dense_retriever.py     ✅ Déjà créé
│   │   └── Fine-tuner BGE sur MS MARCO
│   │
│   └── run_bm25_eval.py             (Référence pour BM25)
│
├── 📁 data/msmarco/                 (Données partagées)
│   ├── corpus.jsonl                 8.8M passages
│   ├── queries.jsonl                Requêtes
│   └── qrels/dev.tsv                Labels pertinence
│
├── 📁 output/                       (À créer)
│   └── bge_finetuned/               Ton modèle fine-tuné
│
└── 📁 results/                      (Auto-généré)
    └── dense_msmarco_dev/           Résultats éval
        ├── results.json             Rankings
        ├── metrics.json             MRR@10, Recall, nDCG
        └── config.json              Config expérience
```

### Comment ça s'imbrique ensemble

```
┌─────────────────────────────────────────────────────┐
│ INPUT: Query "How to make pasta?"                   │
└─────────────────┬──────────────────────────────────┘
                  │
                  ├─→ [DenseRetriever]
                  │   ├─ Encode query
                  │   ├─ Load cached corpus embeddings
                  │   └─ Compute cosine similarity
                  │
                  └─→ Top-k Rankings
                      ├─ Passage A (Score: 0.95)
                      ├─ Passage B (Score: 0.88)
                      └─ Passage C (Score: 0.85)
                          │
                          └─→ [evaluate_run]
                              ├─ Compare to qrels
                              ├─ Calculate MRR@10
                              ├─ Calculate Recall@100
                              └─ Calculate nDCG@10
                                  │
                                  └─→ Results JSON
                                      {
                                        "MRR@10": 0.39,
                                        "Recall@100": 0.90,
                                        "nDCG@10": 0.42
                                      }
```

### Ce que tu dois faire (en résumé)

```
ÉTAPE 1: Comprendre
├─ Lire ce fichier (vous êtes ici!)
└─ Lire MEMBER_2_README.md pour détails

ÉTAPE 2: Test baseline
├─ pip install -r requirements.txt
└─ python scripts/run_dense_eval.py
    └─ Résultat: MRR@10 ≈ 0.39

ÉTAPE 3: Fine-tuning
├─ python scripts/train_dense_retriever.py --num-epochs 3
    └─ Le modèle apprend à mieux matcher queries & passages

ÉTAPE 4: Évaluation
├─ python scripts/run_dense_eval.py --model-path output/bge_finetuned
    └─ Résultat attendu: MRR@10 ≈ 0.42+

ÉTAPE 5: Intégration & Documentation
├─ Ajouter résultats à 02_results_comparison.ipynb
└─ Documenter ton approche et tes trouvailles
```

---

## 5 Minute Setup

### 1. Install dependencies
```bash
cd "Code Projet"
pip install -r requirements.txt
```

### 2. Test baseline model
```bash
python scripts/run_dense_eval.py
```
⏱️ Takes ~15-30 min (GPU) or 1-2 hours (CPU)  
📊 You'll see metrics like MRR@10, Recall@100, nDCG@10

### 3. Fine-tune the model
```bash
python scripts/train_dense_retriever.py \
    --num-epochs 3 \
    --batch-size 32 \
    --output-dir output/bge_finetuned
```
⏱️ Takes ~30 min to 2 hours depending on GPU and batch size

### 4. Evaluate your fine-tuned model
```bash
python scripts/run_dense_eval.py \
    --model-path output/bge_finetuned \
    --rebuild-embeddings
```

### 5. Compare results
Your results are automatically saved in `results/dense_msmarco_dev/`  
Add to notebook `02_results_comparison.ipynb` to compare with BM25 and other systems.

## Files Created for You

| File | Purpose |
|------|---------|
| `src/retrieval/dense/dense_retriever.py` | Main dense retriever implementation |
| `scripts/run_dense_eval.py` | Evaluate any dense model |
| `scripts/train_dense_retriever.py` | Fine-tune BGE |
| `MEMBER_2_README.md` | Detailed documentation |

## Key Concepts

- **Dense Retrieval**: Uses neural embeddings (vectors) instead of keywords
- **Bi-encoder**: Separately encodes queries and passages, then compares similarity
- **BGE-large**: Best open-source model for retrieval (~1.3B params)
- **Contrastive Learning**: Training learns to make relevant passages close to queries

## Expected Performance

| Model | MRR@10 | Recall@100 |
|-------|--------|-----------|
| BM25 (baseline) | ~0.20 | ~0.85 |
| BGE pretrained | ~0.38-0.40 | ~0.90+ |
| BGE fine-tuned | ~0.40-0.45+ | ~0.90+ |

## Python API (if you need to use it directly)

```python
from src.retrieval.dense.dense_retriever import DenseRetriever
from src.data.dataset_factory import get_dataset
from src.evaluation.metrics import evaluate_run

# Load data
dataset = get_dataset("msmarco", data_dir="data/")
corpus, queries, qrels = dataset.get_split("dev")

# Create and use retriever
retriever = DenseRetriever(model_name="BAAI/bge-large-en-v1.5")
retriever.index(corpus)
results = retriever.retrieve(queries, top_k=100)

# Evaluate
metrics = evaluate_run(qrels, results)
print(metrics)  # {"MRR@10": 0.39, "Recall@10": 0.45, ...}
```

## Tips

✅ **Use GPU** if available (auto-detected)  
✅ **Cache embeddings** - they're saved to disk automatically  
✅ **Start with defaults** then tune hyperparameters  
✅ **Try different epochs** (1, 3, 5) to see impact  

❌ Don't worry about code structure - everything's already set up  
❌ Don't modify `src/data/` or `src/evaluation/` - they're shared  
❌ Don't upload huge model files - just save metrics  

## Common Commands

```bash
# Rebuild embeddings if cached version is wrong
python scripts/run_dense_eval.py --rebuild-embeddings

# Use a custom split
python scripts/run_dense_eval.py --split dev

# Train with different hyperparameters
python scripts/train_dense_retriever.py --batch-size 64 --learning-rate 5e-5

# Evaluate your model
python scripts/run_dense_eval.py --model-path output/my_model

# Help for any script
python scripts/run_dense_eval.py --help
```

## Questions?

1. **"Where are my results?"** → `results/dense_msmarco_dev/`
2. **"How do I know it's working?"** → Check the metrics output from the script
3. **"Is it slow?"** → Yes on CPU, but fast on GPU. Be patient!
4. **"Can I use a different model?"** → Yes! Use `--model` or `--model-path`

---

That's it! You're ready to go. Start with step 1-2 and follow from there. Good luck! 🚀


