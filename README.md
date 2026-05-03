# GLO-7030 Projet

Projet de recherche de passages sur MS MARCO combinant plusieurs familles de modèles dans un pipeline commun :
- BM25 comme baseline lexicale
- bi-encodeurs denses BGE
- distillation par paires de type PairDistill-lite
- reranking par cross-encodeur
- reranking LLM avec Mistral-7B + QLoRA
- fusion hybride par Reciprocal Rank Fusion

## Structure

- `Code Projet/`
  - `src/` : implémentations des retrievers, rerankers, datasets et métriques
  - `scripts/` : points d'entrée d'entraînement et d'évaluation
  - `notebooks/` : analyses, figures et comparaisons
  - `results/` : sorties d'expériences, figures et artefacts d'évaluation
  - `docs/` : rapport LaTeX et PDF final
  - `data/` : données locales et index
  - `models/` : modèles locaux si présents
  - `logs/` : logs Slurm et traces d'exécution
- `Énoncé de projet et doc de proposition/` : énoncé, proposition et archives associées

## Rapport

- Source LaTeX principale :
  `Code Projet/docs/Rapport_Projet_Équipe_15_Ilan_Milhem_Mohamed_Doumbia_Ibrahim_Rabah_Hadj-Arab_Mohamed_Kassoul_Yasser_Al_Yahiaoui.tex`
- PDF compilé :
  `Code Projet/docs/Rapport_Projet_Équipe_15_Ilan_Milhem_Mohamed_Doumbia_Ibrahim_Rabah_Hadj-Arab_Mohamed_Kassoul_Yasser_Al_Yahiaoui.pdf`

## Installation

Pré-requis recommandés :
- Python 3.10+
- un environnement virtuel
- LaTeX avec `pdflatex`

Installation Python :

```bash
cd "Code Projet"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configuration :

```bash
cd "Code Projet"
cp .env.example .env
```

Renseigner ensuite les variables nécessaires dans `.env`, notamment le token Hugging Face si requis.

## Exécution

Exemples de scripts disponibles dans `Code Projet/scripts/` :
- `run_bm25_eval.py`
- `run_dense_eval.py`
- `run_pairdistill_bm25.py`
- `run_rrf_eval.py`
- `train_cross_encoder.py`

Les notebooks de `Code Projet/notebooks/` servent à :
- explorer les données
- générer les figures du rapport
- agréger et comparer les métriques

## Notes

- Le projet a été développé sous contraintes de calcul réelles, avec plusieurs expériences menées sur sous-corpus ou protocoles distincts. Le rapport explique explicitement quelles comparaisons sont directes et lesquelles ne le sont pas.
- Certains résultats lourds ou checkpoints peuvent nécessiter un environnement GPU et des dépendances supplémentaires selon l'expérience relancée.
