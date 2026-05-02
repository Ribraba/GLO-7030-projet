import json
import argparse
import os
from src.data.dataset_factory import get_dataset
from src.evaluation.metrics import evaluate_run
from src.evaluation.results_io import save_run
from src.retrieval.hybrid.rrf_retriever import RRFRetriever

def load_json_run(file_path):
    """Charge un fichier run.json."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    parser = argparse.ArgumentParser(description="Évaluation de la fusion RRF (BM25 + Dense)")
    parser.add_argument("--bm25-run", required=True, help="Chemin vers le fichier run.json de BM25")
    parser.add_argument("--dense-run", required=True, help="Chemin vers le fichier run.json du modèle dense")
    args = parser.parse_args()

    # 1. Chargement du dataset pour l'évaluation
    print("Chargement du dataset MS MARCO (dev)...")
    dataset = get_dataset("msmarco", data_dir="data/")
    corpus, queries, qrels = dataset.get_split("dev")

    # 2. Chargement des runs existants
    print("Chargement des résultats de base...")
    bm25_results = load_json_run(args.bm25_run)
    dense_results = load_json_run(args.dense_run)

    # Initialisation de notre Retriever RRF
    rrf_retriever = RRFRetriever()

    # Liste des ablations à évaluer
    ablations = [
        {"name": "bm25_only", "results": bm25_results, "config": {"method": "bm25_baseline"}},
        {"name": "dense_only", "results": dense_results, "config": {"method": "dense_subset10", "note": "ATTENTION: Dense est sur 10% du corpus (non comparable directement au BM25 full)"}},
        {"name": "rrf_k30", "results": rrf_retriever.fuse(bm25_results, dense_results, k=30), "config": {"method": "hybrid_rrf", "k": 30, "note": "Dense sur 10% du corpus"}},
        {"name": "rrf_k60", "results": rrf_retriever.fuse(bm25_results, dense_results, k=60), "config": {"method": "hybrid_rrf", "k": 60, "note": "Dense sur 10% du corpus"}},
        {"name": "rrf_k100", "results": rrf_retriever.fuse(bm25_results, dense_results, k=100), "config": {"method": "hybrid_rrf", "k": 100, "note": "Dense sur 10% du corpus"}}
    ]

    # 3. Évaluation et sauvegarde pour chaque ablation
    ks_to_eval = [10, 50, 100]
    
    for ablation in ablations:
        run_name = ablation["name"]
        print(f"\nÉvaluation de l'ablation : {run_name}")
        
        # Calcul des métriques (MRR, nDCG, Recall, etc.)
        metrics = evaluate_run(qrels, ablation["results"], ks=ks_to_eval)
        print(f"Métriques pour {run_name}: {metrics}")
        
        # Sauvegarde
        run_dir = os.path.join("results", "hybrid", "evaluation", run_name)
        os.makedirs(run_dir, exist_ok=True)
        
        save_run(
            run_dir=run_dir,
            metrics=metrics,
            results=ablation["results"],
            qrels=qrels,
            queries=queries,
            corpus=corpus,
            config=ablation["config"]
        )
        print(f"Sauvegardé dans : {run_dir}")

if __name__ == "__main__":
    main()