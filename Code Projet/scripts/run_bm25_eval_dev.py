"""
Script d'évaluation BM25 optimisé avec support pour corpus réduit.
Parfait pour développement/testing rapide.

Usage :
    python scripts/run_bm25_eval_dev.py --corpus-limit 200000
    python scripts/run_bm25_eval_dev.py --corpus-limit 500000 --rebuild-index
"""
import argparse
import sys
from pathlib import Path

import yaml

# Ajoute la racine du projet au PYTHONPATH pour pouvoir importer src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset_factory import get_dataset
from src.evaluation.metrics import evaluate_run
from src.evaluation.results_io import save_run
from src.retrieval.bm25.bm25_retriever import BM25Retriever


def parse_args() -> argparse.Namespace:
    """Analyse les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Évaluation BM25 avec corpus réduit")
    parser.add_argument("--config", default="config.yaml", help="Chemin vers config.yaml")
    parser.add_argument("--split", default=None, help="Split à évaluer (ex: dev)")
    parser.add_argument(
        "--corpus-limit",
        type=int,
        default=None,
        help="Limiter le corpus à N passages (ex: 200000 pour dev rapide). None = corpus complet"
    )
    parser.add_argument("--rebuild-index", action="store_true", help="Force la reconstruction de l'index")
    return parser.parse_args()


def main() -> None:
    """Point d'entrée principal du script d'évaluation."""
    args = parse_args()

    # --- Chargement de la configuration ---
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    dataset_name = cfg["dataset"]["name"]
    split = args.split or cfg["dataset"]["split"]
    data_dir = cfg["dataset"]["data_dir"]
    top_k = cfg["retrieval"]["top_k"]
    index_path = cfg["bm25"]["index_path"]

    # Modifier le chemin de l'index si corpus limité
    if args.corpus_limit:
        base_path = Path(index_path)
        index_path = str(
            base_path.parent / f"{base_path.stem}_limit{args.corpus_limit}{base_path.suffix}"
        )

    # Si reconstruction forcée, supprime l'index existant
    if args.rebuild_index and Path(index_path).exists():
        Path(index_path).unlink()
        print(f"✓ Index existant supprimé — reconstruction forcée.")

    corpus_info = f" (limité à {args.corpus_limit:,})" if args.corpus_limit else ""
    print(f"=== Évaluation BM25 | Dataset: {dataset_name} | Split: {split}{corpus_info} ===")

    # --- Chargement des données ---
    dataset = get_dataset(dataset_name, data_dir=data_dir)
    corpus, queries, qrels = dataset.get_split(split)

    # Limiter le corpus si demandé
    if args.corpus_limit:
        corpus = {k: v for i, (k, v) in enumerate(corpus.items()) if i < args.corpus_limit}
        print(f"✓ Corpus limité à {len(corpus):,} passages")

    # Filtre les requêtes pour ne garder que celles présentes dans les qrels
    queries = {qid: q for qid, q in queries.items() if qid in qrels}
    print(f"Corpus : {len(corpus):,} passages | Requêtes : {len(queries):,} | Qrels : {len(qrels):,}")

    # --- Indexation ---
    retriever = BM25Retriever(index_path=index_path)
    retriever.index(corpus)

    # --- Recherche ---
    print("🔍 Recherche...")
    results = retriever.retrieve(queries, top_k=top_k)

    # --- Évaluation ---
    print("📊 Évaluation des métriques...")
    metrics = evaluate_run(qrels, results, ks=[10, 50, 100])
    print("\n=== Résultats ===")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    # --- Sauvegarde des artefacts ---
    suffix = f"_limit{args.corpus_limit}" if args.corpus_limit else ""
    run_dir = f"results/bm25_{dataset_name}_{split}{suffix}"
    run_config = {
        "dataset": dataset_name,
        "split": split,
        "top_k": top_k,
        "index_path": index_path,
        "n_queries": len(queries),
        "n_corpus": len(corpus),
        "corpus_limit": args.corpus_limit,
    }
    save_run(
        run_dir=run_dir,
        metrics=metrics,
        results=results,
        qrels=qrels,
        queries=queries,
        corpus=corpus,
        config=run_config,
    )
    print(f"\n✅ Run complet. Résultats dans : {run_dir}/")


if __name__ == "__main__":
    main()

