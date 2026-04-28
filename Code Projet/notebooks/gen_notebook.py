import json
from pathlib import Path

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# Member 2 - Dense Retrieval\n", "\n", "Baseline evaluation notebook"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import sys\n",
                "from pathlib import Path\n",
                "import torch\n",
                "\n",
                "print('CUDA:', torch.cuda.is_available())"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "def find_root():\n",
                "    for p in [Path.cwd()] + list(Path.cwd().parents):\n",
                "        if (p / 'config.yaml').exists() and (p / 'src').exists():\n",
                "            return p\n",
                "    raise RuntimeError('Project root not found')\n",
                "\n",
                "PROJECT_ROOT = find_root()\n",
                "sys.path.insert(0, str(PROJECT_ROOT))\n",
                "print('Root:', PROJECT_ROOT)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import yaml\n",
                "from src.data.dataset_factory import get_dataset\n",
                "from src.evaluation.metrics import evaluate_run\n",
                "from src.evaluation.results_io import save_run\n",
                "from src.retrieval.dense.dense_retriever import DenseRetriever\n",
                "\n",
                "print('Imports OK')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "with open(PROJECT_ROOT / 'config.yaml') as f:\n",
                "    cfg = yaml.safe_load(f)\n",
                "\n",
                "dataset_name = cfg['dataset']['name']\n",
                "split = cfg['dataset']['split']\n",
                "data_dir = cfg['dataset']['data_dir']\n",
                "top_k = cfg['retrieval']['top_k']\n",
                "\n",
                "print(f'Config loaded: {dataset_name}, {split}')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "dataset = get_dataset(dataset_name, data_dir=str(PROJECT_ROOT / data_dir))\n",
                "corpus, queries, qrels = dataset.get_split(split)\n",
                "queries = {qid: q for qid, q in queries.items() if qid in qrels}\n",
                "\n",
                "print(f'{len(corpus):,} passages, {len(queries):,} queries')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "baseline_model = 'BAAI/bge-large-en-v1.5'\n",
                "cache_path = PROJECT_ROOT / 'data' / dataset_name / f'baseline_{split}.npz'\n",
                "\n",
                "retriever = DenseRetriever(\n",
                "    model_name=baseline_model,\n",
                "    embeddings_cache=str(cache_path),\n",
                ")\n",
                "\n",
                "print('Indexing...')\n",
                "retriever.index(corpus)\n",
                "\n",
                "print('Retrieving...')\n",
                "results = retriever.retrieve(queries, top_k=top_k)\n",
                "\n",
                "print('Evaluating...')\n",
                "metrics = evaluate_run(qrels, results, ks=[10, 50, 100])\n",
                "\n",
                "for k, v in metrics.items():\n",
                "    print(f'  {k}: {v:.4f}')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "run_dir = PROJECT_ROOT / 'results' / f'dense_{dataset_name}_{split}_baseline'\n",
                "\n",
                "save_run(\n",
                "    run_dir=str(run_dir),\n",
                "    metrics=metrics,\n",
                "    results=results,\n",
                "    qrels=qrels,\n",
                "    queries=queries,\n",
                "    corpus=corpus,\n",
                "    config={'model': baseline_model}\n",
                ")\n",
                "\n",
                "print(f'Done: {run_dir}')"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

out = Path(__file__).parent / "03_dense_retrieval.ipynb"
out.write_text(json.dumps(notebook, indent=1))
print(f"Created: {out}")

