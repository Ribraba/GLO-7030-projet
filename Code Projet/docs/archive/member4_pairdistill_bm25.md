# Member 4 - BM25 teacher pairwise distillation

This part implements a practical PairDistill-lite setup:

- teacher: BM25 ranking from the shared baseline
- student: compact dense retriever, default `BAAI/bge-small-en-v1.5`
- signal: pairwise preferences extracted from BM25 top-k rankings
- output: a trained SentenceTransformer model and a standard project run under
  `results/pairdistill_bm25_msmarco_dev/`

The original PairDistill paper distills pairwise relevance signals from stronger
rerankers into dense retrievers. Here, BM25 is used as the teacher because the
team asked for a distillation of the baseline. In the report, describe it as a
BM25-teacher adaptation of PairDistill, not as the exact original setup.

## Server command

From `Code Projet/`:

```bash
pip install -r requirements.txt
python scripts/run_pairdistill_bm25.py \
  --epochs 2 \
  --batch-size 16 \
  --teacher-top-k 100 \
  --top-k 100 \
  --output-dir models/pairdistill_bm25_msmarco \
  --run-dir results/pairdistill_bm25_msmarco_dev
```

The first run may download MS MARCO and build the BM25 index. Both steps can be
long, but the generated files are cached.

If GPU memory is limited, lower `--batch-size` to 8 or 4. If passage encoding is
slow but memory is available, raise `--encode-batch-size`.

## Smoke test command

Use this only to validate the pipeline before a full run:

```bash
python scripts/run_pairdistill_bm25.py \
  --max-corpus 5000 \
  --max-train-queries 100 \
  --max-eval-queries 100 \
  --epochs 1 \
  --teacher-top-k 50 \
  --top-k 50 \
  --output-dir models/pairdistill_bm25_smoke \
  --run-dir results/pairdistill_bm25_smoke
```

The smoke-test metrics are not meaningful because the corpus is truncated.

## Main artifacts

- `models/pairdistill_bm25_msmarco/`: trained student model
- `models/pairdistill_bm25_msmarco/pairdistill_training.json`: training loss
- `results/pairdistill_bm25_msmarco_dev/metrics.json`: final metrics
- `results/pairdistill_bm25_msmarco_dev/results.jsonl`: full ranking output
- `results/pairdistill_bm25_teacher_msmarco_dev.jsonl`: cached BM25 teacher rankings

## Notebook comparison

The comparison notebook can load the final run from:

```python
"PairDistill BM25": "../results/pairdistill_bm25_msmarco_dev"
```
