# reranker-research

Listwise LLM reranking for information retrieval, built with DSPy and evaluated
on BEIR. The repository contains the reranker package, optimization scripts,
reference papers and saved experiment outputs.

## Research question

Can a listwise prompt optimizer improve a first-stage BM25 ranking without
fine-tuning the reranker? The optimizers use nDCG@k as the training signal;
MIPROv2 can also add few-shot demonstrations, while GEPA refines the
instruction from textual feedback.

## Exploratory SciFact result

BM25 top-20 candidates, listwise reranking of the top 10 with `glm-5.2`.
The run uses 18 examples: 9 for optimization and 9 for validation. This is a
small diagnostic experiment, not a full BEIR benchmark claim.

| Metric | Baseline | MIPROv2 | GEPA |
|---|---:|---:|---:|
| nDCG@1 | 0.667 | **0.778** | 0.667 |
| nDCG@5 | 0.792 | **0.848** | 0.807 |
| nDCG@10 | 0.832 | **0.883** | 0.844 |
| Recall@10 | 1.000 | 1.000 | 1.000 |
| MRR | 0.778 | **0.847** | 0.794 |

The saved comparisons are in `experiments/results/`. On this small run,
MIPROv2 improves nDCG@10 by 0.051 and GEPA by 0.012. The two optimizers change
different parts of the prompt, so their results should not be read as a
general ranking of the methods.

## Repository layout

```text
experiments/
├── reranker/
│   ├── signatures.py   # DSPy signatures
│   ├── module.py       # ListwiseReranker
│   ├── metrics.py      # nDCG@k, Recall@k, MRR, MAP@k
│   ├── dataset.py      # BEIR loading and first-stage retrieval
│   ├── optimize.py     # MIPROv2 / GEPA
│   └── evaluate.py     # End-to-end evaluation
├── run_experiment.py
├── quick_example.py
└── results/            # Saved JSON/TXT outputs
papers/                 # Reference papers
```

## Reproduce

```bash
cd experiments
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python run_experiment.py --dataset scifact --k 10 --no-optimize
python run_experiment.py --dataset scifact --k 10 --optimizer mipro --auto light
python run_experiment.py --dataset scifact --k 10 --optimizer gepa --auto light
```

Cloud runs require the corresponding provider credentials in `.env` (see
`.env.example`). Local Ollama models can be selected with
`--lm ollama/<model>`.

## Tests

```bash
PYTHONPATH=experiments pytest experiments/tests -q
```

## Supported BEIR datasets

The loader includes SciFact, NFCorpus, FiQA, TREC-COVID, ArguAna and SCIDOCS.
Dataset sizes follow the official BEIR releases; the small run above does not
use the full query sets.

## Citation

If you use this code, please cite the repository using `CITATION.cff`.

## License

MIT.