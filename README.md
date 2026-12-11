# Semantic Uncertainty Estimation for LLM Generation

Research project exploring uncertainty estimation methods for detecting incorrect LLM-generated answers.

## Experimental Setup

- **Model:** Qwen3-8B
- **Dataset:** TriviaQA (1,000 questions: 200 validation, 800 test)
- **Sampling:** 10 responses per question
- **Metrics:** AUROC, AP, AURC
- **Random seed:** 42

## Research Directions

- Comparison of lexical, predictive, semantic, and self-reported uncertainty.
- NLI-based and embedding-based semantic entropy, hard and soft clustering.
- Correlation, complementarity, and ensemble analysis.
- Ablation studies on answer length, generation count, and correctness annotation.

## Key Findings

- Probability-based methods achieve the highest AUROC (~0.852).
- Semantic entropy outperforms lexical entropy under AI-assisted annotation.
- NLI achieves higher semantic equivalence F1, while embeddings achieve higher pair-level AUROC.
- Ensemble methods provide negligible improvement over the strongest individual method.

## Repository Structure

- `notebooks/` — experiments and analysis
- `results/` — experimental results
- `configs/` — experiment configurations
- `data/` — datasets and generated responses (stored locally)

## Environment Setup

```bash
git clone https://github.com/adelelyn/semantic-uncertainty-estimation.git
cd semantic-uncertainty-estimation

conda create -n semantic_uncertainty python=3.12 -y
conda activate semantic_uncertainty

pip install -r requirements.txt
```

Response generation uses MLX and requires Apple Silicon. Semantic similarity experiments use PyTorch.

## Reproducing the Experiments

Start JupyterLab:

```bash
jupyter lab
```

To prepare the dataset:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_data_preparation.ipynb
```

To generate responses, set `MODE = "full"` and `ALLOW_GENERATION = True` in `03_response_generation.ipynb`, then run:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/03_response_generation.ipynb
```

To calculate uncertainty scores:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/04_uncertainty_estimation.ipynb
```

With the required intermediate data and correctness annotations available, reproduce the main evaluation:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/05_correctness_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1
