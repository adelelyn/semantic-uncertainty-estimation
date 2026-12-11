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
- `data/` — datasets, generated responses, and intermediate artifacts (stored locally)

## Environment Setup

```bash
git clone https://github.com/adelelyn/semantic-uncertainty-estimation.git
cd semantic-uncertainty-estimation

conda create -n semantic_uncertainty python=3.12 -y
conda activate semantic_uncertainty

pip install -r requirements.txt
```

Response generation uses MLX for Apple Silicon. Semantic similarity experiments use PyTorch.

## Data Availability

All data and intermediate artifacts used in the experiments are available on [Yandex Disk](https://disk.360.yandex.ru/d/7CLP3JObX44MPQ).

Download the required files and place them in the corresponding project directories, preserving the original folder structure.

Raw datasets and generated data are stored separately from the GitHub repository.

## Reproducing the Experiments

Start JupyterLab:

```bash
jupyter lab
```

### Comparison of Uncertainty Estimation Methods

To generate responses from scratch, run data preparation:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_data_preparation.ipynb
```

Set `MODE = "full"` and `ALLOW_GENERATION = True` in `03_response_generation.ipynb`.

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/03_response_generation.ipynb
```

Alternatively, download the precomputed generations from the provided data storage and keep `ALLOW_GENERATION = False`.

To reproduce the main results using the required data artifacts, run:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/04_uncertainty_estimation.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_correctness_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/07_final_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/08_ablation_study.ipynb
```

### Comparison of Semantic Clustering Approaches

Before running the semantic clustering experiments, generate responses using Qwen3-8B as described in the previous section, or download the precomputed `.jsonl` files from Yandex Disk.

Run the semantic entropy comparison and visualization notebooks.

### Correlation and Ensemble Analysis

Run the correlation, complementarity, and ensemble notebooks using the uncertainty scores obtained in the first experiment or downloaded from Yandex Disk.

## Reproducibility

Experimental results are available in `results/`. The original experimental pipeline is preserved in the `archive/pre-refactoring` branch.
