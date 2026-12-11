# Semantic Uncertainty Estimation for LLM Generation

Research project exploring uncertainty estimation methods for detecting incorrect LLM-generated answers.

## Experimental Setup

- **Model:** Qwen3-8B
- **Dataset:** TriviaQA (1,000 questions)
- **Sampling:** 10 responses per question
- **Metrics:** AUROC, AP, AURC

## Research Directions

- Comparison of lexical, predictive, semantic, and self-reported uncertainty.
- NLI-based and embedding-based semantic entropy, hard and soft clustering.
- Correlation, complementarity, and ensemble analysis.
- Ablation studies on answer length, generation count, and correctness annotation.

## Key Findings

- Probability-based methods achieve the highest AUROC (~0.852).
- Semantic entropy benefits from more accurate correctness annotation.
- NLI achieves higher semantic equivalence F1, while embeddings achieve higher pair-level AUROC.
- Ensemble methods provide negligible improvement over individual probability-based methods.

## Repository Structure

- `notebooks/` — experiments and analysis
- `results/` — experimental results
- `configs/` — experiment configurations
- `data/` — datasets and generated responses (stored locally)

## Installation

```bash
pip install -r requirements.txt
jupyter lab
```

Response generation uses MLX for Apple Silicon. Some notebooks require precomputed data artifacts.

Original notebooks are available in the `archive/pre-refactoring` branch.
