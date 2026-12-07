# Semantic Uncertainty Estimation for LLM Generation

## Project Overview

This research project investigates uncertainty estimation methods for large language model generation. The main objective is to compare existing approaches and evaluate their ability to detect incorrect LLM-generated answers.

## Experimental Setup

- **LLM:** Qwen3-8B (BF16)
- **Dataset:** TriviaQA
- **Task:** Closed-book Question Answering
- **Pilot dataset:** 100 questions
- **Planned experimental dataset:** 1,000 questions
- **Sampled responses per question:** 10
- **Frameworks:** MLX, PyTorch, Hugging Face Transformers

## Uncertainty Estimation Methods

### Lexical-based Methods

- Jaccard Distance
- ROUGE-L Distance
- Lexical Entropy
- Unique Answer Uncertainty

### Verbalized Confidence

- Self-reported Confidence
- Self-reported Uncertainty

### Probability-based Methods

- Sequence Negative Log-Likelihood
- Mean Token Negative Log-Likelihood
- Predictive Entropy
- Length-normalized Predictive Entropy

### Semantic-based Methods

- Discrete Semantic Entropy
- Maximum Cluster Uncertainty
- Probability-weighted Semantic Entropy

Semantic clustering is performed using bidirectional entailment with DeBERTa.

## Evaluation Metrics

- Exact Match
- Token F1
- AUROC
- Average Precision
- Expected Calibration Error
- Brier Score
- AURC (planned)

## Project Structure

| Directory | Description |
|---|---|
| `notebooks/` | Experimental Jupyter notebooks |
| `data/` | Local datasets and generated responses |
| `configs/` | Experimental configurations |
| `results/` | Evaluation metrics and experimental results |
| `src/` | Reusable implementation components |

## Current Status

The pilot experiment on 100 TriviaQA questions has been completed. Lexical, probability-based, verbalized, and semantic uncertainty estimation methods have been implemented.

Further work includes comprehensive evaluation, semantic clustering analysis, method combination, and experiments on the full dataset.

## References

- Kuhn et al. (2023). Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation.
- Farquhar et al. (2024). Detecting hallucinations in large language models using semantic entropy.