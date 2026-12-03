# Cross-Model Mining of Structural and Stylistic Signatures in Human vs AI Code

DSAI4102 Applied Data Mining, Fall 2026, University of Doha for Science and Technology.
Instructor: Dr. Moshiur Farazi.

Team: Safura Kasu, Talal Latreche, Aleena Siddiqi, Nuzra Fatima.

## About

Human, ChatGPT, DeepSeek and Qwen solutions to the same Python tasks are compared to find which structural
and stylistic signatures are shared by all three models, which belong to one model and which are mainly human.
This is a pattern-discovery study, not an AI-code detector.

## Data

[OSS-forge/HumanVsAICode](https://huggingface.co/datasets/OSS-forge/HumanVsAICode) (Python file only).
The notebook downloads it; it is not stored in this repository.

## Contents

| Path | What it is |
|---|---|
| `DSAI_4102_HumanVsAI_Code_final.ipynb` | Full analysis, with the optional prototype as the last section |
| `src/feature_engineering.py` | The 15-feature extractor (also written by the notebook) |
| `prototype/engine.py` | Rules of the optional review assistant (also written by the notebook) |
| `data/` | Result tables written by the notebook |
| `requirements.txt` | Python packages |

## Running it

The notebook was run in Google Colab. Open it and run the cells from top to bottom. A full run takes a long
time, mainly in feature extraction. Outside Colab:

```
pip install -r requirements.txt
jupyter notebook DSAI_4102_HumanVsAI_Code_final.ipynb
```

Large intermediate files, such as `data/processed_features.csv`, are not included. Running the notebook recreates them.
The tasks are split 70/30 into discovery and holdout with seed 42.

## Prototype

The last section builds a small Gradio app that shows a structural profile of pasted Python code and questions
worth reviewing. It uses fixed rules only, has not been evaluated with users and makes no authorship or quality claims.
