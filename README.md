# Statistics for Data Analysts and AI Engineers

Companion code for **Statistics for Data Analysts and AI Engineers: Probability, Inference, Model Evaluation, Experimentation, LLM Evaluation, and Interview Prep** (AI Engineering Insider, First Edition, December 2026).

Every output printed in the book was produced by running this code. All randomness is seeded, so rerunning a script reproduces the book's numbers.

## Get the book

- **Ebook:** [Statistics for Data Analysts and AI Engineers](https://shop.beacons.ai/aiengineeringinsider/e548f0af-a7b1-4f85-b193-a2292ce147d7)
- **Free preview:** [read the preview (PDF)](https://drive.google.com/file/d/1v21oefamYH82NAc_ITvGhiIFnRrjtK7y/view?usp=sharing)
- **Free for paid subscribers:** paid subscribers to the [AI Engineering Insider Substack](https://aiengineeringinsider.substack.com/subscribe) get the ebook at no extra cost.

24 chapters and 269 pages: Python code with real outputs, 18 figures, 149 references, 100 drill questions with model answers, 42 questions reported from real interviews, 25 probability puzzles, and 10 case studies.

## Quick start

```bash
git clone https://github.com/aiengineeringinsider/statistics-for-ai-engineer
cd statistics-for-ai-engineer
pip install -r code/requirements.txt
cd code
python chapter_01.py
```

Run the scripts from inside `code/`: they import the shared datasets from `code/data.py` and save figures as PDFs to a `figures/` folder next to `code/`, created on first run.

## Datasets

`code/data.py` generates two synthetic datasets:

- `inference_log()`: 10,000 requests to an LLM inference service (two models, three regions, token counts, latency with a retry tail, cost, thumbs-up, and a rating that is missing more often for the small model). Used in Parts I to III.
- Real public data in Chapter 23: the Wisconsin Diagnostic Breast Cancer data (bundled with scikit-learn) and the Mauna Loa CO2 record (bundled with statsmodels).
- `streaming_study()`: an observational study of a streaming-responses feature with both potential outcomes recorded, so causal estimates can be checked against the true effect. Used in Chapter 18.

Other chapters simulate their own data inside the script.

## Chapters

| Ch. | Title | Script | Code blocks |
|---:|---|---|---:|
| 1 | Descriptive Statistics | `code/chapter_01.py` | 11 |
| 2 | Exploratory Data Analysis | `code/chapter_02.py` | 11 |
| 3 | Probability Fundamentals | `code/chapter_03.py` | 9 |
| 4 | Random Variables and Expectation | `code/chapter_04.py` | 8 |
| 5 | Probability Distributions | `code/chapter_05.py` | 10 |
| 6 | Sampling and the Central Limit Theorem | `code/chapter_06.py` | 9 |
| 7 | Estimation and the Testing Framework | `code/chapter_07.py` | 7 |
| 8 | Statistical Tests in Practice | `code/chapter_08.py` | 9 |
| 9 | Correlation and Regression | `code/chapter_09.py` | 11 |
| 10 | Feature Statistics | `code/chapter_10.py` | 8 |
| 11 | Model Evaluation and Comparison | `code/chapter_11.py` | 9 |
| 12 | Learning-Theory Statistics | `code/chapter_12.py` | 5 |
| 13 | Bayesian Methods | `code/chapter_13.py` | 7 |
| 14 | Simulation and Resampling | `code/chapter_14.py` | 6 |
| 15 | Information Theory | `code/chapter_15.py` | 5 |
| 16 | Uncertainty Quantification and Calibration | `code/chapter_16.py` | 8 |
| 17 | Experimentation and A/B Testing | `code/chapter_17.py` | 12 |
| 18 | Causal Inference Essentials | `code/chapter_18.py` | 9 |
| 19 | Time Series and Drift Monitoring | `code/chapter_19.py` | 9 |
| 20 | Statistics for LLM and GenAI Evaluation | `code/chapter_20.py` | 11 |
| 21 | Probability Brainteasers | `code/chapter_21.py` | 4 |
| 22 | Statistics From Scratch in Python | `code/chapter_22.py` | 7 |
| 23 | Case Studies | `code/chapter_23.py` | 7 |
| 24 | Interview Question Bank | `code/chapter_24.py` | 0 |

Chapter 24 (the question bank) has no code.

## About this repository

This repository holds the companion code only. The book itself, *Statistics for Data Analysts and AI Engineers*, is published by AI Engineering Insider; see [Get the book](#get-the-book) above.

## Links

- Ebook: https://shop.beacons.ai/aiengineeringinsider/e548f0af-a7b1-4f85-b193-a2292ce147d7
- Preview: https://drive.google.com/file/d/1v21oefamYH82NAc_ITvGhiIFnRrjtK7y/view?usp=sharing
- Newsletter (paid subscribers get the ebook free): https://aiengineeringinsider.substack.com/subscribe
- All guides: https://beacons.ai/aiengineeringinsider
