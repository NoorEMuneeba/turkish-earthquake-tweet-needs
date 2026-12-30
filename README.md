# Humanitarian Needs in Turkish Earthquake Tweets: Does English Crisis Data Help?

**Cross-lingual transfer from English crisis data for multi-label classification of humanitarian needs in Turkish earthquake tweets**
Noor E Muneeba · M.Sc. Computer Engineering, Istanbul Arel University · YCEN106 Natural Language Processing, Fall 2026

After the February 2023 Kahramanmaraş earthquakes, thousands of Turkish tweets asked for rescue, shelter, heating, food and medical help. This project classifies each tweet into **12 humanitarian-need labels** (multi-label) and tests whether an intermediate fine-tuning stage on **English crisis tweets (HumAID)** improves **XLM-RoBERTa-base** compared with Turkish-only fine-tuning, under the same split, training budget and seeds.

## Main result
| Model | Test macro-F1 (3 seeds) | Test micro-F1 |
|---|---|---|
| TF-IDF + logistic regression | 0.749 | 0.842 |
| BiGRU + attention (from scratch) | 0.715 ± 0.007 | 0.824 ± 0.003 |
| **B0: XLM-R, Turkish only** | **0.807 ± 0.010** | 0.874 ± 0.009 |
| E1: XLM-R, HumAID → Turkish | 0.798 ± 0.012 | 0.873 ± 0.008 |

* Pretraining matters: +5.8 points over TF-IDF and +9.3 over a BiGRU.
* **English pre-training did not help** (−0.96 points; the success rule fixed in advance required ≥ +2 points). It speeds up early learning (validation macro-F1 after epoch 1: 0.55 vs 0.46), but both models converge to about 0.80.
* Most errors are Rescue vs Irrelevant confusions, and errors are 2.6× more frequent on tweets with partial annotator agreement, which points to label noise.

## Method
* **Data:** Deprem Yapay Zeka intent dataset v1.3 (8,112 Turkish tweets → 8,108 after de-duplication). Near-duplicate groups (character TF-IDF, cosine ≥ 0.90) are kept in one split, personal data are masked, and whole groups are split 70/15/15 with iterative multi-label stratification (5,705 / 1,205 / 1,198 tweets).
* **B0 (baseline):** XLM-RoBERTa-base (278.1 M parameters) fine-tuned on Turkish only; class-weighted BCE, AdamW 5e-5, batch 16, ≤ 10 epochs with patience 3, fp16, per-class thresholds tuned on validation.
* **E1 (candidate):** the same model trained for 2 epochs on 20,000 English HumAID tweets first (10-way softmax head, then discarded), followed by exactly the same Turkish fine-tuning.
* **References:** TF-IDF character 2–5-grams + one-vs-rest logistic regression; 2-layer BiGRU with additive attention trained from scratch.
* Seeds 13, 42, 2026. Every choice is made on validation data; the test set is evaluated once per frozen run.

## Repository
| Path | Contents |
|---|---|
| `notebook/NLP_Project_Final.ipynb` | Final Colab notebook: data access, cleaning, split, EDA, training, evaluation, error analysis and inference (public copy with key outputs; example tweet texts removed for privacy) |
| `src/nlp_project_pipeline.py` | The same pipeline as a Python script |
| `configs/` | Label configuration, selected training configuration, environment (library versions, GPU) |
| `results/` | Main comparison, per-seed, per-class, error and resource tables |
| `requirements.txt` | Library versions used for the final run |

## Run it
Open the notebook in Google Colab → Runtime → Change runtime type → GPU → **Run all**. Both datasets (`deprem-private/intent_train_v13_anonymized`, `QCRI/HumAID-event-type`) and `xlm-roberta-base` are downloaded from Hugging Face. About 2.5 hours on a T4 GPU (one Turkish epoch ≈ 70 s; peak GPU memory 5.6 GB). The selected checkpoint is `B0_lr5e-05_s42.pt` (1.11 GB). CPU inference: median 345 ms per tweet.

## Data and ethics
The Turkish dataset card states no licence and the tweets contain personal information, so raw tweets are not redistributed; HumAID is licensed CC BY-NC-SA 4.0. The model is intended only as a decision-support filter for human coordinators, not for automatic decisions about who receives help.

## References
* F. Alam, U. Qazi, M. Imran and F. Ofli, “HumAID: Human-annotated disaster incidents data from Twitter,” ICWSM, 2021.
* A. Conneau et al., “Unsupervised cross-lingual representation learning at scale,” ACL, 2020.
* C. Toraman et al., “Tweets under the rubble,” arXiv:2302.13403, 2023.
* Y. Pruksachatkun et al., “Intermediate-task transfer learning with pretrained language models,” ACL, 2020.
* Deprem Yapay Zeka, intent_train_v13_anonymized dataset, Hugging Face.
