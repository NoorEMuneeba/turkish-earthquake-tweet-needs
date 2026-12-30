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
* **English pre-training did not help** (−0.96 points; the success rule required ≥ +2 points). It speeds up early learning, but both models converge to the same level.
* Most errors are Rescue vs Irrelevant confusions, and errors are 2.6× more frequent on tweets with partial annotator agreement (label noise).

![Validation curves](figures/final_val_curves.png)

## Pipeline
![Pipeline](figures/fig3_pipeline.png)

* **Data:** Deprem Yapay Zeka intent dataset v1.3 (8,112 Turkish tweets → 8,108 after de-duplication), near-duplicate groups kept in one split, personal data masked, grouped iterative stratification 70/15/15 (5,705 / 1,205 / 1,198).
* **B0:** XLM-RoBERTa-base (278.1 M parameters) fine-tuned on Turkish; weighted BCE, AdamW 5e-5, ≤ 10 epochs, per-class thresholds tuned on validation.
* **E1:** same model, 2 epochs on 20,000 English HumAID tweets first, then identical Turkish fine-tuning.
* Seeds 13, 42, 2026; every choice made on validation; test evaluated once per frozen run.

## Repository
| Folder | Contents |
|---|---|
| `notebook/` | Final Colab notebook with executed outputs (example tweet texts removed in this public copy) |
| `src/` | The same pipeline as a Python script |
| `configs/` | Label configuration, selected training configuration, environment (versions, GPU) |
| `data/` | Split manifest (row ID → train/val/test) and HumAID subset manifest; raw tweets are not included |
| `results/` | Metrics, thresholds and training histories per run; comparison and per-class tables |
| `figures/` | Figures used in the paper and slides |
| `logs/` | TensorBoard logs |
| `docs/` | Project paper, presentation slides and poster |

## Run it
Open `notebook/NLP_Project_Final.ipynb` in Google Colab → select a GPU runtime → **Run all**. Both datasets (`deprem-private/intent_train_v13_anonymized`, `QCRI/HumAID-event-type`) and `xlm-roberta-base` are downloaded from Hugging Face. About 2.5 hours on a T4 GPU. The selected checkpoint is `B0_lr5e-05_s42.pt` (1.11 GB).

## Data and ethics
The Turkish dataset card states no licence and the tweets contain personal information, so raw tweets are not redistributed; HumAID is licensed CC BY-NC-SA 4.0. The model is intended only as a decision-support filter for human coordinators.

## References
F. Alam et al., HumAID, ICWSM 2021 · A. Conneau et al., XLM-R, ACL 2020 · C. Toraman et al., Tweets under the rubble, 2023 · Y. Pruksachatkun et al., Intermediate-task transfer learning, ACL 2020 · Deprem Yapay Zeka dataset, Hugging Face.
