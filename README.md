[README.md](https://github.com/user-attachments/files/35747643/README.md)
# IT9002 NLP Individual Project: Banking77 Intent Detection

Sara Jasim Alsubait (202609202), Bahrain Polytechnic, MSc AI.

This project predicts the intent of short online banking messages using the Banking77 dataset (77 intents). It compares classical TF-IDF models, a fine-tuned BERT and a prompted large language model, and uses topic modelling to find business areas without labels. An extra part tests out-of-scope detection on CLINC150, and a Streamlit dashboard shows the final system working on new messages.

## Main results (Banking77 test set, 3,080 messages)

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Majority-class baseline | 0.013 | |
| Naive Bayes (TF-IDF) | 0.846 | |
| Linear SVM (TF-IDF) | 0.887 | |
| Logistic regression (TF-IDF) | 0.893 | 0.894 |
| Qwen2.5-7B, few-shot prompt V3 | 0.699 | 0.689 |
| Fine-tuned bert-base-uncased | 0.933 | 0.934 |

The topic model (NMF, 10 topics) reached a c_v coherence of 0.417. For out-of-scope detection, the energy score reached an AUROC of 0.985 and caught 95% of out-of-scope messages.

## What is in the repository

| File or folder | Contents |
| --- | --- |
| `202609202_Task_1.ipynb` | Task 1: data, preprocessing, classical models, BERT fine-tuning, comparison and error analysis |
| `202609202_Task_2.ipynb` | Task 2: topic modelling with LDA and NMF |
| `202609202_LLM.ipynb` | Task 1 solved by prompting Qwen2.5-7B-Instruct through Ollama |
| `202609202_Part_F.ipynb` | Out-of-scope detection on CLINC150 and latency tests |
| `app/` | Streamlit dashboard |
| `data/` | Banking77 and CLINC150 files and the train/validation split used |
| `models/` | Saved classical models (Naive Bayes, linear SVM, logistic regression) and the Task 2 topic model |
| `results/` | Result tables saved by the notebooks |
| `figures/` | Figures used in the report |

All notebooks are saved with their outputs, so the results can be read without running anything.

## The fine-tuned BERT model

The BERT weights file is about 420 MB, which is larger than GitHub allows, so it is not stored here. Running Section 13 of the Task 1 notebook recreates it in about four minutes on a Colab T4 GPU.

<!-- If you upload the model to Google Drive, replace this line with: The trained model can also be downloaded here: LINK -->

## Running the notebooks

The notebooks were run on Google Colab with a Tesla T4 GPU. Open a notebook in Colab, choose Runtime, then Change runtime type, then T4 GPU, and run the cells from top to bottom. Random seeds are fixed at 42 so the results can be repeated.

## Running the dashboard

The dashboard needs the fine-tuned BERT model in `models/bert_finetuned`. The full steps are in Appendix E of the report. In short:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

Then open the address Streamlit prints, usually http://localhost:8501.

## Data sources

Banking77 (Casanueva et al., 2020) and CLINC150 (Larson et al., 2019) are public datasets. They are included here for reproducibility and credited to their authors.
