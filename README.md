# 💧 GlucoGuide

**AI-based diabetes stage prediction with explainable results and a nutrition assistant.**
*Predict. Explain. Prevent.*

Graduation project, DIGILIANS (Applied AI & Data Analytics track), supervised by Dr. Kamel El-Hadad.

![GlucoGuide pipeline](assets/pipeline.png)

| 🧪 Patient records | 🎯 Classes | 🏆 Deployed model | 📈 Accuracy | 📊 ROC-AUC |
|:---:|:---:|:---:|:---:|:---:|
| **100,000** | **5 stages** | **XGBoost** | **91.6%** | **0.951** |

> **Decision-support tool, not a medical diagnosis.** See [Limitations](#️-limitations).

---

## 📌 The Problem

According to the [IDF Diabetes Atlas (11th edition)](https://diabetesatlas.org/), **589 million adults** lived with diabetes in 2024, projected to reach **853 million by 2050**, and about **43%** of them are undiagnosed.

Most prediction projects stop at a score. We wanted a system that also **explains** its prediction, answers **nutrition questions** from a trusted source, and can be **used through a web interface**.

## 🧠 What We Built

![Web interface](assets/web-interface.jpg)

| Component | What it does |
|---|---|
| **Stage classifier** | Predicts one of 5 outcomes: No Diabetes, Pre-Diabetes, Type 1, Type 2, Gestational |
| **Explainability (SHAP)** | Shows which features pushed a patient's prediction up or down |
| **RAG nutrition assistant** | Answers diet questions using a clinical nutrition textbook, with source chunks |
| **OCR** | Extracts lab values from uploaded medical reports to reduce manual entry |
| **Web app** | Patient and Doctor portals, risk result with confidence, chat assistant |

## 🔬 How We Did It

1. **Data:** Kaggle healthcare dataset, 100,000 records, 31 features, no missing values.
2. **Leakage control:** `diagnosed_diabetes` and `diabetes_risk_score` were excluded, since the diagnosis label maps almost perfectly to the stage.
3. **Preprocessing:** StandardScaler + OneHotEncoder, stratified **80/15/5** train/validation/test split.
4. **Imbalance study:** Original vs Random Oversampling vs SMOTE vs SMOTEENN. The original data performed best (accuracy 0.9169, ROC-AUC 0.9510), so no resampling was used.
5. **Modeling:** SVM, Random Forest, XGBoost, LightGBM and MLP, all tracked in **MLflow**.
6. **Feature experiments:** four clinical ratios (BMI/WHR, cholesterol/HDL, TyG index, sleep/screen) did **not** improve results and were dropped. Mutual Information removed 9 low-information features and added one glucose ratio. PCA (32 to 3 components, 95.57% variance) lowered accuracy to about 82% and was not used.
7. **Deep learning:** a regularized Keras network (64-32-16, BatchNorm, Dropout, L2) matched XGBoost but trained about 186× slower.
8. **Final model:** XGBoost, using 12 clinical and demographic inputs: age, gender, height, weight, HbA1c, fasting and postprandial glucose, total cholesterol, systolic BP, family history, physical activity, insulin.

## 📊 Results

![Model comparison](assets/results.png)

Baseline models on the validation set (15,000 patients):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| SVM | 86.93% | 87.40% | 86.93% | 86.95% | 93.88% |
| MLP | 90.47% | 91.23% | 90.47% | 90.42% | 94.42% |
| Random Forest | 91.63% | 92.59% | 91.63% | 91.52% | 94.86% |
| **XGBoost** | **91.63%** | **92.58%** | **91.63%** | **91.54%** | **95.12%** |
| LightGBM | 91.70% | 92.62% | 91.70% | 91.60% | 95.14% |
| Keras NN (after feature engineering) | 91.51% | 92.39% | 91.51% | 91.42% | 95.11% |

The top ensemble models are within 0.1 percentage points of each other. **XGBoost was chosen for deployment** because it is just as accurate, trains in about 2.5 s (vs 462 s for the neural network), predicts faster, and works natively with SHAP.

### 🔎 Explainability

In the EDA, **HbA1c** (r = 0.68) and postprandial glucose (r = 0.63) are the features most correlated with the diabetes stage, and in the SHAP example in the notebook HbA1c is also the strongest factor behind the prediction. Every prediction comes with the top factors that pushed it up or down.

### 🥗 RAG Nutrition Assistant

`Textbook (271 pages) → 312 chunks → TF-IDF + BM25 + embeddings (all-MiniLM-L6-v2) → top-20 retrieval → cross-encoder reranking → context → local LLM (llama3.2 via Ollama) → answer with sources`

- Source: *Nutritional Management of Diabetes Mellitus* (Frost, 2003).
- Best retrieval setting used roughly equal weights for the three retrievers (Recall@20 = 1.00 on our small evaluation set).

## ⚠️ Limitations

- **Rare classes are not detected.** Gestational (278 records) and Type 1 (122 records) have precision and recall of 0 on the validation set. Overall accuracy is driven by the three large classes, and macro F1 is about 0.55.
- The dataset is a public Kaggle dataset, so results are not clinical validation.
- The RAG evaluation set is small, and local LLM generation took about 2 minutes in a sample run.
- Not intended to replace a doctor.

## 🔭 Future Work

Detect rare classes (class weights, more data) · CGM and EHR integration · longitudinal monitoring · larger RAG knowledge base · OCR for more lab formats · model recalibration · clinical alerts

## 🔗 Live Demos

- 🌐 [Website](https://gluco-guide-lac.vercel.app/)
- 📊 [Streamlit dashboard](https://diabetic-dashboard-mluddkxkxgwjjkkzddbcxe.streamlit.app/)
- 🗺️ [Diabetes world analysis](https://healthcare-dashboard-v7vm.bolt.host/)

## 🗂️ Repository Structure

```
├── Notebook/
│   ├── Graduation_notebook_(4).ipynb                  # EDA, models, MLflow, SHAP
│   └── adapted_rag_pipeline_diabetes_nutrition.ipynb  # RAG pipeline
├── Documentation and Persentation/                    # Thesis, slides, demo links
├── assets/                                            # README images
```

## 👩‍💻 Team

Shahinaz Abdelawad · Samah Mohamed Mesilhy · Samar Ahmed Mahmoud · Safaa Samy Mohamed · Haidy Ashraf AbdElazeam · Sally El Sayed Mostafa

Supervisor: Dr. Kamel El-Hadad · Track Head: Dr. Aya Hossam

### My Role

Machine learning modeling: the **MLP** and **Keras neural network** benchmarks, **feature engineering** experiments (clinical ratios evaluated with Mutual Information and PCA), and the **RAG nutrition assistant** (document processing, hybrid retrieval, grounded answers).

## 📊 Project Infographic

![Infographic](assets/infographic.jpg)
