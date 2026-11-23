<div align="center">

<img src="nlp_illustration.png" width="190" alt="NLP illustration"/>

# NLP: Natural Language Processing 

### Toxicity and Offensive Language Detection Mini-Project

*Multi-class text classification pipeline: text normalization, CountVectorizer features,<br/>Multinomial Naive Bayes, and qualitative error analysis on the Davidson et al. benchmark dataset.*

**Nahla Nabil** &nbsp;|&nbsp; ID: 6230202 &nbsp;|&nbsp; TM340 — Natural Language Processing

<br/>

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLTK-NLP_Corpora-306998?style=for-the-badge)](https://www.nltk.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](NLP_Assignment.ipynb)
[![Dataset](https://img.shields.io/badge/Davidson_et_al.-24%2C783_Tweets-06D6A0?style=for-the-badge)](https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv)

[![Accuracy](https://img.shields.io/badge/Accuracy-86.44%25-0284C7?style=flat-square)](#-model-evaluation)
[![Macro F1](https://img.shields.io/badge/Macro_F1-0.59-FF4B91?style=flat-square)](#-model-evaluation)
[![Weighted F1](https://img.shields.io/badge/Weighted_F1-0.84-06D6A0?style=flat-square)](#-model-evaluation)
[![Vocabulary](https://img.shields.io/badge/Vocabulary-25%2C259_words-FFB703?style=flat-square)](#3%EF%B8%8F%E2%83%A3-feature-extraction--stratified-split)
[![Seed](https://img.shields.io/badge/random__state-202-073B4C?style=flat-square)](#3%EF%B8%8F%E2%83%A3-feature-extraction--stratified-split)

</div>

---

<div align="center">

| Stage 1: Text Normalization | Stage 2: Feature Matrix | Stage 3: Naive Bayes Model |
| :---: | :---: | :---: |
| <img src="nlp_step1_preprocess.png" width="260" alt="Stage 1: Preprocessing"/> | <img src="nlp_step2_vectorize.png" width="260" alt="Stage 2: Vectorization"/> | <img src="nlp_step3_classify.png" width="260" alt="Stage 3: Classifier"/> |

</div>

---

## 📑 Table of Contents

- [✨ Key Results at a Glance](#-key-results-at-a-glance)
- [🎯 Executive Summary](#-executive-summary)
- [🔀 Pipeline Architecture](#-pipeline-architecture)
- [⚙️ Implementation Details](#%EF%B8%8F-implementation-details)
- [📊 Model Evaluation](#-model-evaluation)
- [🔍 Qualitative Error Analysis](#-qualitative-error-analysis)
- [📓 Notebook Walkthrough](#-notebook-walkthrough)
- [📁 Repository Structure](#-repository-structure)
- [🚀 How to Run Locally](#-how-to-run-locally)
- [🎓 Academic Information](#-academic-information)

---

## ✨ Key Results at a Glance

<div align="center">

| 🎯 Accuracy | ⚖️ Macro F1 | 📈 Weighted F1 | 🧾 Test Tweets | 🔤 Vocabulary |
| :---: | :---: | :---: | :---: | :---: |
| **86.44%** | **0.59** | **0.84** | **4,957** | **25,259** |

</div>

> [!TIP]
> The model is very strong on the majority class (**Offensive Language: F1 = 0.92**) but struggles on the minority class (**Hate Speech: F1 = 0.11**). This gap is the central story of the project.

---

## 🎯 Executive Summary

Automated moderation of toxic content in social media is one of the most critical challenges in modern Natural Language Processing (NLP). Standard binary toxicity detectors often conflate **offensive vulgarity** with targeted **hate speech**, leading to over-censorship and performance disparities across dialects.

This project implements an end-to-end, reproducible NLP classification pipeline on the benchmark **Hate Speech and Offensive Language Dataset** ([Davidson et al.](https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv)), classifying noisy tweets into three mutually exclusive categories:

| Class | Label | Description |
| :---: | :--- | :--- |
| `0` | 🔴 **Hate Speech** | Language targeting protected identity groups with hostility or prejudice. |
| `1` | 🟡 **Offensive Language** | Profanity, slurs, or aggressive vernacular without targeted demographic animus. |
| `2` | 🔵 **Neither** | Harmless, clean, or neutral everyday social discourse. |

---

## 🔀 Pipeline Architecture

```mermaid
flowchart LR
    subgraph Data["1. Data Ingestion"]
        A["Raw Social Tweets<br/>24,783 Records"] --> B["Class Mapping<br/>0, 1, 2"]
    end

    subgraph Cleaning["2. Text Normalization"]
        B --> C["Lowercase & Regex<br/>Strip URLs & Handles"]
        C --> D["Punctuation Removal &<br/>NLTK Stopword Filter"]
    end

    subgraph Features["3. Vectorization"]
        D --> E["Bag-of-Words (BoW)<br/>CountVectorizer (|V|=25,259)"]
        E --> F["Stratified 80/20 Split<br/>(random_state = 202)"]
    end

    subgraph Model["4. Inference & Evaluation"]
        F --> G["Multinomial Naive Bayes<br/>Laplace Smoothing (&alpha;=1.0)"]
        G --> H["Predictions & Metrics<br/>(Accuracy: 86.44%)"]
    end

    subgraph Analysis["5. Error Inspection"]
        H --> I["Qualitative Analysis<br/>Lexical Overlap & Ambiguity"]
    end

    style Data fill:#F0F9FF,stroke:#BAE6FD,stroke-width:1.5px,color:#0369A1
    style Cleaning fill:#FFF0F5,stroke:#FF85A1,stroke-width:1.5px,color:#C2185B
    style Features fill:#FFFBEB,stroke:#FCD34D,stroke-width:1.5px,color:#B45309
    style Model fill:#F0FDF4,stroke:#86EFAC,stroke-width:1.5px,color:#15803D
    style Analysis fill:#F5F3FF,stroke:#C4B5FD,stroke-width:1.5px,color:#6D28D9
```

---

## ⚙️ Implementation Details

### 1️⃣ Data Loading & Severe Class Imbalance

The corpus contains **24,783 labeled tweets** with an acute class imbalance:

```mermaid
pie showData
    title Class Distribution (24,783 tweets)
    "Offensive Language (77.43%)" : 19190
    "Neither (16.80%)" : 4163
    "Hate Speech (5.77%)" : 1430
```

| Class Index | Label | Count | Percentage |
| :---: | :--- | :---: | :---: |
| `1` | Offensive Language | 19,190 | 77.43% |
| `2` | Neither | 4,163 | 16.80% |
| `0` | Hate Speech | 1,430 | 5.77% |

> [!IMPORTANT]
> Because of this 77 : 17 : 6 class ratio, **raw accuracy is deceptive**. A trivial model predicting "Offensive Language" for every input would score ~77% accuracy while detecting **zero** hate speech. **Macro-averaged F1** is needed to judge minority-class performance.

### 2️⃣ Text Normalization Pipeline

The `preprocess_social_text()` function applies a clean sequential transformation:

1. **Case Normalization** — lowercase everything (`Hate` and `hate` become one feature).
2. **Noise Removal (Regex)** — remove URLs (`http\S+|www\S+`) and user mentions (`@\S+`).
3. **Punctuation Stripping** — remove all symbols in `string.punctuation`.
4. **Whitespace Tokenization** — split into word tokens.
5. **Stopword Elimination** — filter English stopwords from `nltk.corpus.stopwords`.
6. **Token Reconstruction** — join clean tokens back into one string.

<details>
<summary><b>🔎 Click to see a before → after example (tweet index 0)</b></summary>

<br/>

| | Text |
| :--- | :--- |
| **Original** | `!!! RT @mayasolovely: As a woman you shouldn't complain about cleaning up your house. &amp; as a man you should always take the trash out...` |
| **Cleaned** | `rt woman shouldnt complain cleaning house amp man always take trash` |

The notebook also shows a before-and-after comparison table for the first 3 tweets.

</details>

### 3️⃣ Feature Extraction & Stratified Split

| Property | Value |
| :--- | :--- |
| Representation | Bag-of-Words (`CountVectorizer`) |
| Feature matrix shape | $\mathbf{X} \in \mathbb{R}^{24,783 \times 25,259}$ |
| Vocabulary size $\lvert V \rvert$ | **25,259** unique words |
| Sparsity | **99.97%** (195,735 non-zero entries) |
| Train / Test split | **80 / 20** → 19,826 train / 4,957 test |
| Stratification | `stratify=y` (keeps the 5.8% Hate Speech class in both splits) |
| Random state | `202` (last digits of Student ID `6230202`) |

---

## 📊 Model Evaluation

<div align="center">
  <img src="model_evaluation_metrics.png" width="95%" alt="Confusion Matrix Heatmap and Model Evaluation Metrics"/>
</div>

### Classification Report

| Class Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| 🔴 **Hate Speech (0)** | 0.27 | 0.07 | 0.11 | 286 |
| 🟡 **Offensive Language (1)** | 0.88 | 0.97 | 0.92 | 3,838 |
| 🔵 **Neither (2)** | 0.86 | 0.64 | 0.73 | 833 |
| **Overall Accuracy** | — | — | **0.86** | 4,957 |
| **Macro Average** | 0.67 | 0.56 | 0.59 | 4,957 |
| **Weighted Average** | 0.84 | 0.86 | 0.84 | 4,957 |

### Confusion Matrix (Counts)

| True ↓ \ Predicted → | Hate Speech | Offensive Language | Neither |
| :--- | :---: | :---: | :---: |
| **Hate Speech** | ✅ **20** | 241 | 25 |
| **Offensive Language** | 39 | ✅ **3,735** | 64 |
| **Neither** | 14 | 289 | ✅ **530** |

> [!NOTE]
> The **Macro F1 (0.59)** is much lower than the **Weighted F1 (0.84)**. The weighted average is dominated by the huge Offensive Language class (77.4%), which hides how hard it is to detect Hate Speech (5.8%).

---

## 🔍 Qualitative Error Analysis

### Hate Speech ↔ Offensive Language

| Direction | Count | Meaning |
| :--- | :---: | :--- |
| Hate Speech → predicted Offensive | **241** | Missed hate speech (false negatives) |
| Offensive → predicted Hate Speech | **39** | Over-flagged offensive tweets (false positives) |

### Top Confusion Pairs (full 3×3 breakdown)

| Rank | True → Predicted | Count |
| :---: | :--- | :---: |
| 🥇 | Neither → Offensive Language | **289** |
| 🥈 | Hate Speech → Offensive Language | **241** |
| 3 | Offensive Language → Neither | 64 |
| 4 | Offensive Language → Hate Speech | 39 |
| 5 | Hate Speech → Neither | 25 |
| 6 | Neither → Hate Speech | 14 |

Both of the largest errors point the same way: the model pulls minority-class tweets into the dominant **Offensive Language** class.

### Linguistic Drivers of Classification Failure

1. **Lexical Overlap** — profanity and slurs appear in both classes; Bag-of-Words counts words without knowing who they target.
2. **Pragmatic Ambiguity** — in colloquial speech and dialects (e.g., AAVE), taboo words are often reclaimed as in-group terms rather than hate; Naive Bayes cannot model intent.
3. **Loss of Word Order** — Bag-of-Words discards syntax and negation (*"I don't hate you"* vs. *"I hate you"*).

---

## 📓 Notebook Walkthrough

| Question | Content | Outputs |
| :---: | :--- | :--- |
| **Q1** | Environment setup, data loading, class distribution | Summary table · bar chart · donut chart |
| **Q2** | Text normalization pipeline | Index-0 check · before/after table (3 tweets) · word-count plots |
| **Q3** | Feature extraction & stratified split | Matrix shape · vocabulary size · top-15 words · split check |
| **Q4** | Model training & multi-class evaluation | Accuracy · classification report · labeled confusion matrix · heatmap |
| **Q5** | Qualitative error analysis | 3×3 error breakdown · top-2 pairs · specific examples · error table |

All result tables use a light blue, left-aligned theme for readability.

---

## 📁 Repository Structure

```
.
├── .gitignore                   # Excludes PDFs, certificates & caches
├── NLP_Assignment.ipynb         # Main notebook: code, plots & tables
├── model_evaluation_metrics.png # Confusion matrix & per-class metrics figure
├── nlp_step1_preprocess.png     # Illustration: text preprocessing
├── nlp_step2_vectorize.png      # Illustration: Bag-of-Words matrix
├── nlp_step3_classify.png       # Illustration: Multinomial Naive Bayes
├── nlp_illustration.png         # General NLP artwork
└── README.md                    # Project documentation
```

---

## 🚀 How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/Nahla-Nabil/Natural-Language-Processing.git
cd Natural-Language-Processing

# 2. Install dependencies
pip install pandas numpy scikit-learn nltk matplotlib seaborn jupyter

# 3. Launch the notebook
jupyter notebook NLP_Assignment.ipynb
```

> [!TIP]
> Run all cells in order (**Kernel → Restart & Run All**). The dataset is loaded directly from GitHub, so an internet connection is required. With `random_state = 202`, results are fully reproducible.

---

## 🎓 Academic Information

<div align="center">

| | |
| :--- | :--- |
| 👩‍🎓 **Student** | Nahla Nabil |
| 🆔 **Student ID** | 6230202 |
| 📘 **Course** | TM340 — Natural Language Processing |
| 🧪 **Topic** | Multi-Class Toxicity & Offensive Language Mini-Project |

<br/>

<sub>Made with 💙 using Python, scikit-learn & NLTK</sub>

</div>
