<div style="background-color: #E0F2FE; border: 1px solid #BAE6FD; border-left: 6px solid #0284C7; padding: 22px 28px; border-radius: 10px; margin-bottom: 20px;">
    <h1 style="color: #0369A1; margin: 0; font-family: 'Segoe UI', Tahoma, sans-serif; font-size: 28px; font-weight: bold; letter-spacing: 0.5px;">
        TM340 NLP
    </h1>
    <h3 style="color: #0284C7; margin: 6px 0 12px 0; font-family: 'Segoe UI', Tahoma, sans-serif; font-size: 16px; font-weight: 500;">
        Toxicity and Offensive Language Detection Mini-Project
    </h3>
    <div style="height: 2px; width: 100%; background-color: #38BDF8; margin: 10px 0 14px 0;"></div>
    <p style="color: #334155; margin: 0 0 14px 0; font-size: 13.5px; line-height: 1.6;">
        Multi-Class text classification pipeline: Data cleaning and text normalization, CountVectorizer feature extraction, Multinomial Naive Bayes model training, and qualitative error analysis on the Davidson et al. benchmark dataset.
    </p>
    <div style="font-size: 15px; font-weight: 600; color: #0C4A6E; font-family: 'Segoe UI', Tahoma, sans-serif; letter-spacing: 0.2px;">
        Nahla Nabil &nbsp;&nbsp;|&nbsp;&nbsp; ID: 6230202 &nbsp;&nbsp;|&nbsp;&nbsp; TM340
    </div>
</div>

| Stage 1: Text Normalization | Stage 2: Feature Matrix | Stage 3: Naive Bayes Model |
| :---: | :---: | :---: |
| <img src="nlp_step1_preprocess.png" width="280" alt="Stage 1: Preprocessing"/> | <img src="nlp_step2_vectorize.png" width="280" alt="Stage 2: Vectorization"/> | <img src="nlp_step3_classify.png" width="280" alt="Stage 3: Classifier"/> |

---

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLTK-NLP_Corpora-306998?style=for-the-badge)](https://www.nltk.org/)
[![Dataset](https://img.shields.io/badge/Davidson_et_al.-24%2C783_Tweets-06D6A0?style=for-the-badge)](https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv)
[![License](https://img.shields.io/badge/Academic-Project-0077B6?style=for-the-badge)](#academic-information)

</div>

---

## <span style="color: #0284C7;">Executive Summary & Core Motivation</span>

Automated moderation of toxic content in social media is one of the most critical challenges in modern Natural Language Processing (NLP). Standard binary toxicity detectors often conflate **offensive vulgarity** with targeted **hate speech**, leading to severe harms of censorship and performance disparities across demographic dialects.

This project implements an end-to-end, reproducible NLP classification pipeline on the benchmark **Hate Speech and Offensive Language Dataset** ([Davidson et al.](https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv)), classifying noisy tweets into three mutually exclusive categories:
- **Class 0 — Hate Speech:** Language targeting protected identity groups with hostility or prejudice.
- **Class 1 — Offensive Language:** Profanity, slurs, or aggressive vernacular used without targeted demographic animus.
- **Class 2 — Neither:** Harmless, clean, or neutral everyday social discourse.

---

## <span style="color: #FF4B91;">Visual Pipeline Architecture</span>

The overall architecture transitions from noisy raw social media streams to probabilistic multi-class inference:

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

## <span style="color: #F59E0B;">Pipeline Implementation Details</span>

### 1. Data Loading & Severe Class Imbalance
The corpus contains **24,783 labeled tweets**. The target distribution reveals acute class imbalance:
- **Offensive Language (Class 1):** ~77.4% (19,190 tweets) — The dominant majority.
- **Neither (Class 2):** ~16.8% (4,163 tweets) — Moderate representation.
- **Hate Speech (Class 0):** ~5.8% (1,430 tweets) — An acute minority class.

> [!IMPORTANT]
> Because of this 77:17:6 class ratio, **overall raw accuracy is technically deceptive**. A trivial naive model predicting "Offensive Language" for every input would achieve ~77% accuracy while failing 100% of hate speech detections. Multi-class evaluation requires **Macro-averaged F1** to evaluate minority class efficacy.

### 2. Text Normalization Pipeline
Social media text contains extensive noise. The `preprocess_social_text()` function implements a clean sequential transformation:
1. **Case Normalization:** Converts text to lowercase to unify vocabulary (e.g., `Hate` and `hate` map to one feature).
2. **Noise Removal (Regex):** Eliminates web URLs (`http\S+|www\S+`) and user mentions (`@\S+`).
3. **Punctuation Stripping:** Removes all symbols defined in `string.punctuation`.
4. **Whitespace Tokenization:** Delimits clean word tokens.
5. **Stopword Elimination:** Filters non-discriminative English grammatical terms using `nltk.corpus.stopwords`.
6. **Token Reconstruction:** Reassembles clean tokens into single whitespace-delimited strings.

### 3. Feature Extraction & Stratified Splitting
- **Bag-of-Words (CountVectorizer):** Maps the clean text corpus into a numerical feature matrix $\mathbf{X} \in \mathbb{R}^{24,783 \times 25,259}$.
- **Matrix Sparsity:** With $25,259$ unique vocabulary terms, the matrix exhibits **99.97% sparsity** ($195,735$ non-zero entries), meaning only about $0.03\%$ of entries are non-zero.
- **Stratified Split:** An $80/20$ train-test split ($19,826$ train / $4,957$ test) was executed with `stratify=y` and `random_state = 202` (derived from Student ID `6230202`). Stratification is mandatory to prevent the small minority class (Hate Speech) from disappearing in test splits.

---

## <span style="color: #0284C7;">Model Evaluation & Confusion Matrix</span>

<div align="center">
  <img src="model_evaluation_metrics.png" width="95%" alt="Confusion Matrix Heatmap and Model Evaluation Metrics" style="border-radius: 10px; border: 1px solid #BAE6FD; box-shadow: 0 4px 15px rgba(0,0,0,0.06); margin: 15px 0;"/>
</div>

### Detailed Performance Breakdown:

| Class Category | Precision | Recall | F1-Score | Support (Test Set) |
| :--- | :---: | :---: | :---: | :---: |
| **Hate Speech (Class 0)** | **0.27** | **0.07** | **0.11** | 286 |
| **Offensive Language (Class 1)** | **0.88** | **0.97** | **0.92** | 3,838 |
| **Neither (Class 2)** | **0.86** | **0.64** | **0.73** | 833 |
| **Overall Accuracy** | — | — | **0.86** | 4,957 |
| **Macro Average** | **0.67** | **0.56** | **0.59** | 4,957 |
| **Weighted Average** | **0.84** | **0.86** | **0.84** | 4,957 |

### Confusion Matrix (Counts):

| True \ Predicted | Hate Speech | Offensive Language | Neither |
| :--- | :---: | :---: | :---: |
| **Hate Speech** | 20 | 241 | 25 |
| **Offensive Language** | 39 | 3,735 | 64 |
| **Neither** | 14 | 289 | 530 |

> [!NOTE]
> The **Macro F1-score (0.59)** is significantly lower than the **Weighted F1-score (0.84)**. This stark gap directly exposes the impact of class imbalance: weighted average is dominated by the massive Offensive Language class (77.4%), masking the difficulty of reliably detecting Hate Speech (5.8%).

---

## <span style="color: #059669;">Qualitative Error Analysis & Linguistic Roots</span>

The greatest misclassification confusion occurs between **Hate Speech (0)** and **Offensive Language (1)**:
- **241 instances** of Hate Speech were misclassified as Offensive Language (*False Negatives for Hate Speech*).
- **39 instances** of Offensive Language were misclassified as Hate Speech (*False Positives for Hate Speech*).

Across the full 3×3 error breakdown, the **two largest confusion pairs** are:
1. **Neither → Offensive Language:** 289 tweets
2. **Hate Speech → Offensive Language:** 241 tweets

Both point the same way: the model pulls minority-class tweets into the dominant Offensive Language class. The notebook also prints specific misclassified examples (Tweet / True label / Predicted label) and a sample table with 3 cases from each direction of the Hate ↔ Offensive confusion.

### Linguistic Drivers of Classification Failure:
1. **Lexical Overlap:** Profane terms and offensive slurs appear ubiquitously in both classes. Bag-of-Words models count raw word frequencies without contextual understanding of who the term is targeted against.
2. **Pragmatic Ambiguity & Speaker Intentions:** In colloquial social media discourse and minority dialects (e.g., AAVE), taboo words are frequently reclaimed as in-group terms of endearment or cultural emphasis rather than hate. Naive Bayes possesses no mechanism to determine communicative intention.
3. **Loss of Word Order:** Bag-of-Words discards syntactic structure, semantic compositionality, and negation (e.g., "I don't hate you" versus "I hate you").

---

## <span style="color: #7C3AED;">Repository Structure</span>

```
.
├── .gitignore                   # Excludes university PDFs, personal certificates, & caches
├── NLP_Assignment.ipynb         # Master Jupyter Notebook with code, plots, & tables
├── model_evaluation_metrics.png # Confusion Matrix & Performance Metrics visualization
├── nlp_step1_preprocess.png     # Visual illustration: Text Preprocessing
├── nlp_step2_vectorize.png      # Visual illustration: Bag-of-Words Matrix
├── nlp_step3_classify.png       # Visual illustration: Multinomial Naive Bayes Model
├── nlp_illustration.png         # General NLP Pipeline Artwork
└── README.md                    # Project documentation & analysis
```

---

## <span style="color: #0284C7;">How to Run Locally</span>

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Nahla-Nabil/Natural-Language-Processing.git
   cd Natural-Language-Processing
   ```

2. **Install required dependencies:**
   ```bash
   pip install pandas numpy scikit-learn nltk matplotlib seaborn
   ```

3. **Launch Jupyter:**
   ```bash
   jupyter notebook NLP_Assignment.ipynb
   ```
   *Run all cells sequentially to reproduce the visualizations, confusion matrix, and classification metrics.*

---

## <span style="color: #0369A1;">Academic Information</span>

- **Student:** Nahla Nabil
- **Student ID:** 6230202
- **Course:** TM340 — Natural Language Processing
- **Topic:** Multi-Class Toxicity & Offensive Language Mini-Project
