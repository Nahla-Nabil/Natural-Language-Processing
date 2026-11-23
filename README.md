<div align="center">

# Natural Language Processing: Toxicity & Offensive Language Detection
### Applied Multi-Class NLP Pipeline with Bag-of-Words & Multinomial Naive Bayes

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLTK-NLP_Corpora-306998?style=for-the-badge)](https://www.nltk.org/)
[![Dataset](https://img.shields.io/badge/Davidson_et_al.-24%2C783_Tweets-06D6A0?style=for-the-badge)](https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv)
[![License](https://img.shields.io/badge/Academic-Project-0077B6?style=for-the-badge)](#author)

<p align="center">
  <b>Author:</b> Nahla Nabil &nbsp;|&nbsp; <b>ID:</b> 6230202 &nbsp;|&nbsp; <b>Course:</b> TM340
</p>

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
        G --> H["Predictions & Metrics<br/>(Accuracy: 88%)"]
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

## <span style="color: #F59E0B;">End-to-End Pipeline Stages</span>

<div align="center">

| Stage 1: Text Normalization | Stage 2: Feature Matrix | Stage 3: Naive Bayes Model |
| :---: | :---: | :---: |
| <img src="nlp_step1_preprocess.png" width="280" alt="Stage 1: Preprocessing"/> | <img src="nlp_step2_vectorize.png" width="280" alt="Stage 2: Vectorization"/> | <img src="nlp_step3_classify.png" width="280" alt="Stage 3: Classifier"/> |
| *URL/Handle stripping, tokenization, & stopword removal* | *High-dimensional sparse BoW matrix (|V|=25,259)* | *Multinomial probabilistic inference across 3 classes* |

</div>

### 1. Data Loading & Severe Class Imbalance
The corpus contains **24,783 labeled tweets**. The target distribution reveals acute class imbalance:
- **Offensive Language (Class 1):** ~77.4% (19,190 tweets) — The dominant majority.
- **Neither (Class 2):** ~16.8% (4,163 tweets) — Moderate representation.
- **Hate Speech (Class 0):** ~5.8% (1,430 tweets) — An acute minority class.

> [!IMPORTANT]
> Because of this 77:17:6 class ratio, **overall raw accuracy is technically deceptive**. A trivial naive model predicting "Offensive Language" for every input would achieve ~77% accuracy while failing 100% of hate speech detections. Multi-class evaluation requires **Macro-averaged F1** to evaluate minority class efficacy.

---

### 2. Text Normalization Pipeline
Social media text is characterized by extreme noise (emojis, URLs, user handles, punctuation, phonetic spellings). The `preprocess_social_text()` function implements a clean sequential transformation:
1. **Case Normalization:** Converts text to lowercase to unify vocabulary (e.g., `Hate` and `hate` map to one feature).
2. **Noise Removal (Regex):** Eliminates web URLs (`http\S+|www\S+`) and user mentions (`@\S+`).
3. **Punctuation Stripping:** Removes all symbols defined in `string.punctuation`.
4. **Whitespace Tokenization:** Delimits clean word tokens.
5. **Stopword Elimination:** Filters non-discriminative English grammatical terms using `nltk.corpus.stopwords`.
6. **Token Reconstruction:** Reassembles clean tokens into single whitespace-delimited strings.

---

### 3. Feature Extraction & Stratified Splitting
- **Bag-of-Words (CountVectorizer):** Maps the clean text corpus into a numerical feature matrix $\mathbf{X} \in \mathbb{R}^{24,783 \times 25,259}$.
- **Matrix Sparsity:** With $25,259$ unique vocabulary terms, the matrix exhibits **99.93% sparsity**, meaning less than $0.07\%$ of entries are non-zero.
- **Stratified Split:** An $80/20$ train-test split ($19,826$ train / $4,957$ test) was executed with `stratify=y` and `random_state = 202` (derived from Student ID `6230202`). Stratification is mandatory to prevent the small minority class (Hate Speech) from disappearing in test splits.

---

### 4. Multinomial Naive Bayes Modeling & Results

Multinomial Naive Bayes models document probability via word frequencies:

$$P(c \mid d) \propto P(c) \prod_{i=1}^{n} P(w_i \mid c)$$

Laplace smoothing ($\alpha = 1.0$) is applied to prevent the zero-probability problem for words not observed in training data for a specific class.

#### Classification Report Matrix:

| Class | Precision | Recall | F1-Score | Support (Test Set) |
| :--- | :---: | :---: | :---: | :---: |
| **Hate Speech (Class 0)** | **0.43** | **0.16** | **0.23** | 286 |
| **Offensive Language (Class 1)** | **0.90** | **0.96** | **0.93** | 3,838 |
| **Neither (Class 2)** | **0.86** | **0.75** | **0.80** | 833 |
| **Overall Accuracy** | — | — | **0.88** | 4,957 |
| **Macro Average** | **0.73** | **0.62** | **0.65** | 4,957 |
| **Weighted Average** | **0.87** | **0.88** | **0.87** | 4,957 |

> [!NOTE]
> The **Macro F1-score (0.65)** is significantly lower than the **Weighted F1-score (0.87)**. This stark gap directly exposes the impact of class imbalance: weighted average is dominated by the massive Offensive Language class, hiding the difficulty of detecting Hate Speech.

---

### 5. Qualitative Error Analysis

The greatest misclassification confusion occurs between **Hate Speech (0)** and **Offensive Language (1)**:
- **241 instances** of Hate Speech were misclassified as Offensive Language (False Negatives for Hate Speech).
- **39 instances** of Offensive Language were misclassified as Hate Speech (False Positives for Hate Speech).

#### Linguistic Roots of Classifier Failure:
1. **Lexical Overlap:** Profane terms and offensive slurs appear ubiquitously in both classes. Bag-of-Words models count word occurrences without capturing contextual targets.
2. **Pragmatic Ambiguity & Speaker Intentions:** In colloquial dialects (e.g., AAVE or subcultural slang), taboo words are frequently reclaimed as in-group terms of camaraderie or emphasis rather than hate. Naive Bayes has no mechanism to determine communicative intention.
3. **Loss of Word Order:** Bag-of-Words discards syntactic structure, semantic compositionality, and negation (e.g., "I don't hate you" versus "I hate you").

---

## <span style="color: #059669;">Repository Structure</span>

```
.
├── .gitignore                   # Excludes university PDFs, personal certificates, & caches
├── NLP_Assignment.ipynb         # Master Jupyter Notebook with code, plots, & tables
├── nlp_step1_preprocess.png     # Visual illustration: Text Preprocessing
├── nlp_step2_vectorize.png      # Visual illustration: Bag-of-Words Matrix
├── nlp_step3_classify.png       # Visual illustration: Multinomial Naive Bayes Model
├── nlp_illustration.png         # General NLP Pipeline Artwork
└── README.md                    # Project documentation & analysis
```

---

## <span style="color: #7C3AED;">How to Run Locally</span>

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
   *Run all cells sequentially to reproduce the visualizations and classification metrics.*

---

## <span style="color: #0284C7;">Academic Information</span>

- **Student:** Nahla Nabil
- **Student ID:** 6230202
- **Course:** TM340 — Natural Language Processing
- **Topic:** Multi-Class Toxicity & Offensive Language Mini-Project
