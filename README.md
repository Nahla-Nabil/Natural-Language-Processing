# Natural Language Processing: Toxicity & Offensive Language Detection

Applied NLP pipeline for Multi-Class Toxicity and Offensive Language Detection using the Davidson et al. benchmark dataset.

## Author
- **Nahla Nabil** (ID: `6230202`)
- Course: **TM340 — Natural Language Processing**

---

## Project Overview
This project implements an end-to-end NLP classification pipeline:
1. **Data Ingestion & Exploration**: Loading 24,783 annotated tweets categorized into:
   - `0`: Hate Speech
   - `1`: Offensive Language
   - `2`: Neither
2. **Text Normalization & Preprocessing**:
   - Lowercasing, regex stripping of Twitter handles (`@\S+`) and URLs (`http\S+|www\S+`), punctuation removal, whitespace tokenization, and NLTK stopword filtering.
3. **Feature Extraction**:
   - Bag-of-Words representation using scikit-learn's `CountVectorizer`.
   - Stratified 80/20 train/test split preserving class distribution.
4. **Classification & Evaluation**:
   - Multinomial Naive Bayes (`MultinomialNB`) classifier.
   - Evaluation with Accuracy, annotated Confusion Matrix heatmap, Precision, Recall, and F1-score (Macro vs. Weighted averaging).
5. **Qualitative Error Analysis**:
   - Inspection of misclassifications between Hate Speech and Offensive Language driven by lexical overlap and pragmatic ambiguity displayed in styled comparative tables.

---

## Repository Structure
```
├── NLP_Assignment.ipynb         # Main Jupyter Notebook with code, outputs, and plots
├── nlp_step1_preprocess.png     # Pipeline illustration: Stage 1
├── nlp_step2_vectorize.png      # Pipeline illustration: Stage 2
├── nlp_step3_classify.png       # Pipeline illustration: Stage 3
├── .gitignore                   # Excludes personal PDF files and caches
└── README.md                    # Project documentation
```

## How to Run
Open `NLP_Assignment.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab and run all cells. All dependencies (`pandas`, `numpy`, `nltk`, `scikit-learn`, `matplotlib`, `seaborn`) are standard in most scientific Python environments.
