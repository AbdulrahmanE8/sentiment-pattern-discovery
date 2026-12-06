# Sentiment Pattern Discovery using TF-IDF + Mutual Information

Discover sentiment-related words and phrases in IMDb reviews using TF-IDF and mutual information (MI), and evaluate how feature selection affects classification performance.

**Dataset:** Stanford Large Movie Review Dataset, 50,000 labeled reviews.

**Models planned:** Logistic Regression, Multinomial Naive Bayes, and Linear SVM.

## Pipeline

1. **Preprocess:** examine reviews, clean text, encode sentiment, and create a stratified 80/20 split.
2. **Extract features:** fit TF-IDF on training data, exploring unigrams and bigrams.
3. **Select features:** calculate MI on binary term presence and select informative features, retaining the corresponding TF-IDF weights for modeling.
4. **Evaluate models:** compare feature counts and classifiers using training-set cross-validation, then evaluate selected configurations on the held-out test set.
5. **Discover patterns:** compare class-specific occurrence rates, visualize results, and integrate the trained components into an application.

Mutual information measures association, not whether a word is positive or negative. During cross-validation, fit TF-IDF and feature selection **within each training fold**, not on the entire training set before splitting into folds. The held-out test set is for final evaluation, not configuration selection.

## Project stages and deliverables

| Stage | Focus | Planned deliverables |
| --- | --- | --- |
| 1 | Data collection and preprocessing | `01_data_preprocessing.ipynb`, processed splits, EDA figures |
| 2 | TF-IDF feature extraction | `02_tfidf.ipynb`, vectorizer, matrices, feature names |
| 3 | Mutual information and integration | `03_mutual_information.ipynb`, scores, selected features, reduced matrices |
| 4 | Modeling and evaluation | `04_model_training.ipynb`, `05_model_evaluation.ipynb`, models and results |
| 5 | Pattern discovery and application | `06_pattern_discovery.ipynb`, app, report and presentation |

Stages 1 (preprocessing), 2 (TF-IDF) and 3 (Mutual Information) are complete. Later notebooks and `app.py` are in progress.

## Repository structure

```text
DM-Project/
├── 01_data_preprocessing.ipynb  # stage 1: preprocessing
├── 02_tfidf.ipynb               # stage 2: TF-IDF feature extraction
├── 03_mutual_information.ipynb  # stage 3: MI scoring, feature selection, leakage review
├── README.md
├── requirements.txt
├── src/
│   ├── preprocess.py            # shared cleaning functions
│   ├── tfidf.py                 # shared TF-IDF settings, CV sweep, artifact export
│   ├── mutual_info.py           # MI scores, ranking, reduced matrices, fold experiment
│   └── mi_selector.py           # MISelector transformer and leakage-free pipeline
├── tests/                       # preprocessing, TF-IDF and MI tests
├── data/
│   ├── raw/                     # downloaded locally; ignored by Git
│   ├── processed/               # shared .csv.gz train/test splits
│   └── features/                # TF-IDF matrices, labels, feature names; MI outputs
├── models/                      # fitted vectorizer and later components
├── outputs/                     # EDA and TF-IDF figures, configs, experiment results
└── docs/                        # final report and slides
```

Run the tests from the repository root with `python -m unittest discover tests`.

## Setup and preprocessing workflow

Use Python 3.12 or newer. The current dependencies are pinned to versions verified in the existing workspace with Python 3.14.7; install Jupyter or the VS Code Jupyter extension separately.

```bash
git clone <repository-url>
cd DM-Project
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open `01_data_preprocessing.ipynb` from the repository root and run the cells in order. It downloads the original dataset on first use. The notebook is the primary preprocessing workflow; `python src/preprocess.py --download` is an alternative command-line workflow using the shared cleaning functions.

## Data and handoff

The processed files available for the team are:

```python
import pandas as pd

train = pd.read_csv('data/processed/train.csv.gz')
test = pd.read_csv('data/processed/test.csv.gz')
```

The notebook also creates plain CSV copies locally. The uncompressed training CSV is approximately 133 MB, above GitHub's per-file limit, so the plain CSVs are ignored and the gzip copies are shared. The compressed training and test files are approximately 35.6 MB and 8.8 MB, respectively.

| Column | Meaning |
| --- | --- |
| `review` | Original raw review text |
| `sentiment` | Target: 0 = negative, 1 = positive |
| `orig_split` | Original Stanford folder; metadata only, **not a feature** |
| `normalized_review` | Normalized text with stop words retained |
| `clean_review` | Normalized text with selected stop words removed |

For bigrams, start by considering `normalized_review`: removing stop words in advance can create phrases that were not adjacent in the original. Compare representations using training-only validation. The application must reuse the same preprocessing and vectorizer as the selected model.

### Preprocessing results

| Stage 1 | Reviews |
| --- | ---: |
| Labeled reviews loaded | 50,000 |
| After 418 exact duplicates were removed | 49,582 |
| After 6 additional normalized duplicates were removed | 49,576 |
| Training split | 39,660 |
| Test split | 9,916 |

The preprocessing preserves negation and selected sentiment words, handles common contractions, removes HTML and URLs, and normalizes accents. No stemming or lemmatization is applied. See `outputs/preprocessing_report.md` and the notebook for the full methodology and figures.

### TF-IDF results (stage 2)

Sixteen vectorizer configurations were compared with 5-fold stratified cross-validation on the training set, refitting the vectorizer inside every fold; a fixed linear SVM and logistic regression served as probes. The base configuration was kept because no eligible change improved it by more than one standard error (0.15 points). See `02_tfidf.ipynb` for the method, the full comparison and the figures.

| Setting | Value |
| --- | --- |
| Text column | `normalized_review` (stop words kept, so phrases such as *the worst* stay intact) |
| `ngram_range` | (1, 2) |
| `min_df` / `max_df` / `max_features` | 5 / 1.0 / none |
| `sublinear_tf`, `norm`, `smooth_idf` | True, l2, True |
| Cross-validated accuracy (linear SVM) | 91.34% ± 0.15 (standard error) |
| Features | 219,962 (33,141 unigrams, 186,821 bigrams) |
| Matrices | train 39,660 × 219,962; test 9,916 × 219,962; float32 |

Load the stage-2 artifacts as follows:

```python
import joblib, numpy as np, pandas as pd
from scipy import sparse

vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
X_train = sparse.load_npz('data/features/X_train_tfidf.npz')  # rows follow train.csv.gz
X_test = sparse.load_npz('data/features/X_test_tfidf.npz')    # rows follow test.csv.gz
y_train, y_test = np.load('data/features/y_train.npy'), np.load('data/features/y_test.npy')
features = pd.read_csv('data/features/tfidf_feature_names.csv', keep_default_na=False)  # the term "nan" exists
```

`python -m src.tfidf` rebuilds these files from `outputs/tfidf_config.json` without repeating the comparison.

### Mutual Information results (stage 3)

Every TF-IDF feature is scored by the Mutual Information between its presence in a review and the label, on the training set only; selected columns keep their TF-IDF weights. See `03_mutual_information.ipynb`.

- Most informative terms: *bad*, *worst*, *the worst*, *waste*, *awful*, *great*, *terrible*, *not even*, *excellent*, *boring*. A third of the top 100 are bigrams; negation phrases such as *not even*, *not funny* and *not worth* are among them.
- Reduced matrices for the top 100, 500, 1,000 and 5,000 features (`data/features/X_*_mi_k{k}.npz`, indices in `selected_indices_k{k}.npy`, column order = MI rank). The all-features baseline is the stage-2 matrix.
- With a fixed linear SVM and correct cross-validation, MI beats selecting the most frequent terms at every size (+11 points at k = 100, +1.1 at k = 5,000). The top 5,000 features (2.3% of the vocabulary) reach 90.4% against 91.3% with all features.
- **Selecting features before cross-validation inflates the scores** by up to about 1 point for large k. To choose k and the model, cross-validate `src.mi_selector.make_pipeline(classifier, k)` on the training text so the vectorizer and selector are refitted in every fold; use the saved matrices only for the final fit and the test evaluation.

### Pattern discovery and app (stage 5)

**`06_pattern_discovery.ipynb`** finds the words and phrases that signal sentiment. For each term it checks how often the term appears in positive and in negative training reviews, labels it positive or negative from that, and ranks the terms by their MI score. It saves the result to `outputs/patterns.csv` and the figures to `outputs/figures/` (top patterns, word clouds, model performance and training time). It also scores the saved best model on the test set for the confusion matrix (evaluation only, nothing is fitted).

**`app.py`** is a Streamlit app with three tabs:

- **Predict:** paste a review to see the predicted sentiment and the words that pushed it either way.
- **Patterns explorer:** filter the discovered patterns by direction, words or phrases, and count, with word clouds.
- **Model results:** the selected model, its test scores, the confusion matrix and all experiments.

![The Predict tab](docs/images/app_predict.png)

**Run the app.** It uses only files already in the repository, so there is no need to run the notebooks first. You need Python 3.12.

1. Clone the repository and go into it:
   ```bash
   git clone https://github.com/AbdulrahmanE8/sentiment-pattern-discovery.git
   cd sentiment-pattern-discovery
   ```
2. Create a virtual environment and activate it:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   ```
3. Install the requirements:
   ```bash
   python -m pip install -r requirements.txt
   ```
4. Start the app:
   ```bash
   streamlit run app.py
   ```
5. Open the address it prints, usually http://localhost:8501. Stop it with Ctrl+C.

To rerun notebook 06, install Jupyter (see above), open it from the repository root and run all cells.

## Team workflow

- Work on a branch such as `feature/tfidf` and open a pull request into `main`.
- Have another contributor review the pull request and coordinate integration.
- Own your assigned notebooks and discuss shared `src/` changes in the pull request to reduce conflicts.
- Document methods, dependencies, results, and handoff filenames; add dependencies in the same pull request that uses them.
- Use clear commit messages and notify the next member when your work is merged.
- Use `random_state=42` where the project plan specifies it, and explain any other random settings.

## Limitations

- The requested random 80/20 split does not preserve the official benchmark's movie-level separation. Related reviews may occur in both sets, and scores may overestimate performance on unseen movies.
- Removing punctuation and digits loses emphasis, emoticons, and numeric ratings. Stop-word filtering can also discard useful words or create artificial bigrams.
- The original split was combined and deduplicated before the new split; `orig_split` must not be used as a predictive feature and does not recreate the untouched benchmark.
- No claims about model accuracy or the best feature count can be made until those experiments are completed.

## Source

Stanford [Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/). Cite Maas et al., *Learning Word Vectors for Sentiment Analysis*, ACL 2011.
