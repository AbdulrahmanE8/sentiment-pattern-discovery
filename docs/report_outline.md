# Report outline: Sentiment Pattern Discovery using TF-IDF + Mutual Information

Working outline for the final report. Each member fills their own section; placeholders are marked `[TODO: owner: what]`.
Every number must come from a real run on the final artifacts (no dev-stub numbers).
Figures live in `outputs/` (EDA) and `outputs/figures/` (patterns, results).

**Team:** Abdelrahman (preprocessing) · Ahmad (TF-IDF) · Hussein (mutual information) · Ahmed Hany (models) · Mohamed (pattern discovery, app, report)

---

## Abstract
[TODO: Mohamed: 150–200 words, written last: goal, method (TF-IDF, MI, three classifiers), best result, main patterns found.]

## 1. Introduction
- Problem: which words and phrases signal positive vs negative movie reviews, and how much can MI shrink the feature space without hurting accuracy.
- [TODO: Mohamed: motivation and the two research questions.]
- Report structure.

## 2. Dataset
- Stanford Large Movie Review Dataset (Maas et al., 2011), 50,000 labeled reviews.
- [TODO: Abdelrahman: final counts after deduplication, 80/20 stratified split, class balance (see README and `outputs/preprocessing_report.md`).]
- Figures: `outputs/sentiment_distribution.png`, `outputs/review_length_distribution.png`.

## 3. Preprocessing (Abdelrahman, notebook 01)
- [TODO: Abdelrahman: cleaning steps (HTML, URLs, accents, contractions/negation expansion), stop-word policy (negation and sentiment words kept), `normalized_review` vs `clean_review`.]
- [TODO: Abdelrahman: limitations (random split vs benchmark split, lost punctuation and numbers).]

## 4. Feature extraction: TF-IDF (Ahmad, notebook 02)
- [TODO: Ahmad: text column used, n-gram range, vocabulary size, `min_df`/`max_df`, sublinear TF and norm, matrix shapes.]
- [TODO: Ahmad: why these settings; fit on training data only.]

## 5. Feature selection: Mutual Information (Hussein, notebook 03)
- [TODO: Hussein: MI on binary presence, how scores were computed, k values tested (100 / 500 / 1,000 / 5,000), selection fit within CV folds.]
- [TODO: Hussein: top terms by MI figure; distribution of scores.]
- Figure: `feature_reduction.png` (all features vs each k).

## 6. Modeling and evaluation (Ahmed Hany, notebooks 04/05)
- [TODO: Ahmed Hany: models (Logistic Regression, Multinomial NB, Linear SVM), hyperparameters, cross-validation setup.]
- [TODO: Ahmed Hany: results table (accuracy, precision, recall, F1 as % with 2 decimals) by model × k; best configuration; held-out test results.]
- [TODO: Ahmed Hany: confusion matrix and classification report of the best model.]
- Figures: `model_performance_vs_k.png`, `training_time.png`.

## 7. Pattern discovery (Mohamed, notebook 06)
- Method: MI ranks informativeness; direction from training-set class occurrence rates (share of positive vs negative reviews containing the term); minimum support filter; display-only filler filter (stop words and stop-word-only bigrams).
- [TODO: Mohamed: top positive and negative patterns, unigrams vs bigrams, negation bigrams.]
- Figures: `top_positive_patterns.png`, `top_negative_patterns.png`, `mi_top30.png` (or Hussein's equivalent), `wordcloud_positive.png`, `wordcloud_negative.png`.

## 8. Application (Mohamed, `app.py`)
- Inference contract: raw review → `src` cleaning function → TF-IDF → selected features → best model.
- Tabs: Predict, Influential words, Patterns explorer, Model results. Runs fully offline.
- [TODO: Mohamed: screenshots of each tab and a short walkthrough.]

## 9. Discussion
- [TODO: all: what the patterns say about how reviewers express sentiment; accuracy vs number of features; model differences.]
- [TODO: all: limitations (random split, lost punctuation, MI on presence only, bag-of-words ignores order beyond bigrams).]

## 10. Conclusion and future work
[TODO: Mohamed: answers to the research questions; possible extensions.]

## References
- Maas, A. L., et al. (2011). Learning Word Vectors for Sentiment Analysis. *ACL 2011*.
- [TODO: all: scikit-learn, any other sources used.]

## Appendix
- [TODO: Mohamed: reproduction steps (venv, notebooks in order, `streamlit run app.py`), contribution table.]
