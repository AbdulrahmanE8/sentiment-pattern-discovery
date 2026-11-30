# IMDb preprocessing report

## Dataset audit

- Records loaded: 50,000
- Missing review or label values: 0
- Exact duplicate review/label pairs removed: 418
- Additional identical normalized reviews removed: 6
- Records after cleaning and quality checks: 49,576
- Class distribution: negative = 24,695, positive = 24,881

## Text processing

1. HTML entities were decoded and HTML tags and URLs were removed.
2. Text was lowercased; punctuation, digits, and unneeded special characters were excluded during tokenization.
3. Accents were normalized and common negative contractions and apostrophe-less negations expanded. Ambiguous apostrophe suffixes were removed; `ain't` was retained as `aint`.
4. Scikit-learn English stop words were removed, except negations and selected sentiment words: aint, but, enough, neither, never, no, nobody, none, noone, nor, not, nothing, nowhere, only, too, very, well, without.
5. Labels were encoded as negative = `0` and positive = `1`.
6. `normalized_review` retains stop words for phrase analysis; `clean_review` removes them and may create artificial adjacent bigrams. Removing digits and punctuation loses ratings, emphasis, and emoticons.

## Split protocol

The cleaned dataset was split into 39,660 training and 9,916 test reviews using an 80/20 stratified split with `random_state=42`. This random split does not preserve the official movie separation and may overestimate performance on unseen movies. Fit TF-IDF and Mutual Information within each training fold during cross-validation, and use the test set only for final evaluation.
