"""IMDb sentiment pattern discovery app.

Run from the repo root:  streamlit run app.py   (set ARTIFACTS=dev for the stubs)
"""

import json

import altair as alt
import pandas as pd
import streamlit as st

import config
import inference
from patterns import is_filler, strength

st.set_page_config(page_title="Sentiment Pattern Discovery", page_icon=":material/insights:", layout="wide")

DIRECTION_SCALE = alt.Scale(domain=["positive", "negative"], range=[config.POS_COLOR, config.NEG_COLOR])


@st.cache_resource(show_spinner="Loading model…")
def get_bundle():
    return inference.load_bundle()


@st.cache_data
def _read_csv(path, mtime, terms):
    return pd.read_csv(path, **(config.CSV_KW if terms else {}))


def read_csv(path, terms=False):
    """Cached read that refreshes when the file changes (e.g. notebook 06 rerun).

    terms=True for files with a vocabulary column, so the term "nan" stays a string.
    """
    return _read_csv(path, path.stat().st_mtime, terms)


def pending(what, source):
    st.info(f"**{what}** isn't available yet. It comes from {source}.", icon=":material/hourglass_empty:")


def direction_bars(df, value, label, top):
    """Horizontal bars, green for positive and orange for negative.

    A fixed band height (Step) keeps every bar tall enough for its label, and
    labelOverlap=False stops Vega from dropping labels it thinks collide.
    """
    rates = [alt.Tooltip(f"{c}:Q", title=t, format=config.PCT_FMT)
             for c, t in (("p_pos", "In positive"), ("p_neg", "In negative")) if c in df]
    return alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X(f"{value}:Q", title=label, axis=alt.Axis(tickCount=5)),
        y=alt.Y("term:N", sort=alt.EncodingSortField(value, order="descending" if top else "ascending"), title=None,
                axis=alt.Axis(labelOverlap=False, labelSeparation=0, labelLimit=180, labelPadding=6)),
        color=alt.Color("direction:N", scale=DIRECTION_SCALE, legend=None),
        tooltip=[alt.Tooltip("term:N"), alt.Tooltip(f"{value}:Q", format=".4f"), *rates],
    ).properties(height=alt.Step(26))


def hide_filler(df, column, key):
    """'Hide filler terms' toggle (on by default). Display only: never touches features or the model."""
    if not st.toggle("Hide filler terms", value=True, key=key,
                     help="Hides stop words and bigrams made only of stop words. Negation and sentiment "
                          "words (not, no, very, but…) always stay."):
        return df
    filler = df[column].map(is_filler)
    st.caption(f"{filler.sum():,} hidden. Display only: the model still uses every term.")
    return df[~filler]


def metric_label(column):
    """accuracy -> Accuracy, f1 -> F1, f1_macro -> F1 macro."""
    return column.replace("_", " ").capitalize()


def direction_note():
    st.caption(":green[■] Positive  ·  :orange[■] Negative")


try:
    bundle, bundle_error = get_bundle(), None
except Exception as error:  # show any load failure in the page instead of crashing it
    bundle, bundle_error = None, str(error)

# Header
st.title("Sentiment Pattern Discovery")
st.caption("Which words and phrases mark a positive or a negative IMDb review, "
           "found with TF-IDF features and mutual information.")
if config.IS_DEV:
    st.warning("Running on dev stub artifacts. Every number here is a wiring placeholder, not a result.",
               icon=":material/construction:")

tab_predict, tab_words, tab_patterns, tab_results = st.tabs(
    ["Predict", "Influential words", "Patterns explorer", "Model results"])

# 1. Predict
with tab_predict:
    if bundle is None:
        st.error(f"The model couldn't be loaded. {bundle_error}", icon=":material/error:")
    else:
        left, right = st.columns([3, 2], gap="large")
        with left, st.form("predict", border=False):
            text = st.text_area("Movie review", height=240,
                                placeholder="Paste or type a review, e.g. “The acting was wonderful but the plot dragged.”")
            if st.form_submit_button("Analyze review", type="primary", icon=":material/search:"):
                st.session_state.result = inference.predict(bundle, text)

        result = st.session_state.get("result")
        with right:
            if result is None:
                st.info("Enter a review and select **Analyze review** to see its predicted sentiment.",
                        icon=":material/edit_note:")
            elif result["status"] == "empty":
                st.warning("Nothing is left after cleaning. Enter a review with some words in it.",
                           icon=":material/text_fields:")
            elif result["status"] == "unknown":
                st.warning("None of this review's words are in the model's vocabulary, "
                           "so there's nothing to base a prediction on.", icon=":material/help:")
            else:
                label = config.LABELS[result["label"]]
                st.badge(label, color="green" if result["label"] == 1 else "red",
                         icon=":material/thumb_up:" if result["label"] == 1 else ":material/thumb_down:")
                c1, c2 = st.columns(2)
                c1.metric("Predicted sentiment", label, border=True)
                if result["score_kind"] == "probability":
                    c2.metric("Confidence", f"{result['score']:{config.PCT_FMT}}", border=True)
                else:
                    c2.metric("Decision score", f"{result['score']:+.2f}", border=True,
                              help="Distance from the decision boundary. This model has no probabilities.")
                st.metric("Known terms used", f"{result['n_terms']:,}", border=True,
                          help="Selected features found in this review after cleaning.")
                if result["contributions"] is not None:
                    terms = result["contributions"]
                    if st.session_state.get("filler_words", True):  # same rule and toggle as Influential words
                        terms = terms[~terms.term.map(is_filler)]
                    with st.container(border=True):
                        st.markdown("**Strongest terms in this review**")
                        t1, t2 = st.columns(2)
                        for col, side, color, title in (
                                (t1, terms[terms.contribution > 0].nlargest(3, "contribution"), "green", "Toward positive"),
                                (t2, terms[terms.contribution < 0].nsmallest(3, "contribution"), "orange", "Toward negative")):
                            col.caption(title)
                            col.markdown(" ".join(f":{color}-badge[{t}]" for t in side.term) or "—")
                        st.caption("Full breakdown in the **Influential words** tab.")
            if result and result.get("truncated"):
                st.caption(f"Only the first {inference.MAX_CHARS:,} characters were analyzed.")

# 2. Influential words
with tab_words:
    result = st.session_state.get("result")
    if bundle is None:
        st.error(f"The model couldn't be loaded. {bundle_error}", icon=":material/error:")
    elif not result or result["status"] != "ok":
        st.info("Analyze a review on the **Predict** tab to see which of its words drove the prediction.",
                icon=":material/arrow_back:")
    elif result["contributions"] is None:
        st.info("This model type has no per-word weights, so contributions can't be shown.",
                icon=":material/info:")
    else:
        contrib = result["contributions"].assign(
            direction=lambda d: d["contribution"].gt(0).map({True: "positive", False: "negative"}))
        s1, s2 = st.columns([3, 1], gap="large")
        n = s1.slider("Words per side", 5, 20, 10)
        with s2:
            contrib = hide_filler(contrib, "term", "filler_words")
        pos = contrib[contrib.contribution > 0].nlargest(n, "contribution")
        neg = contrib[contrib.contribution < 0].nsmallest(n, "contribution")
        with st.container(border=True):
            st.subheader("What pushed the prediction")
            direction_note()
            # One chart, one x-scale: bar lengths compare directly across the two sides.
            both = pd.concat([pos, neg])
            zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#8a94a6").encode(x="x:Q")
            st.altair_chart(direction_bars(both, "contribution", "Contribution (TF-IDF × weight)", True) + zero,
                            width="stretch")
            if pos.empty or neg.empty:
                st.caption(f"No terms push toward {'positive' if pos.empty else 'negative'} in this review.")
        with st.expander("All terms in this review"):
            st.dataframe(contrib.drop(columns="direction"), hide_index=True, width="stretch")

# 3. Patterns explorer
with tab_patterns:
    if not config.PATTERNS.exists():
        pending("Discovered patterns", "notebook 06, once the TF-IDF and MI artifacts arrive")
    else:
        patterns = read_csv(config.PATTERNS, terms=True)
        f1, f2, f3, f4 = st.columns([1.25, 1.25, 1.5, 1], gap="medium")
        direction = f1.segmented_control("Direction", ["All", "positive", "negative"], default="All")
        ngram = f2.segmented_control("Type", ["All", "unigram", "bigram"], default="All")
        top_n = f3.slider("Top N by mutual information", 10, 100, 25, step=5)
        with f4:
            view = hide_filler(patterns, "feature", "filler_patterns")
        if direction and direction != "All":
            view = view[view.direction == direction]
        if ngram and ngram != "All":
            view = view[view.ngram == ngram]
        view = view.head(top_n)

        left, right = st.columns([2, 3], gap="large")
        with left, st.container(border=True):
            st.subheader("Top patterns")
            direction_note()
            st.altair_chart(direction_bars(view.rename(columns={"feature": "term"}), "mi_score",
                                           "Mutual information", True), width="stretch")
        with right, st.container(border=True):
            st.subheader("Pattern table")
            # Type is left out: the filter above sets it and bigrams contain a space.
            table = view[["feature", "direction", "mi_score", "p_pos", "p_neg"]].assign(
                strength=lambda d: strength(d.p_pos, d.p_neg))
            st.dataframe(
                table.style.format({"mi_score": "{:.4f}", "p_pos": f"{{:{config.PCT_FMT}}}",
                                    "p_neg": f"{{:{config.PCT_FMT}}}", "strength": "×{:.1f}"}),
                hide_index=True, width="stretch", height=35 * (min(len(table), 25) + 1) + 3,
                column_config={
                    "feature": st.column_config.TextColumn("Term", width=130),
                    "direction": st.column_config.TextColumn("Direction", width=85),
                    "mi_score": st.column_config.NumberColumn("MI", width=70),
                    "p_pos": st.column_config.NumberColumn("In positive", width=90,
                                                           help="Share of positive training reviews containing the term"),
                    "p_neg": st.column_config.NumberColumn("In negative", width=90,
                                                           help="Share of negative training reviews containing the term"),
                    "strength": st.column_config.NumberColumn(
                        "Strength", width=80, help="How many times more often the term appears in its own "
                                                   "direction: the larger of In positive / In negative and its inverse"),
                })

        st.subheader("Word clouds")
        w1, w2 = st.columns(2, gap="large")
        for col, name, title in ((w1, "wordcloud_positive.png", "Positive"), (w2, "wordcloud_negative.png", "Negative")):
            with col, st.container(border=True):
                path = config.FIGURES_DIR / name
                if path.exists():
                    st.image(str(path), caption=None)
                else:
                    st.caption(f"{title} word cloud comes from notebook 06.")

# 4. Model results
with tab_results:
    best = bundle.best_config if bundle else {}
    if not config.EXPERIMENT_RESULTS.exists():
        pending("Experiment results", "the model training notebooks (04/05)")
    else:
        results = read_csv(config.EXPERIMENT_RESULTS).assign(model=lambda d: d["model"].map(config.model_name))
        metrics = [c for c in results.select_dtypes("number").columns if config.is_metric(c)]
        n_vocab = len(bundle.vectorizer.vocabulary_) if bundle and hasattr(bundle.vectorizer, "vocabulary_") else None
        by_k, baseline = config.split_results(results, n_vocab)
        # The selected configuration comes from best_config.json (the CV choice), never from re-ranking results.
        # Its scores: values stored in best_config.json, else the results row with that exact model and k.
        best_model, best_k = config.model_name(best.get("model", "—")), best.get("k")
        best_row = by_k[(by_k.model == best_model) & (by_k.k == best_k)]
        base_row = baseline[baseline.model == best_model]

        def best_score(m):
            return best[m] if m in best else (best_row[m].iloc[0] if len(best_row) else None)

        # The model name gets a wider card so "Logistic Regression" fits at 1280 px.
        cols = st.columns([2] + [1] * (1 + min(len(metrics), 2)))
        cols[0].metric("Selected by cross-validation", best_model, border=True, height="stretch",
                       help="Read from best_config.json, the configuration chosen by cross-validation.")
        cols[1].metric("Features (k)", f"{best_k:,}" if isinstance(best_k, int) else "—", border=True,
                       height="stretch")
        for col, m in zip(cols[2:], metrics):
            score = best_score(m)
            delta = (f"{(score - base_row[m].iloc[0]) * 100:+.2f} pts vs all features"
                     if score is not None and len(base_row) else None)
            col.metric(metric_label(m), f"{score:{config.METRIC_FMT}}" if score is not None else "—",
                       delta=delta, delta_color="off", delta_arrow="off", border=True, height="stretch")
        if not best:
            st.caption("models/best_config.json is missing, so no configuration is shown as selected.")

        left, right = st.columns([3, 2], gap="large")
        with left, st.container(border=True):
            st.subheader("Performance by number of features")
            metric = st.selectbox("Metric", metrics, format_func=metric_label) if metrics else None
            if metric:
                tips = lambda cols: [alt.Tooltip(c, format=config.METRIC_FMT) if c in metrics else c for c in cols]
                ks = sorted(by_k.k.unique().tolist())
                lines = alt.Chart(by_k).mark_line(point=True).encode(
                    x=alt.X("k:Q", scale=alt.Scale(type="log", domain=[ks[0] / 1.4, ks[-1] * 1.4]),
                            title="Selected features (k, log scale)",
                            axis=alt.Axis(values=ks, format=",d", grid=False)),
                    y=alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False), title=metric_label(metric),
                            axis=alt.Axis(format=config.METRIC_FMT)),
                    color=alt.Color("model:N", title="Model", legend=alt.Legend(orient="bottom", labelLimit=0)),
                    tooltip=tips(by_k.columns),
                )
                if len(baseline):
                    lines += alt.Chart(baseline).mark_rule(
                        strokeDash=[5, 4], strokeWidth=1.5).encode(
                        y=f"{metric}:Q", color="model:N", tooltip=tips(baseline.columns))
                    lines += alt.Chart(baseline).mark_text(align="right", dy=-8, fontSize=12).encode(
                        x=alt.datum(ks[-1] * 1.4), y=f"{metric}:Q", color="model:N",
                        text=alt.value("All features"))
                st.altair_chart(lines.properties(height=320), width="stretch")
                if len(baseline):
                    st.caption("Dashed line: the same model trained on all features (no selection).")
        with right, st.container(border=True):
            st.subheader("Confusion matrix")
            if config.CONFUSION_MATRIX.exists():
                cm = json.loads(config.CONFUSION_MATRIX.read_text(encoding="utf-8"))
                names = [config.LABELS[label] for label in cm["labels"]]
                cells = pd.DataFrame([{"Actual": names[i], "Predicted": names[j], "count": v}
                                      for i, row in enumerate(cm["matrix"]) for j, v in enumerate(row)])
                base = alt.Chart(cells).encode(x=alt.X("Predicted:N", sort=names, axis=alt.Axis(labelAngle=0)),
                                               y=alt.Y("Actual:N", sort=names))
                st.altair_chart(
                    (base.mark_rect(cornerRadius=4).encode(color=alt.Color(
                        "count:Q", scale=alt.Scale(range=["#131824", "#5ab9fc"]), legend=None))
                     + base.mark_text(fontSize=16, color="#e9edf3").encode(text="count:Q"))
                    .properties(height=260), width="stretch")
            else:
                st.caption("Comes from the model evaluation notebook (05).")

        with st.container(border=True):
            st.subheader("All experiments")
            k_num = pd.to_numeric(results.k, errors="coerce")
            table = results.assign(k=[f"{int(k):,}" if k == k and (not n_vocab or k < n_vocab) else "All features"
                                      for k in k_num])
            time_cols = [c for c in results.columns if "time" in c.lower()]
            st.dataframe(table.style.format({**{m: f"{{:{config.METRIC_FMT}}}" for m in metrics},
                                             **{c: "{:.3f}" for c in time_cols}}),
                         hide_index=True, width="stretch",
                         column_config={"model": "Model", "k": "Features (k)",
                                        **{m: metric_label(m) for m in metrics},
                                        **{c: "Training time (s)" for c in time_cols}})
