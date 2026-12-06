"""IMDb sentiment pattern discovery app.

Run from the repo root:  streamlit run app.py   (set ARTIFACTS=dev for the stubs)
"""

import ast
import json
from unittest import mock

import altair as alt
import pandas as pd
import streamlit as st
import wordcloud.wordcloud
from PIL import ImageFont
from wordcloud import WordCloud

import config
import inference
from patterns import is_filler, strength

st.set_page_config(page_title="Sentiment Pattern Discovery", page_icon=":material/insights:", layout="wide")

# Light CSS, only where the theme has no setting.
st.markdown("""<style>
/* Primary buttons: dark label on the light accent (the default white measures 2.15:1). */
[data-testid^="stBaseButton-primary"] { color: #0a0d14; }
/* Header: less empty space above the title, a title that fits two lines on a phone. */
[data-testid="stMainBlockContainer"] { padding-top: 2.5rem; }
[data-testid="stHeading"] h1 { font-size: 2.25rem; }
/* Tabs are the main navigation: body size instead of 14 px. */
[data-testid="stTab"] p { font-size: 1rem; }
</style>""", unsafe_allow_html=True)

DIRECTION_SCALE = alt.Scale(domain=["positive", "negative"], range=[config.POS_COLOR, config.NEG_COLOR])
DIRECTION_COLOR = {"Positive": config.POS_COLOR, "Negative": config.NEG_COLOR}
FONT = config.ROOT / "static" / "fonts" / "MonaSans-latin.woff2"

# Original example reviews, written for this app (not from the dataset).
EXAMPLES = {
    "Positive": "A warm, funny film with a lead performance I'll remember for years. The script is sharp, "
                "the pacing never drags, and the final scene earned every tear. One of the best things "
                "I've watched this year.",
    "Mixed": "The cinematography is gorgeous and the first hour is gripping, but the second half loses its "
             "nerve. A strong cast is stuck with flat dialogue, and the twist is easy to guess. Worth "
             "seeing once, not twice.",
    "Negative": "Two hours I won't get back. The plot makes no sense, the jokes fall flat, and the acting is "
                "wooden from start to finish. I kept checking my watch and hoping the ending would save "
                "it. It didn't.",
}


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


def hide_filler(df, column, key):
    """'Hide filler terms' toggle (on by default). Display only: never touches features or the model."""
    filler = df[column].map(is_filler)
    if st.toggle("Hide filler terms", value=True, key=key,
                 help=f"Hides {filler.sum():,} stop words and phrases made only of stop words. Negation and "
                      "sentiment words (not, no, very, but…) always stay. Display only: the model still "
                      "uses every term."):
        return df[~filler]
    return df


def direction_note():
    st.caption(":green[■] Positive  ·  :orange[■] Negative")


class _MonaSemiBold:
    """Stands in for PIL.ImageFont inside wordcloud, which opens its font by path at every size.

    Mona Sans is a variable font whose default instance is ExtraLight; this sets SemiBold.
    """
    TransposedFont = ImageFont.TransposedFont

    @staticmethod
    def truetype(*args, **kwargs):
        font = ImageFont.truetype(*args, **kwargs)
        font.set_variation_by_name("SemiBold")
        return font


@st.cache_data(show_spinner="Drawing word clouds…")
def _word_cloud(path, mtime, direction):
    """Word cloud of the top patterns of one direction, sized by MI, in Mona Sans."""
    patterns = pd.read_csv(path, **config.CSV_KW)
    top = patterns[(patterns.direction == direction) & ~patterns.feature.map(is_filler)].head(60)
    color = config.POS_COLOR if direction == "positive" else config.NEG_COLOR
    cloud = WordCloud(font_path=str(FONT), width=1000, height=520, mode="RGBA", background_color=None,
                      prefer_horizontal=1.0, min_font_size=26, max_words=60, margin=6,
                      color_func=lambda *args, **kwargs: color,
                      random_state=config.RANDOM_STATE)
    # The patch only lasts for this call, and the result is cached, so it runs once per patterns file.
    with mock.patch.object(wordcloud.wordcloud, "ImageFont", _MonaSemiBold):
        return cloud.generate_from_frequencies(dict(zip(top.feature, top.mi_score))).to_array()


def params_text(params):
    """"{'C': 1}" -> "C = 1". Anything unparseable is shown as stored."""
    try:
        return ", ".join(f"{k} = {v}" for k, v in ast.literal_eval(params).items())
    except (ValueError, SyntaxError, AttributeError):
        return params


def use_example(name):
    st.session_state.review = EXAMPLES[name]
    st.session_state.result = inference.predict(bundle, EXAMPLES[name])


try:
    bundle, bundle_error = get_bundle(), None
except Exception as error:  # show any load failure in the page instead of crashing it
    bundle, bundle_error = None, str(error)

# Header
st.title("Sentiment Pattern Discovery", anchor=False)
st.caption("Which words and phrases mark a positive or a negative IMDb review, "
           "found with TF-IDF features and mutual information.")
if config.IS_DEV:
    st.warning("Running on dev stub artifacts. Every number here is a wiring placeholder, not a result.",
               icon=":material/construction:")

tab_predict, tab_patterns, tab_results = st.tabs(["Predict", "Patterns explorer", "Model results"])

# 1. Predict, with the breakdown of what drove the prediction under the result
with tab_predict:
    if bundle is None:
        st.error(f"The model couldn't be loaded. {bundle_error}", icon=":material/error:")
    else:
        left, right = st.columns([3, 2], gap="large")
        with left:
            with st.form("predict", border=False):
                st.text_area("Movie review", height=200, key="review",
                             placeholder="Paste or type a review, e.g. “The acting was wonderful but the plot dragged.”")
                if st.form_submit_button("Analyze review", type="primary", icon=":material/search:"):
                    st.session_state.result = inference.predict(bundle, st.session_state.review)
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("Or try an example:", width="content")
                for name in EXAMPLES:
                    st.button(name, key=f"example_{name}", on_click=use_example, args=(name,))

        result = st.session_state.get("result")
        with right:
            if result is None:
                st.info("Enter a review and select **Analyze review**, or try one of the examples.",
                        icon=":material/edit_note:")
            elif result["status"] == "empty":
                if st.session_state.get("review", "").strip():
                    st.warning("No words are left after removing numbers, symbols and markup. "
                               "Enter a review with some words in it.", icon=":material/text_fields:")
                else:
                    st.warning("Enter a review first.", icon=":material/text_fields:")
            elif result["status"] == "unknown":
                st.warning("None of this review's words are in the model's vocabulary, "
                           "so there's nothing to base a prediction on.", icon=":material/help:")
            else:
                positive = result["label"] == 1
                label = config.LABELS[result["label"]]
                c1, c2 = st.columns([3, 2])  # the verdict needs room for "Negative" and its icon on one line
                with c1, st.container(border=True, height="stretch"):
                    st.caption("Predicted sentiment")
                    st.header(f":{'green' if positive else 'orange'}[{label}]", anchor=False,
                              icon=":material/thumb_up:" if positive else ":material/thumb_down:")
                if result["score_kind"] == "probability":
                    c2.metric("Confidence", f"{result['score']:{config.PCT_FMT}}", border=True, height="stretch")
                else:
                    c2.metric("Decision score", f"{result['score']:+.2f}", border=True, height="stretch",
                              help="Distance from the decision boundary. This model has no probabilities.")
                    st.caption("Below 0 means negative, above 0 positive. The further from 0, the surer the model.")
                st.caption(f"Based on {result['n_terms']:,} terms from the model's vocabulary found in this review.")
            if result and result.get("truncated"):
                st.caption(f"Only the first {inference.MAX_CHARS:,} characters were analyzed.")

        if result and result["status"] == "ok":
            if result["contributions"] is None:
                st.info("This model type has no per-word weights, so contributions can't be shown.",
                        icon=":material/info:")
            else:
                contrib = result["contributions"].assign(
                    direction=lambda d: d["contribution"].gt(0).map({True: "positive", False: "negative"}))
                with st.container(border=True):
                    st.subheader("What pushed the prediction", anchor=False)
                    s1, s2, _ = st.columns([2, 2, 3], gap="large", vertical_alignment="bottom")
                    n = s1.slider("Words per side", 3, 15, 8)
                    with s2:
                        contrib = hide_filler(contrib, "term", "filler_words")
                    pos = contrib[contrib.contribution > 0].nlargest(n, "contribution")
                    neg = contrib[contrib.contribution < 0].nsmallest(n, "contribution")
                    direction_note()
                    # One chart, one x-scale: bar lengths compare directly across the two sides.
                    both = pd.concat([pos, neg])
                    bars = alt.Chart(both).mark_bar(cornerRadiusEnd=3).encode(
                        x=alt.X("contribution:Q", title="← Pushes toward negative  ·  Pushes toward positive →",
                                axis=alt.Axis(tickCount=5)),
                        y=alt.Y("term:N", sort=alt.EncodingSortField("contribution", order="descending"), title=None,
                                axis=alt.Axis(labelOverlap=False, labelSeparation=0, labelLimit=180, labelPadding=6)),
                        color=alt.Color("direction:N", scale=DIRECTION_SCALE, legend=None),
                        tooltip=[alt.Tooltip("term:N", title="Term"),
                                 alt.Tooltip("contribution:Q", title="Contribution", format="+.3f")],
                    ).properties(height=alt.Step(22))
                    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#8a94a6").encode(x="x:Q")
                    st.altair_chart(bars + zero, width="stretch")
                    if pos.empty or neg.empty:
                        st.caption(f"No terms push toward {'positive' if pos.empty else 'negative'} in this review.")
                with st.expander("All terms in this review"):
                    st.dataframe(contrib.drop(columns="direction"), hide_index=True, width="stretch")

# 2. Patterns explorer
with tab_patterns:
    if not config.PATTERNS.exists():
        pending("Discovered patterns", "notebook 06")
    else:
        patterns = read_csv(config.PATTERNS, terms=True)
        # Two rows of two, so every option stays reachable at tablet width.
        r1 = st.columns(2, gap="large")
        direction = r1[0].segmented_control("Direction", ["All", "Positive", "Negative"], default="All", required=True)
        ngram = r1[1].segmented_control("Type", ["All", "Words", "Phrases"], default="All", required=True,
                                        help="Words are single terms; phrases are two-word terms (bigrams).")
        r2 = st.columns(2, gap="large", vertical_alignment="bottom")
        top_n = r2[0].slider("Top N by mutual information", 10, 100, 25, step=5)
        with r2[1]:
            view = hide_filler(patterns, "feature", "filler_patterns")
        if direction != "All":
            view = view[view.direction == direction.lower()]
        if ngram != "All":
            view = view[view.ngram == {"Words": "unigram", "Phrases": "bigram"}[ngram]]
        view = view.head(top_n)

        with st.container(border=True):
            st.subheader("Discovered patterns", anchor=False)
            table = view[["feature", "direction", "mi_score", "p_pos", "p_neg"]].assign(
                direction=lambda d: d.direction.str.capitalize(),
                strength=lambda d: strength(d.p_pos, d.p_neg))
            st.dataframe(
                table.style
                .format({"mi_score": "{:.4f}", "p_pos": f"{{:{config.PCT_FMT}}}",
                         "p_neg": f"{{:{config.PCT_FMT}}}", "strength": "×{:.1f}"})
                .map(lambda v: f"color: {DIRECTION_COLOR.get(v, 'inherit')}", subset=["direction"]),
                hide_index=True, width="stretch", height=35 * (min(len(table), 25) + 1) + 3,
                column_config={
                    "feature": st.column_config.TextColumn("Term"),
                    "direction": st.column_config.TextColumn("Direction"),
                    "mi_score": st.column_config.NumberColumn(
                        "MI", help="Mutual information: how much knowing whether a review contains the term "
                                   "tells about its sentiment (nats, training set)"),
                    "p_pos": st.column_config.NumberColumn("In positive",
                                                           help="Share of positive training reviews containing the term"),
                    "p_neg": st.column_config.NumberColumn("In negative",
                                                           help="Share of negative training reviews containing the term"),
                    "strength": st.column_config.NumberColumn(
                        "Strength", help="How many times more often the term appears in its own "
                                         "direction: the larger of In positive / In negative and its inverse"),
                })

        st.subheader("Word clouds", anchor=False)
        st.caption("The 60 strongest terms of each direction, sized by mutual information. Filler terms hidden.")
        w1, w2 = st.columns(2, gap="large")
        for col, direction, color, icon in ((w1, "positive", "green", "thumb_up"), (w2, "negative", "orange", "thumb_down")):
            with col, st.container(border=True):
                st.markdown(f"**:{color}[:material/{icon}: {direction.capitalize()}]**")
                st.image(_word_cloud(str(config.PATTERNS), config.PATTERNS.stat().st_mtime, direction))

# 3. Model results
with tab_results:
    best = bundle.best_config if bundle else {}
    if not config.EXPERIMENT_RESULTS.exists():
        pending("Experiment results", "the model training notebooks (04/05)")
    else:
        results = read_csv(config.EXPERIMENT_RESULTS).assign(model=lambda d: d["model"].map(config.model_name))
        metrics = [m for m in config.TEST_METRICS if m in results]
        n_vocab = len(bundle.vectorizer.vocabulary_) if bundle else int(results.n_features.max())
        selected, full = config.split_results(results, n_vocab)
        # The selected configuration is the CV choice saved with the model (best_model.pkl "config"),
        # never a re-ranking of the results. Its test scores come from the results row with that exact
        # model and feature set.
        best_model = config.model_name(best.get("model", "—"))
        best_row = results[(results.model == best_model) & (results.feature_set == best.get("feature_set"))]
        model_full = full[full.model == best_model]
        n_best = best.get("n_features")

        def fmt_features(n):
            return f"All {n:,}" if n >= n_vocab else f"{n:,}"

        # The model name gets a wider card so "Logistic Regression" fits at 1280 px.
        cols = st.columns([2, 1, 1, 1])
        cols[0].metric("Selected by cross-validation", best_model, border=True, height="stretch",
                       help="The configuration chosen by cross-validation, saved with the model in best_model.pkl.")
        cols[1].metric("All features" if n_best and n_best >= n_vocab else "Selected features (k)",
                       f"{n_best:,}" if n_best else "—", border=True, height="stretch")
        for col, m in zip(cols[2:], ["test_accuracy", "test_f1"]):
            score = best_row[m].iloc[0] if len(best_row) and m in best_row else None
            # A delta only makes sense when the selected run isn't itself the all-features run.
            delta = (f"{(score - model_full[m].iloc[0]) * 100:+.2f} pts vs all features"
                     if score is not None and len(model_full) and n_best and n_best < n_vocab else None)
            col.metric(config.metric_label(m), f"{score:{config.METRIC_FMT}}" if score is not None else "—",
                       delta=delta, delta_color="off", delta_arrow="off", border=True, height="stretch",
                       help="Held-out test set, which was never used for fitting or selection.")
        if not best:
            st.caption("The model bundle has no saved configuration, so none is shown as selected.")

        # Best MI run for the selected model, picked by CV F1 (the selection criterion), vs its all-features run.
        model_mi = selected[selected.model == best_model]
        if len(model_mi) and len(model_full) and "cv_f1_mean" in model_mi:
            mi_run, all_run = model_mi.loc[model_mi.cv_f1_mean.idxmax()], model_full.iloc[0]
            gap = f"{(mi_run.test_f1 - all_run.test_f1) * 100:+.2f}".replace("-", "−")
            with st.container(border=True):
                st.markdown(
                    f":material/insights: **Feature selection:** {best_model}'s best MI run (k = {mi_run.n_features:,}, "
                    f"by CV F1) scores **{gap} pts** test F1 vs all features and trains in "
                    f"**{mi_run[config.TRAIN_TIME]:.2f} s** instead of {all_run[config.TRAIN_TIME]:.2f} s.")

        left, right = st.columns([3, 2], gap="large")
        with left, st.container(border=True, height="stretch"):
            st.subheader("Performance by number of features", anchor=False)
            metric = st.selectbox("Metric", metrics, index=len(metrics) - 1, format_func=config.metric_label)
            if metric and len(results):
                # The all-features run is the last point of each line, on an "All" tick.
                ks = sorted(results.n_features.unique().tolist())
                lines = alt.Chart(results).mark_line(point=alt.OverlayMarkDef(size=60, filled=True)).encode(
                    x=alt.X("n_features:Q", scale=alt.Scale(type="log", domain=[ks[0] / 1.4, ks[-1] * 1.4]),
                            title="Features (k, log scale)",
                            axis=alt.Axis(values=ks, grid=False,
                                          labelExpr=f"datum.value >= {n_vocab} ? 'All' : format(datum.value, ',d')")),
                    y=alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False), title=config.metric_label(metric),
                            axis=alt.Axis(format=".0%", tickCount=5)),
                    color=alt.Color("model:N", title=None, legend=alt.Legend(orient="top", labelLimit=0)),
                    shape=alt.Shape("model:N", legend=None),
                    tooltip=[alt.Tooltip("model:N", title="Model"),
                             alt.Tooltip("n_features:Q", title="Features", format=",d"),
                             alt.Tooltip(f"{metric}:Q", title=config.metric_label(metric), format=config.METRIC_FMT),
                             alt.Tooltip(f"{config.TRAIN_TIME}:Q", title="Training time (s)", format=".2f")],
                )
                st.altair_chart(lines.properties(height=300), width="stretch")
                st.caption(f"Held-out test set. “All” is each model on all {n_vocab:,} features (no selection).")
        with right, st.container(border=True, height="stretch"):
            st.subheader("Confusion matrix", anchor=False)
            if config.CONFUSION_MATRIX.exists():
                cm = json.loads(config.CONFUSION_MATRIX.read_text(encoding="utf-8"))
                names = [config.LABELS[label] for label in cm["labels"]]
                cells = pd.DataFrame([{"Actual": names[i], "Predicted": names[j], "count": v}
                                      for i, row in enumerate(cm["matrix"]) for j, v in enumerate(row)])
                base = alt.Chart(cells).encode(x=alt.X("Predicted:N", sort=names, axis=alt.Axis(labelAngle=0)),
                                               y=alt.Y("Actual:N", sort=names))
                # Dark text on the bright cells, light text on the dark ones (both above 4.5:1).
                bright = alt.datum.count > max(map(max, cm["matrix"])) / 2
                st.altair_chart(
                    (base.mark_rect(cornerRadius=4).encode(color=alt.Color(
                        "count:Q", scale=alt.Scale(range=["#131824", "#5ab9fc"]), legend=None),
                        tooltip=["Actual", "Predicted", alt.Tooltip("count:Q", format=",d")])
                     + base.mark_text(fontSize=16, fontWeight=500).encode(
                         text=alt.Text("count:Q", format=",d"),
                         color=alt.condition(bright, alt.value("#0a0d14"), alt.value("#e9edf3"))))
                    .properties(height=300), width="stretch")
                st.caption(f"Selected model on the {sum(map(sum, cm['matrix'])):,} test reviews.")
            else:
                st.caption("Comes from notebook 06 (selected model on the test set).")

        with st.container(border=True):
            st.subheader("All experiments", anchor=False)
            table = pd.DataFrame({
                "Model": results.model,
                "Features": results.n_features.map(fmt_features),
                "Parameters": results.params.map(params_text),
                "Test F1": results.test_f1,
                "Test accuracy": results.test_accuracy,
                "CV F1": [f"{m:.2%} ± {s * 100:.2f}" for m, s in zip(results.cv_f1_mean, results.cv_f1_std)],
                "Training time (s)": results[config.TRAIN_TIME],
                "Selected by CV": results.is_best_by_cv,
            })
            st.dataframe(table.style.format({"Test F1": f"{{:{config.METRIC_FMT}}}",
                                             "Test accuracy": f"{{:{config.METRIC_FMT}}}",
                                             "Training time (s)": "{:.2f}"}),
                         hide_index=True, width="stretch", height=35 * (len(table) + 1) + 3,
                         column_config={
                             "CV F1": st.column_config.TextColumn(
                                 "CV F1", help="5-fold cross-validation on the training set: mean ± standard "
                                               "deviation in points"),
                             "Selected by CV": st.column_config.CheckboxColumn("Selected by CV")})
            with st.expander("Cross-validation detail"):
                cv_cols = [c for c in results if c.startswith("cv_") and config.is_metric(c)]
                cv = results[["model", "n_features", *cv_cols]].assign(n_features=results.n_features.map(fmt_features))
                st.dataframe(cv.style.format({c: f"{{:{config.METRIC_FMT}}}" for c in cv_cols}),
                             hide_index=True, width="stretch",
                             column_config={"model": "Model", "n_features": "Features",
                                            **{c: config.metric_label(c) for c in cv_cols}})
