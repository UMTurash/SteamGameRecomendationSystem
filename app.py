"""Streamlit front end. Run the pipeline first (main.py or scripts 1-7), then:  streamlit run app.py"""
import json
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from advisor_core import *   # noqa: E402

st.set_page_config(page_title="Steam Game Advisor", page_icon="🎮", layout="wide")
try:
    A = st.cache_resource(load_artifacts)()
except FileNotFoundError as e:
    st.error(str(e)); st.stop()

prep, D = A["prep"], DEFAULT_GAME
CSV_M, CSV_C, CSV_R = MODEL_OUT / "csv", CLUSTER_OUT / "csv", RULES_OUT / "csv"
st.title("🎮 Steam Game Advisor")
st.caption("DS341 Data Mining. Uses only information known **before release**. A 'hit' = 100,000+ estimated owners (SteamSpy ranges).")
t1, t2, t3, t4 = st.tabs(["🔮 Advisor", "🧩 Segments", "🔗 Rules", "📊 Model results"])

with t1:
    a, b, c = st.columns(3)
    with a:
        st.markdown("**Store page**")
        price = st.number_input("Price (USD, 0 = free)", 0.0, 100.0, D["price"], 0.5)
        month = st.slider("Release month", 1, 12, D["month"])
        age = st.selectbox("Required age", [0, 13, 17, 18])
        words = st.slider("Description length (words)", 0, 800, D["desc_words"])
        shots = st.slider("Screenshots", 0, 40, D["screenshots"])
        movies = st.slider("Trailers", 0, 10, D["movies"])
    with b:
        st.markdown("**Platforms & reach**")
        win = st.checkbox("Windows", True); mac = st.checkbox("macOS"); lin = st.checkbox("Linux")
        langs = st.slider("Supported languages", 1, 30, D["language_count"])
        audio = st.slider("Full-audio languages", 0, 15, D["audio_count"])
        web = st.checkbox("Website", True); surl = st.checkbox("Support URL", True); mail = st.checkbox("Support email", True)
    with c:
        st.markdown("**Content & studio**")
        genres = st.multiselect("Genres", prep["genre_tokens"], default=[x for x in D["genres"] if x in prep["genre_tokens"]])
        cats = st.multiselect("Categories", prep["cat_tokens"], default=[x for x in D["categories"] if x in prep["cat_tokens"]])
        dev_n = st.number_input("Developer's previous games", 0, 500, 0)
        dev_h = st.number_input("...of which hits (100k+)", 0, int(max(dev_n, 0)), 0)
        selfpub = st.checkbox("Self-published", True)
        pub_n = pub_h = 0
        if not selfpub:
            pub_n = st.number_input("Publisher's previous games", 0, 2000, 0)
            pub_h = st.number_input("...of which hits ", 0, int(max(pub_n, 0)), 0)
    game = dict(
        price=price, month=month, required_age=age, windows=int(win), mac=int(mac), linux=int(lin),
        language_count=langs, audio_count=audio, screenshots=shots, movies=movies, desc_words=words,
        has_website=int(web), has_support_url=int(surl), has_support_email=int(mail),
        genres=genres, categories=cats, dev_games=dev_n, dev_hits=dev_h,
        self_published=int(selfpub), pub_games=pub_n, pub_hits=pub_h,
    )

    game_sig = json.dumps(game, sort_keys=True, default=str)
    if st.session_state.get("_whatif_game_sig") != game_sig:
        st.session_state["_whatif_game_sig"] = game_sig
        st.session_state["whatif_blacklist"] = []
    blacklist: list[str] = st.session_state.setdefault("whatif_blacklist", [])

    st.divider()
    fc1, fc2, fc3 = st.columns([1.2, 1.2, 1.0])
    min_ants = 2 if fc1.checkbox("Require at least 2 antecedents (combinations)", value=False) else 1
    diversify = fc2.checkbox("Diversify repeating antecedents", value=True)
    top_n = fc3.slider("Max rules to show", 1, 15, 5)

    r = full_report(game, A, min_antecedents=min_ants, diversify_rules=diversify, top_rules=top_n)
    advice = what_if(game, A, excluded_changes=blacklist)
    seg = r["segment_row"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Model hit score", f"{r['score'] * 100:.1f}%", f"ranks above {r['percentile']:.0f}% of the newest games")
    m1.progress(min(max(r["percentile"] / 100, 0.0), 1.0))
    m1.caption("A ranking score from a class-balanced Logistic Regression, not a guaranteed probability.")
    m2.metric("Your segment", f"Segment {r['segment']}", f"hit rate {seg['high_ownership'] * 100:.1f}%")
    m2.caption(f"{seg['share_pct']:.1f}% of games | median price ${seg['median_price']:.2f} | typical genres: {seg['top_genres']}")
    m3.metric("Segments found", f"{len(A['profiles'])}", "k chosen by silhouette")

    st.subheader("What could move your rank (model re-score, one change at a time)")
    if advice:
        adv = pd.DataFrame(advice)
        adv["rank after change"] = adv["new_percentile"].map(lambda v: f"above {v:.0f}% of games")
        adv["gain (percentile pts)"] = adv["gain_points"].round(1)
        st.dataframe(adv[["change", "rank after change", "gain (percentile pts)"]], hide_index=True, width="stretch")

        dc1, dc2 = st.columns([3, 1])
        to_remove = dc1.selectbox(
            "Temporarily hide a suggestion (auto-resets if you change any game input)",
            options=[item["change"] for item in advice],
            key="whatif_remove_select",
        )
        if dc2.button("Hide suggestion", key="whatif_remove_btn", width="stretch"):
            if to_remove not in st.session_state["whatif_blacklist"]:
                st.session_state["whatif_blacklist"].append(to_remove)
                st.rerun()
    else:
        st.write("No single change moves the score by 1+ percentile points.")

    if blacklist:
        st.caption(f"Temporarily hidden ({len(blacklist)}): {', '.join(blacklist)}")
        if st.button("Restore hidden suggestions", key="whatif_restore_btn"):
            st.session_state["whatif_blacklist"] = []
            st.rerun()

    st.caption("These are associations learned from past games, not proof that a change causes more owners.")
    st.subheader("Association rules matching your game")
    if r["rules"].empty:
        if min_ants >= 2:
            st.write("No mined rule with at least 2 antecedents matches this game setup.")
        else:
            st.write("No mined rule matches (above the support / confidence / lift thresholds).")
    else:
        cols = ["antecedents_str"] + (["consequents_str"] if "consequents_str" in r["rules"].columns else []) + ["confidence", "lift", "support"]
        rename_map = {"antecedents_str": "if your game has...", "consequents_str": "then..."}
        rr = r["rules"][cols].rename(columns=rename_map)
        st.dataframe(rr.round(3), hide_index=True, width="stretch")
    st.info("Educational model. Labels come from SteamSpy estimates. Developers with no track record are scored cautiously, so do not use this to decide funding for small studios.")

with t2:
    st.subheader("Segments (K-Means, shown in PCA space)")
    pts = pd.read_csv(CSV_C / "pca_points.csv"); pts["cluster"] = "Segment " + pts["cluster"].astype(str)
    st.scatter_chart(pts, x="x", y="y", color="cluster", size=8)
    st.dataframe(A["profiles"].round(3), width="stretch")
    st.caption("Segments are built without the hit label; the hit rate only describes them. k was chosen by silhouette.")
    kp = CSV_C / "k_selection_metrics.csv"
    if kp.exists():
        st.dataframe(pd.read_csv(kp), hide_index=True)

with t3:
    st.subheader("Association rules (FP-Growth)")
    rp = RULES_OUT / "csv" / "association_rules.csv"
    if rp.exists():
        R = pd.read_csv(rp)
        if R.empty:
            st.write("No rules above the thresholds.")
        else:
            c1, c2, c3 = st.columns(3)
            ml = c1.slider("Min lift", 1.0, float(max(R["lift"].max(), 1.5)), 1.25, 0.05)
            mc = c2.slider("Min confidence", 0.0, 1.0, 0.35, 0.05)
            q = c3.text_input("Search items (e.g. cat:Multi-player)")
            V = R[(R["lift"] >= ml) & (R["confidence"] >= mc)]
            if q:
                V = V[(V["antecedents_str"] + " " + V["consequents_str"]).str.contains(q, case=False, regex=False)]
            st.write(f"{len(V)} rules"); st.dataframe(V.round(3), hide_index=True, width="stretch")
    st.caption("Lift > 1 = the items co-occur more than chance. Tags are used only here: they are voted after release, so never in the prediction model.")

with t4:
    st.subheader("Test-set comparison (newest 20% of games)")
    mc_ = CSV_M / "model_comparison.csv"
    if mc_.exists():
        M = pd.read_csv(mc_); st.dataframe(M, hide_index=True, width="stretch"); st.bar_chart(M.set_index("model")[["f1", "pr_auc"]])
    st.caption("The baseline predicts 'not a hit' for everything: decent accuracy, F1 = 0. That is why we use F1 and PR-AUC.")
    for name, cap in [("model_pr_curves.png", "PR curves (test) and the validation-based threshold choice"), ("feature_importance.png", "What drives the model"),
                      ("confusion_matrices.png", "Confusion matrices")]:
        p = MODEL_OUT / "artifacts" / name
        if p.exists():
            st.image(str(p), caption=cap)
    for f, title in [("ablation_history.csv", "Does developer/publisher history help? (RF PR-AUC)"), ("model_cv.csv", "Time-series cross-validation")]:
        if (CSV_M / f).exists():
            st.markdown(f"**{title}**"); st.dataframe(pd.read_csv(CSV_M / f), hide_index=True)
