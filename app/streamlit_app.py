"""Pick Five: Streamlit replay of held-out 2025 BWF singles tournament days.

Run: make app   (or: .venv/bin/python -m streamlit run app/streamlit_app.py)
Reads only results/pick_five_demo.json, so it needs no database.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / "results" / "pick_five_demo.json"
st.set_page_config(page_title="Pick Five", page_icon="🏸", layout="wide")


@st.cache_data
def load():
    return json.loads(DATA.read_text())


demo = load()
h = demo["headline"]
st.title("Pick Five")
st.markdown(
    f"Pick the five matches on a historical tournament day most likely to end in an **upset**, meaning "
    f"the lower-Elo player wins. On {h['eligible_slates']} held-out {h['season']} tournament days, Elo's five picks "
    f"caught **{h['elo_mean']:.2f}** upsets on average and the {h['model_name']} model caught "
    f"**{h['model_mean']:.2f}** (difference {h['difference']:+.2f}, 95% CI {h['difference_ci95'][0]:+.2f} to "
    f"{h['difference_ci95'][1]:+.2f}). Random picks would average {h['random_mean']:.2f}.")
st.caption(f"Replay of historical matches. Source: [{demo['source']['name']}]({demo['source']['url']}). "
           + demo["source"]["terms"])

slates = {f"{s['tournament']} · {s['date']} ({s['n_matches']} matches)": s for s in demo["slates"]}
label = st.selectbox("Choose a held-out tournament day", list(slates))
slate = slates[label]
key = slate["id"]
if st.session_state.get("slate") != key:
    st.session_state.update(slate=key, revealed=False, picks=set())

picks: set = st.session_state["picks"]
st.subheader(f"Pick five matches you think could end in an upset · {len(picks)} of 5")


def fmt_rec(r):
    return "—" if r is None else f"{r['wins']}-{r['losses']}"


for m in slate["matches"]:
    p = m["pre"]
    cols = st.columns([0.6, 4, 2.2, 2.2, 1.2])
    disabled = st.session_state["revealed"] or (m["id"] not in picks and len(picks) >= 5)
    checked = cols[0].checkbox("pick", key=f"{key}-{m['id']}", value=m["id"] in picks,
                               disabled=disabled, label_visibility="collapsed")
    if checked:
        picks.add(m["id"])
    else:
        picks.discard(m["id"])
    cols[1].markdown(f"**{p['underdog']}** (underdog, Elo {p['underdog_elo']})  \n"
                     f"vs {p['favorite']} (Elo favorite, {p['favorite_elo']})")
    cols[2].markdown(f"{m['discipline']} · {m['round']}  \nH2H meetings: {p['h2h_meetings']}")
    cols[3].markdown(f"Last 10: {fmt_rec(p['underdog_last10'])} vs {fmt_rec(p['favorite_last10'])}")
    if st.session_state["revealed"]:
        cols[4].markdown("🟢 **Upset**" if m["post"]["upset"] else "Favorite won")

c1, c2 = st.columns([1, 1])
if c1.button("Reveal results", disabled=len(picks) != 5 or st.session_state["revealed"], type="primary"):
    st.session_state["revealed"] = True
    st.rerun()
if c2.button("Reset picks"):
    for m in slate["matches"]:
        st.session_state.pop(f"{key}-{m['id']}", None)
    st.session_state.update(revealed=False, picks=set())
    st.rerun()

if st.session_state["revealed"]:
    ms = slate["matches"]
    you = sum(m["post"]["upset"] for m in ms if m["id"] in picks)
    a, b, c = st.columns(3)
    a.metric("You", f"{you} / 5")
    b.metric("Elo", f"{slate['elo_hits']} / 5")
    c.metric("My model", f"{slate['model_hits']} / 5")
    st.caption(f"This day had {slate['n_upsets']} upsets in {slate['n_matches']} matches.")
    table = pd.DataFrame([{
        "Match": f"{m['pre']['underdog']} vs {m['pre']['favorite']}", "Event": m["discipline"],
        "Upset?": "Yes" if m["post"]["upset"] else "No", "Winner": m["post"]["winner"],
        "You": "●" if m["id"] in picks else "", "Elo": "●" if m["elo_pick"] else "",
        "Model": "●" if m["model_pick"] else "",
        "Model P(upset)": m["pre"]["model_upset_prob"], "Elo P(upset)": m["pre"]["elo_upset_prob"],
    } for m in ms])
    st.dataframe(table, hide_index=True, use_container_width=True)
    e = slate["explain"]
    st.markdown(f"#### Why the model liked {e['dog_name']} over {e['fav_name']}")
    st.markdown(f"Model upset probability **{e['p_model']:.0%}** vs Elo's **{e['p_elo']:.0%}**"
                + ("" if e["in_elo_top5"] else ". Elo did not pick this match") + ". Pre-match facts:")
    for f in e["facts"]:
        st.markdown(f"- {f}")
