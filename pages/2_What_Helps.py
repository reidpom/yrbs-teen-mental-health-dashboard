import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import setup, caveat, table, students, style, BLUE, ORANGE, NAVY, MUTED, SOCIAL_ORDER

setup("What helps", "🌱")
st.title("🌱 What helps")
st.write("Some everyday things go with much lower sadness: sleeping enough, feeling close to people at school, staying active. "
         "Next to them, how much a student scrolls tells you less.")

s = students()
yr = st.radio("Survey year", [2023, 2025], horizontal=True, key="help_yr")
v = s[s.year == yr]

# ---- with vs without each factor
st.subheader("Sad or hopeless, with and without each factor")
FACT = [("sleep8", "Sleeps 8+ hours"), ("close_school", "Close to people at school"), ("active5", "Active 5+ days a week"),
        ("sports", "Plays on a sports team"), ("parents_know", "Parents know where they are")]
rows = []
for col, label in FACT:
    k = v[v[col].notna()]
    rows.append({"factor": label, "with": k.sad[k[col] == 1].mean(), "without": k.sad[k[col] == 0].mean(), "share": (k[col] == 1).mean()})
f = pd.DataFrame(rows).assign(gap=lambda x: x.without - x["with"]).sort_values("gap")
fig = go.Figure()
fig.add_bar(name="Without it", y=f.factor, x=f.without, orientation="h", marker_color="#B9C9DE",
            text=[f"{x:.0%}" for x in f.without], textposition="outside")
fig.add_bar(name="With it", y=f.factor, x=f["with"], orientation="h", marker_color=BLUE,
            text=[f"{x:.0%}" for x in f["with"]], textposition="outside", customdata=f.share,
            hovertemplate="%{y}<br>%{x:.0%} sad<br>%{customdata:.0%} of students have it<extra></extra>")
fig.update_xaxes(tickformat=".0%", range=[0, 0.7], title="Felt sad or hopeless")
fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.08, x=0), bargap=0.25)
st.plotly_chart(style(fig, 400), width="stretch")
top = f.iloc[-1]
st.caption(f"Biggest gap in {yr}: **{top.factor.lower()}**, {top.without:.0%} sad without it vs {top['with']:.0%} with it. "
           "Unweighted shares of students, as in our slides.")

# ---- sleep x social media
st.subheader("Sleep or screen time: which tells you more?")
st.write("Each square is the share of students who felt sad or hopeless, for one mix of sleep and social media use. "
         "Read across a row to change screen time; read down a column to change sleep.")
SOC = {"Once a day or less": [1, 2, 3, 4, 5], "Several times a day": [6], "About once an hour": [7], "More than once an hour": [8]}
SLP = ["4 or less", "5", "6", "7", "8", "9", "10 or more"]
SLP_G = {"5 or less": ["4 or less", "5"], "6": ["6"], "7": ["7"], "8 or more": ["8", "9", "10 or more"]}
z, n = [], []
for sg, sl in SLP_G.items():
    zr, nr = [], []
    for _, codes in SOC.items():
        m = v.sleep.isin(sl) & v.social_code.isin(codes)
        zr.append(v.sad[m].mean() if m.sum() >= 30 else np.nan); nr.append(int(m.sum()))
    z.append(zr); n.append(nr)
fig = go.Figure(go.Heatmap(z=z, x=list(SOC), y=[f"{k} hours" for k in SLP_G], customdata=n, colorscale="Reds", zmin=0.15, zmax=0.65,
                           text=[[f"{x:.0%}" if x == x else "" for x in r] for r in z], texttemplate="%{text}", textfont=dict(size=15),
                           hovertemplate="Sleep: %{y}<br>Social media: %{x}<br>%{z:.0%} sad · %{customdata:,} students<extra></extra>",
                           colorbar=dict(title="Sad", tickformat=".0%")))
fig.update_xaxes(title="How often they use social media", showgrid=False); fig.update_yaxes(title="Sleep on school nights", showgrid=False)
st.plotly_chart(style(fig, 380), width="stretch")

hv = v[(v.social_code == 8) & (v.sleep8 == 1)]; lt = v[(v.social_code <= 5) & (v.sleep8 == 0)]
c = st.columns(3)
c[0].metric("Heavy users, 8+ hrs sleep", f"{hv.sad.mean():.1%}", f"sad · {len(hv):,} students", delta_color="off", delta_arrow="off",
            help="More than once an hour on social media, 8 or more hours of sleep on school nights")
c[1].metric("Light users, less sleep", f"{lt.sad.mean():.1%}", f"sad · {len(lt):,} students", delta_color="off", delta_arrow="off",
            help="About once a day or less on social media, under 8 hours of sleep")
c[2].metric("Heavy users who sleep 8+", f"{(v[v.social_code == 8].sleep8 == 1).mean():.0%}", "of all heaviest users", delta_color="off", delta_arrow="off")
st.info("A heavy user who sleeps well is **less** often sad than a light user who doesn't. Few heavy users sleep 8 hours, though, "
        "and this is a simple comparison, so read it as *sleep seems to matter more*, not *sleep cancels out social media*.")

# ---- does the social media link change?
with st.expander("Is the social media link weaker for students with these factors?"):
    p = table("protective_factors.csv")
    t = pd.DataFrame({"Factor": p.factor, "Odds ratio with it": p[f"or_with_{yr}"], "Odds ratio without it": p[f"or_without_{yr}"]})
    st.dataframe(t.style.format({c: "{:.2f}×" for c in t.columns if c != "Factor"}), hide_index=True, width="stretch")
    pm = p.iloc[-1]
    st.markdown("Odds of sadness for heavy users (about once an hour or more) vs non-users, inside each half. "
                f"Only **parental monitoring** clearly weakens the link ({pm[f'or_with_{yr}']:.2f}× vs {pm[f'or_without_{yr}']:.2f}× in {yr}), "
                "and it was one of five tests, so treat it as a lead, not a finding.")

caveat("Simple comparisons: students who sleep more may differ in other ways too.")
