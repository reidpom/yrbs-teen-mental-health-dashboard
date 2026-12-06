import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from common import (setup, caveat, students, table, style, KMEANS_NAMES, RISK_NAMES, WARD_NAMES, GROUP_COLORS, SOCIAL_ORDER,
                    ISLAND_NAMES, ISLAND_COLORS, MUTED)

setup("The student map", "🗺️")
st.title("🗺️ The student map")
st.write("Each dot is a student. Students with similar answers sit close together (MCA turns answers into a few dimensions, "
         "UMAP draws them in 2-D). The groupings never saw the mental health answers.")

s = students()

# ---------------- the clustering lesson: islands vs cloud
st.subheader("What clustering taught us: islands vs a cloud")
st.write("The same 2023 students on two maps. The first try found five clean islands. When we checked what each island had in common, "
         "it was life stage and survey habits, not risk. Rebuilt from behavior questions only, the islands disappear.")
t23 = s[s.year == 2023].sample(frac=0.5, random_state=1)
isl = table("umap_islands.csv").set_index("island")
L, R_ = st.columns(2)
with L:
    a = t23[t23.island >= 0].copy()
    a["Island"] = a.island.map(lambda i: f"{ISLAND_NAMES[i]} · {isl.loc[i, 'share']:.0%}, {isl.loc[i, 'sad']:.0%} sad")
    order = [f"{ISLAND_NAMES[i]} · {isl.loc[i, 'share']:.0%}, {isl.loc[i, 'sad']:.0%} sad" for i in ISLAND_NAMES]
    fig = px.scatter(a, x="x", y="y", color="Island", category_orders={"Island": order},
                     color_discrete_map={o: ISLAND_COLORS[i] for o, i in zip(order, ISLAND_NAMES)}, opacity=0.5)
    fig.update_traces(marker=dict(size=3), hoverinfo="skip", hovertemplate=None)
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    fig.update_layout(title="First try: all questions", legend=dict(orientation="h", y=-0.02, itemsizing="constant", font=dict(size=11)))
    st.plotly_chart(style(fig, 520), width="stretch")
with R_:
    b = t23[t23.rx.notna()].copy()
    rg = pd.Series(table("risk_only_groups.csv").sad_2023_all.values, index=range(1, 6))   # all 2023 students, as in the slides
    b["Group"] = b.risk_group.map(lambda g: f"{RISK_NAMES[g].split(' · ')[1].split(':')[0]} · {rg[g]:.0%} sad")
    order = [f"{RISK_NAMES[g].split(' · ')[1].split(':')[0]} · {rg[g]:.0%} sad" for g in sorted(rg.index)]
    fig = px.scatter(b, x="rx", y="ry", color="Group", category_orders={"Group": order},
                     color_discrete_map=dict(zip(order, GROUP_COLORS)), opacity=0.5)
    fig.update_traces(marker=dict(size=3), hoverinfo="skip", hovertemplate=None)
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    fig.update_layout(title="Final: risk questions only", legend=dict(orientation="h", y=-0.02, itemsizing="constant", font=dict(size=11)))
    st.plotly_chart(style(fig, 520), width="stretch")

c = st.columns(3)
c[0].metric("Islands 22–24% sad", "3 of 5", "split on driving and skipping", delta_color="off", delta_arrow="off")
c[1].metric("Had sex, in that island", f"{isl.loc[0, 'had_sex']:.0%}", "vs ~0% in the others", delta_color="off", delta_arrow="off")
c[2].metric("Final groups, sad", f"{rg.min():.0%} → {rg.max():.0%}", "a steady climb, no camps", delta_color="off", delta_arrow="off")
with st.expander("Why the islands formed, and how the final map was built"):
    st.markdown("""
- **First try:** MCA on every shared question, UMAP squeezed the first 20 MCA dimensions to 8 (min_dist 0, which packs similar students tightly), then HDBSCAN made each dense clump a group.
- **Why islands:** students who never had sex answer "not applicable" to the same eight follow-up questions, so they look identical and clump together. Students who skipped the last survey block clump too.
- **Final:** behavior questions only (vaping, drinking, bullying, diet, activity), "not applicable" treated as neutral, MCA again, then k-means (k = 5) on 10 MCA dimensions. UMAP (min_dist 0.3) only draws the picture.
- **Lesson:** clustering always returns groups, so check what drives each group before trusting it.
""")
st.caption("Pipelines: left, MCA → UMAP (8-D) → HDBSCAN; right, MCA → k-means, with UMAP only drawing the picture. Half of 2023 students shown. Left map leaves out the few students HDBSCAN could not place; right map leaves out students who skipped more than a quarter of the questions.")

st.divider()
st.subheader("Explore the first map")
st.write("The left map above, with both survey years. Color it by any grouping: the final risk-only groups spread across the islands, "
         "which is another sign the islands are not about risk.")
c1, c2, c3 = st.columns([2, 1, 1])
color_by = c1.radio("Color dots by", ["Risk-only groups", "Profile (k-means)", "Profile (hierarchical)", "Felt sad or hopeless", "Social media use"], horizontal=True)
year = c2.radio("Students from", ["2023", "2025", "Both"], horizontal=True)
sample = c3.toggle("Faster: show a 40% sample", value=True)

v = s if year == "Both" else s[s.year == int(year)]
if sample:
    v = v.sample(frac=0.4, random_state=0)
v = v.copy()
if color_by.startswith("Profile (k"):
    v["color"] = v.kmeans.map(KMEANS_NAMES); order = list(KMEANS_NAMES.values()); cmap = dict(zip(order, GROUP_COLORS)); key = "kmeans"; names = KMEANS_NAMES
elif color_by.startswith("Profile (h"):
    v["color"] = v.ward.map(WARD_NAMES); order = list(WARD_NAMES.values()); cmap = dict(zip(order, GROUP_COLORS)); key = "ward"; names = WARD_NAMES
elif color_by.startswith("Risk"):
    v["color"] = v.risk_group.map(RISK_NAMES); order = list(RISK_NAMES.values()); cmap = dict(zip(order, GROUP_COLORS)); key = "risk_group"; names = RISK_NAMES
elif color_by.startswith("Felt"):
    v["color"] = v.sad.map({1: "Felt sad or hopeless", 0: "Did not"}); order = ["Did not", "Felt sad or hopeless"]
    cmap = {"Did not": "#B9C9DE", "Felt sad or hopeless": "#E34948"}; key = None
else:
    v["color"] = v.social; order = SOCIAL_ORDER
    cmap = dict(zip(SOCIAL_ORDER, px.colors.sequential.Plasma_r[1:9])); key = None

fig = px.scatter(v, x="x", y="y", color="color", category_orders={"color": order}, color_discrete_map=cmap, opacity=0.55,
                 hover_data={"x": False, "y": False, "color": True, "sex": True, "grade": True, "social": True, "year": True})
fig.update_traces(marker=dict(size=3.2))
fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
fig.update_layout(legend=dict(orientation="v", itemsizing="constant", y=1, x=1.01))
st.plotly_chart(style(fig, 620), width="stretch")
st.caption("The map is a picture only: distances between far-apart regions mean little. The group numbers and sad rates below are the evidence.")

if key:
    rows = []
    for g, nm in names.items():
        r = {"Group": nm}
        for yr in (2023, 2025):
            m = (s.year == yr) & (s[key] == g); a = s.year == yr
            r[f"Share {yr}"] = m.sum() / a.sum(); r[f"Sad {yr}"] = np.average(s.sad[m], weights=s.weight[m])
        r["Heaviest social media users (2023)"] = (s.social_code[(s.year == 2023) & (s[key] == g)] == 8).mean()
        rows.append(r)
    tab = pd.DataFrame(rows)
    st.dataframe(tab.style.format({c: "{:.0%}" for c in tab.columns if c != "Group"}).background_gradient(subset=["Sad 2023", "Sad 2025"], cmap="Reds"),
                 hide_index=True, width="stretch")
    st.caption("Sad rates are survey-weighted. 2025 students were placed into the groups learned from 2023.")
    if key == "ward":
        st.info("Hierarchical clustering agrees broadly with k-means (adjusted Rand 0.66 in 2023, 0.78 in 2025). It finds the same low-risk and heavy-risk groups but draws the middle borders differently.")
    if key == "risk_group":
        st.info("Built from risk questions only, treating \"not applicable\" answers as neutral. These groups separate risk better on 2025 than the original profiles.")
caveat()
