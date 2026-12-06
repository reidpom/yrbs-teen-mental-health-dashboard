import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import setup, caveat, test_risk, style, BLUE, ORANGE, MUTED

setup("The fairness slider", "⚖️")
st.title("⚖️ The fairness slider")
st.write("Imagine a school uses the model to decide which students a counselor checks in with. Students above the cutoff get flagged. "
         "Move the cutoff and see who gets caught. Girls report sadness about twice as often as boys, and that changes what one cutoff does.")

r = test_risk()
CUT_G, CUT_B = 0.606, 0.349          # set on 2023 out-of-fold scores so each sex matches the overall 2023 catch rate (72%); see cutoffs.py
ss = st.session_state
ss.setdefault("cut_g", 0.50); ss.setdefault("cut_b", 0.50)


def preset(g, b):
    ss.cut_g, ss.cut_b = g, b


st.markdown("**Start from a rule, then drag the sliders:**")
p = st.columns(3)
p[0].button("One cutoff at 50%", on_click=preset, args=(0.50, 0.50), width="stretch")
p[1].button("Our cutoffs, set on 2023 (girls 61%, boys 35%)", on_click=preset, args=(CUT_G, CUT_B), width="stretch", type="primary")
p[2].button("Lower line for everyone (35%)", on_click=preset, args=(0.35, 0.35), width="stretch")
a, b = st.columns(2)
a.slider("Cutoff for girls", 0.05, 0.95, key="cut_g", step=0.001, format="%.3f")
b.slider("Cutoff for boys", 0.05, 0.95, key="cut_b", step=0.001, format="%.3f")
cuts = {"Girl": ss.cut_g, "Boy": ss.cut_b}
if abs(ss.cut_g - CUT_G) < 1e-9 and abs(ss.cut_b - CUT_B) < 1e-9:
    st.caption("These cutoffs were chosen on 2023 students only, then locked in. Nothing was tuned on 2025.")


def stats(sub, cut):
    flag = sub.risk >= cut; sad = sub.sad == 1
    return {"caught": (flag & sad).sum() / sad.sum(), "false_alarm": (flag & ~sad).sum() / (~sad).sum(),
            "flagged": flag.mean(), "precision": (flag & sad).sum() / max(flag.sum(), 1), "n": len(sub)}


res = {sex: stats(r[r.sex == sex], cuts[sex]) for sex in ["Girl", "Boy"]}
st.markdown("##### Sad students caught")
c = st.columns(4)
c[0].metric("Sad girls caught", f"{res['Girl']['caught']:.0%}")
c[1].metric("Sad boys caught", f"{res['Boy']['caught']:.0%}", f"{(res['Boy']['caught'] - res['Girl']['caught']) * 100:+.0f} points vs girls", delta_color="off", delta_arrow="off")
c[2].metric("False alarms, girls", f"{res['Girl']['false_alarm']:.0%}", "of girls who were not sad", delta_color="off", delta_arrow="off")
c[3].metric("False alarms, boys", f"{res['Boy']['false_alarm']:.0%}", "of boys who were not sad", delta_color="off", delta_arrow="off")
st.markdown("##### How trustworthy is a flag?")
c = st.columns(4)
c[0].metric("Flags that are right, girls", f"{res['Girl']['precision']:.0%}", "of flagged girls are sad", delta_color="off", delta_arrow="off")
c[1].metric("Flags that are right, boys", f"{res['Boy']['precision']:.0%}", "of flagged boys are sad", delta_color="off", delta_arrow="off")
c[2].metric("Girls flagged", f"{res['Girl']['flagged']:.0%}", "of all girls", delta_color="off", delta_arrow="off")
c[3].metric("Boys flagged", f"{res['Boy']['flagged']:.0%}", "of all boys", delta_color="off", delta_arrow="off")
gap_c = abs(res["Girl"]["caught"] - res["Boy"]["caught"]); gap_p = abs(res["Girl"]["precision"] - res["Boy"]["precision"])
st.info(f"Catch-rate gap: **{gap_c * 100:.0f} points**. Trust gap (flags that are right): **{gap_p * 100:.0f} points**. "
        "Because girls report sadness about twice as often, closing one gap opens the other. "
        "**Fairness isn't something the model decides; it's a choice about where you draw the line.**")

fig = go.Figure()
for metric, label in [("caught", "Sad students caught"), ("false_alarm", "Not-sad students flagged (false alarms)")]:
    fig.add_bar(name=label, x=["Girls", "Boys"], y=[res["Girl"][metric], res["Boy"][metric]],
                marker_color=BLUE if metric == "caught" else ORANGE, text=[f"{res[s][metric]:.0%}" for s in ["Girl", "Boy"]], textposition="outside")
fig.update_yaxes(tickformat=".0%", range=[0, 1.1])
fig.update_layout(barmode="group", title="At the chosen cutoff(s)")
st.plotly_chart(style(fig, 380), width="stretch")

# trade-off curve
grid = np.linspace(0.05, 0.95, 91)
fig2 = go.Figure()
for sex, col in [("Girl", "#B8322B"), ("Boy", BLUE)]:
    sub = r[r.sex == sex]
    fig2.add_scatter(x=grid, y=[stats(sub, g)["caught"] for g in grid], name=f"{sex}s: sad students caught", line=dict(color=col, width=2.5))
    fig2.add_scatter(x=[cuts[sex]], y=[res[sex]["caught"]], mode="markers", marker=dict(size=12, color=col), showlegend=False)
fig2.update_xaxes(title="Risk cutoff"); fig2.update_yaxes(title="Share of sad students caught", tickformat=".0%")
fig2.update_layout(title="Raising the cutoff misses boys first")
st.plotly_chart(style(fig2, 360), width="stretch")

with st.expander("Why does this happen?"):
    st.markdown("""
The model ranks girls and boys almost equally well (2025 AUROC 0.80 for girls, 0.79 for boys). But girls report sadness far more often,
so the model's risk scores for girls sit higher overall. One cutoff therefore flags many more girls, and catches fewer sad boys.
Separate cutoffs trade a few more false alarms among boys for catching sad boys as often as sad girls.
This is a screening illustration on survey data, not a diagnostic tool.
""")
caveat("Risk scores come from the logistic regression trained on 2023, applied to 9,686 students in 2025.")
