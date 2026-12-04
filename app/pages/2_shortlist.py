import streamlit as st

from lib import theme
from lib.integrations import TIERS, get_shortlist, load_programs, program_lookup
from lib.profile import load_profile
from lib.ui import waiting

st.title("Your shortlist")

profile = st.session_state.get("profile") or load_profile()
if profile is None:
    st.info("Fill in your profile first.")
    if st.button("Go to profile"):
        st.switch_page("pages/1_profile.py")
    st.stop()

shortlist = get_shortlist(profile.to_dict())
programs = load_programs()
waiting(programs.problems)
kf = (shortlist.meta or {}).get("filter")

# ---- Person 1: knowledge-based filter ---------------------------------------
if kf is not None:
    with st.expander(f"Constraints: {kf.summary()}", expanded=not kf.candidate_ids):
        cost_note = ("Costs are projected to the enrollment year with Person 1's forecasts."
                     if (shortlist.meta or {}).get("forecast_costs") else
                     "Costs are today's prices (run `python -m forecasting.run` to use projected costs).")
        st.caption(cost_note)
        for tip in kf.relaxations:
            st.info(tip, icon=":material/tune:")
        lookup_all = program_lookup(programs.data)
        rows = [{"Program": f"{lookup_all.get(pid, {}).get('program_name', pid)} · "
                            f"{lookup_all.get(pid, {}).get('university', '')}",
                 "Excluded because": "; ".join(reasons)} for pid, reasons in list(kf.excluded.items())[:60]]
        if rows:
            st.dataframe(rows, hide_index=True)

if shortlist.data is None:
    waiting(shortlist.problems)
    st.caption("When the recommender is connected, your reach / match / safety programs appear here.")
    st.stop()
for p in shortlist.problems:
    st.warning(p)
if not shortlist.data:
    st.stop()

lookup = program_lookup(programs.data)
st.caption(f"{len(shortlist.data)} programs · ranked by {shortlist.source}")


def breakdown_bar(bd: dict) -> None:
    """Stacked bar of each technique's contribution to the score (out of 1.0), with a compact legend."""
    if not bd:
        return
    segs, legend = [], []
    for i, (name, val) in enumerate(bd.items()):
        color = theme.SERIES[i % len(theme.SERIES)]
        segs.append(f'<div title="{name}: {val:.2f}" style="width:{max(val, 0) * 100:.1f}%;background:{color}"></div>')
        legend.append(f'<span style="white-space:nowrap;margin-right:10px"><span style="display:inline-block;width:9px;'
                      f'height:9px;border-radius:50%;background:{color};margin-right:4px"></span>{name} {val:.2f}</span>')
    st.markdown(
        f'<div style="display:flex;height:12px;border-radius:6px;overflow:hidden;background:{theme.MIST};'
        f'margin:4px 0 6px 0">{"".join(segs)}</div><div class="aw-note">{"".join(legend)}</div>',
        unsafe_allow_html=True,
    )


for col, tier in zip(st.columns(3), TIERS):
    items = sorted([s for s in shortlist.data if s.get("tier") == tier], key=lambda s: -s.get("score", 0))
    with col:
        theme.tier_badge(tier, len(items))
        for s in items:
            pid = str(s["program_id"])
            prog = lookup.get(pid) or s
            with st.container(border=True):
                st.markdown(f"**{prog.get('program_name', pid)}**  \n{prog.get('university', '')} · {prog.get('country', '')}")
                c1, c2 = st.columns(2)
                c1.metric("Score", f"{s.get('score', 0):.2f}")
                if s.get("estimated_cost_usd"):
                    c2.metric("Cost / year", f"${s['estimated_cost_usd']:,.0f}")
                breakdown_bar(s.get("breakdown", {}))
                for note in s.get("notes", []):
                    st.markdown(f'<div class="aw-note">• {note}</div>', unsafe_allow_html=True)
                if reasons := s.get("reasons"):
                    st.caption(" · ".join(reasons[:2]))
                if st.button("View details", key=f"go-{pid}"):
                    st.session_state.selected_program = pid
                    st.switch_page("pages/3_program.py")
