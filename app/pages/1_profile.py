import streamlit as st

from lib.profile import (COUNTRIES, DEGREES, ENGLISH_TESTS, GPA_SCALES, Profile, load_demo_profile,
                         load_profile, save_profile)

st.title("Your profile")
st.caption("This is all we need to build your shortlist. Nothing leaves your computer except questions you ask the assistant.")

if "profile" not in st.session_state:
    st.session_state.profile = load_profile() or Profile()

if st.button("Load demo student", help="The persona used in the recorded demo"):
    st.session_state.profile = load_demo_profile()
    st.rerun()

p: Profile = st.session_state.profile
scale_labels = list(GPA_SCALES)
scale_idx = next((i for i, v in enumerate(GPA_SCALES.values()) if v == p.gpa_scale), 0)

with st.form("profile_form"):
    c1, c2 = st.columns(2)
    with c1:
        field = st.text_input("Field you want to study", p.field, placeholder="e.g. Data Science, Public Health, MBA")
        degree = st.selectbox("Degree", DEGREES, index=DEGREES.index(p.degree) if p.degree in DEGREES else 0)
        countries = st.multiselect("Countries you'd consider", COUNTRIES, default=[c for c in p.countries if c in COUNTRIES])
        budget = st.number_input("Yearly budget in USD (tuition + living)", min_value=0, step=1000, value=int(p.budget_usd))
    with c2:
        gc1, gc2 = st.columns([2, 1])
        scale_label = gc2.selectbox("GPA scale", scale_labels, index=scale_idx)
        gpa = gc1.number_input("GPA / CGPA", min_value=0.0, max_value=100.0, step=0.01, value=float(p.gpa))
        ec1, ec2 = st.columns([1, 1])
        etype = ec1.selectbox("English test", ENGLISH_TESTS,
                              index=ENGLISH_TESTS.index(p.english_test.get("type")) if p.english_test.get("type") in ENGLISH_TESTS else 0)
        escore = ec2.number_input("Score", min_value=0.0, max_value=200.0, step=0.5,
                                  value=float(p.english_test.get("score") or 0.0))
        tc1, tc2 = st.columns(2)
        gre = tc1.number_input("GRE (optional)", min_value=0, max_value=340, value=int(p.gre or 0))
        gmat = tc2.number_input("GMAT (optional)", min_value=0, max_value=805, value=int(p.gmat or 0))
    interests = st.text_area("Your interests", p.interests,
                             placeholder="Topics you want to work on, e.g. AI security, NLP, healthcare analytics")

    st.markdown("**What matters most to you?**")
    w = p.weights
    w1, w2, w3, w4 = st.columns(4)
    fit = w1.slider("Fit with interests", 0, 10, int(round(w.get("fit", 0.4) * 10)))
    admit = w2.slider("Chance of admission", 0, 10, int(round(w.get("admit_chance", 0.3) * 10)))
    cost = w3.slider("Low cost", 0, 10, int(round(w.get("cost", 0.2) * 10)))
    psw = w4.slider("Work after graduation", 0, 10, int(round(w.get("post_study_work", 0.1) * 10)))

    submitted = st.form_submit_button("Save and see my shortlist", type="primary")

if submitted:
    new = Profile(
        field=field.strip(), degree=degree, gpa=gpa, gpa_scale=GPA_SCALES[scale_label],
        english_test={"type": etype, "score": escore or None},
        gre=gre or None, gmat=gmat or None, budget_usd=int(budget), countries=countries,
        interests=interests.strip(),
        weights={"fit": fit, "admit_chance": admit, "cost": cost, "post_study_work": psw},
    )
    errs = new.validate()
    if errs:
        for e in errs:
            st.error(e)
    else:
        new.normalise()
        st.session_state.profile = new
        save_profile(new)
        st.success("Profile saved.")
        st.switch_page("pages/2_shortlist.py")

with st.expander("Profile JSON sent to the recommender"):
    st.json(st.session_state.profile.to_dict())
