import streamlit as st

st.set_page_config(
    page_title="NASA Software Defect Prediction",
    page_icon=":material/bug_report:",
    layout="wide",
)

pg = st.navigation(
    [
        st.Page(
            "pages/showcase.py",
            title="Dashboard",
            icon=":material/dashboard:",
            default=True,
        ),
        st.Page("pages/rq_models.py", title="Modelos de ML", icon=":material/model_training:"),
    ]
)
pg.run()

with st.sidebar:
    st.caption(
        "NASA Metrics Data Program (MDP)  \n"
        "Laboratorio de Medicao de Software  \n"
        "PUC Minas — Eng. de Software"
    )
