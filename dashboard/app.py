
import streamlit as st

from common import APP_DIR, inject_css, sidebar_footer

st.set_page_config(
    page_title="Solar generation prediction",
    page_icon=str(APP_DIR / "assets" / "blank.png"),   # transparent, so no icon shows in the tab
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

pages = [
    st.Page("views/overview.py", title="Overview", url_path="overview", default=True),
    st.Page("views/data_overview.py", title="Data overview", url_path="data-overview"),
    st.Page("views/data_insight.py", title="Data insight", url_path="data-insight"),
    st.Page("views/future_prediction.py", title="Future prediction", url_path="future-prediction"),
]

navigation = st.navigation(pages)
sidebar_footer()
navigation.run()
