"""NEXUS Research Intelligence Studio entry point."""

from pathlib import Path
import sys

# Community Cloud may put only the entrypoint directory on the import path.
root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)

import streamlit as st

from frontend.api_client import API
from frontend.config import REQUIRE_TOKEN
from frontend.components import LOGO, sidebar
from frontend.sse_client import APIError
from frontend.state import initialize, poll


st.set_page_config(layout="wide", page_icon=LOGO)
initialize(st.session_state)
if "configuration_error" in st.session_state and REQUIRE_TOKEN:
    st.error(st.session_state.configuration_error)
    st.stop()
if REQUIRE_TOKEN and "access_token" not in st.session_state:
    st.title("NEXUS")
    with st.form("access", clear_on_submit=True):
        token = st.text_input("NEXUS access token", type="password")
        if st.form_submit_button("Connect", type="primary"):
            try:
                if not token.strip():
                    raise APIError("Enter your access token.")
                with st.spinner("Connecting to NEXUS. A sleeping backend may take a minute."):
                    API(st.session_state.backend, token.strip()).stats()
            except APIError as error:
                st.error(str(error))
            else:
                st.session_state.access_token = token.strip()
                st.rerun()
    st.stop()

poll(st.session_state)
st.html(Path(__file__).with_name("styles.css"))

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/space_dashboard:", default=True),
    st.Page("views/studio.py", title="Research Studio", icon=":material/neurology:"),
    st.Page("views/knowledge.py", title="Knowledge Base", icon=":material/folder_open:"),
    st.Page("views/library.py", title="Research Library", icon=":material/history:"),
    st.Page("views/reports.py", title="Reports", icon=":material/description:"),
    st.Page("views/settings.py", title="Settings", icon=":material/tune:")
]
page = st.navigation(pages, position="hidden")
sidebar(pages)
if "configuration_error" in st.session_state:
    st.error(st.session_state.configuration_error)
if "notice" in st.session_state:
    st.success(st.session_state.pop("notice"))
try:
    page.run()
except APIError as error:
    st.error(str(error), icon=":material/cloud_off:")
    if st.button("Try again", icon=":material/refresh:"):
        st.session_state.reads.clear()
        st.rerun()
