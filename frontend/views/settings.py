"""Local backend configuration and cache controls."""

from urllib.parse import urlsplit

import streamlit as st

from frontend.api_client import API
from frontend.components import api, confirm, heading, metrics, read, refresh
from frontend.config import BACKEND, REQUIRE_TOKEN, base_url
from frontend.sse_client import APIError


heading("Settings", "Manage connectivity and cached research for this installation.", "System")
state = st.session_state
if REQUIRE_TOKEN:
    st.info("All authorized users share this installation and its workspaces.")
    if st.button("Disconnect", disabled=bool(state.run and state.run.active)):
        state.clear()
        st.rerun()
else:
    st.info("Use a trusted local backend.")
with st.container(border=True):
    st.markdown("#### Backend connection")
    with st.form("connection"):
        value = st.text_input("Backend URL", state.backend, disabled=REQUIRE_TOKEN,
                              help="Use a local address or configure NEXUS_API_URL before launch.")
        test = st.form_submit_button("Test and connect", type="primary",
                                     disabled=bool(state.run and state.run.active))
    if test:
        try:
            address = base_url(value)
            if address != BACKEND.rstrip("/") and (REQUIRE_TOKEN or urlsplit(address).hostname not in {
                "localhost", "127.0.0.1", "::1"
            }):
                raise ValueError("Set NEXUS_API_URL before launch to trust a remote backend.")
            if API(address).health().get("status") != "healthy":
                raise APIError("Backend health check failed.")
        except (APIError, ValueError) as error:
            st.error(str(error))
        else:
            if address != state.backend:
                state.clear()
                state.backend = address
                state.reads = {}
            state.pop("configuration_error", None)
            refresh("Backend connection verified.")

st.caption("NEXUS · Research Intelligence Studio")
st.text("Quick and deep research · Parallel agents · Hybrid document retrieval · "
        "OCR and vision · Streaming findings · Markdown and PDF reports")
client = api()
health = read(client.health)
st.text(f'Health  {health["status"]} · Environment  {health["environment"]}')
st.subheader("Research cache")
stats = read(client.stats)
metrics([
    ("Hit rate", f'{stats["hit_rate"]:.1f}%' if stats["total_requests"] else "—"),
    ("Active entries", stats["active_entries"]), ("Expired entries", stats["expired_entries"]),
    ("Hits", stats["total_hits"]), ("Misses", stats["total_misses"])
])
st.caption(f'{stats["total_requests"]} lookups · {stats["total_writes"]} writes · '
           f'{stats["total_invalidations"]} invalidations')
with st.container(horizontal=True):
    if st.button("Clean expired entries"):
        count = client.cleanup()["deleted_entries"]
        refresh(f"Removed {count} expired entries.")
    if confirm("Clear cache", "Clear cached responses across every workspace?", "clear_all"):
        count = client.clear()["deleted_entries"]
        refresh(f"Cleared {count} cache entries.")
spaces = {w["id"]: w["name"] for w in read(client.workspaces)}
if spaces:
    uid = st.selectbox("Workspace cache", list(spaces), format_func=spaces.get)
    if confirm("Invalidate workspace cache", "Clear cached results for " + spaces[uid] + "?", "clear_" + uid):
        count = client.clear(uid)["deleted_entries"]
        refresh(f"Invalidated {count} entries.")
