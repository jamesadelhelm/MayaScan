"""Run details tab."""
from __future__ import annotations

from types import SimpleNamespace

import streamlit as st

from webapp.ui import render_hint_block


def render_run_details(ui: SimpleNamespace) -> None:
    if ui.portfolio_mode:
        render_hint_block(
            "Portfolio mode is enabled.",
            [
                "Detailed command and logs are hidden in this mode.",
                "Disable `Portfolio mode` in the sidebar to inspect diagnostics.",
            ],
        )
    else:
        if st.session_state.get("last_compare_summary"):
            st.markdown("### Last preset comparison")
            st.json(st.session_state["last_compare_summary"])

        if st.session_state.last_cmd:
            st.markdown("### Last run")
            with st.expander("Command", expanded=False):
                st.code(" ".join(st.session_state.last_cmd), language="bash")
            with st.expander("Logs", expanded=False):
                st.code(
                    st.session_state.last_logs[-20000:] if st.session_state.last_logs else "(no logs yet)",
                    language="text",
                )
        else:
            st.info("Run MayaScan to see details here.")
