#!/usr/bin/env python3
"""MayaScan review app. Run with `streamlit run app.py`."""
import streamlit as st

from webapp.views.comparison import render_comparison
from webapp.views.glossary import render_glossary
from webapp.views.page import init_session_state, render_header
from webapp.views.results import render_results
from webapp.views.run_actions import compare_from_ui, run_from_ui
from webapp.views.run_details import render_run_details
from webapp.views.sidebar import render_sidebar

render_header()
init_session_state()
ui = render_sidebar()

tab_results, tab_compare, tab_runlogs, tab_glossary = st.tabs(
    ["📍 Results", "📊 Comparison", "⚙️ Run details", "📖 Glossary"]
)

if ui.run_btn and not st.session_state.is_running and ui.input_ready:
    st.session_state.is_running = True
    try:
        run_from_ui(ui, tab_runlogs)
    finally:
        st.session_state.is_running = False

if ui.compare_btn and not st.session_state.is_running and ui.input_ready:
    st.session_state.is_running = True
    try:
        compare_from_ui(ui, tab_runlogs, ui.compare_presets)
    finally:
        st.session_state.is_running = False

with tab_results:
    render_results(ui)
with tab_compare:
    render_comparison()
with tab_runlogs:
    render_run_details(ui)
with tab_glossary:
    render_glossary()
