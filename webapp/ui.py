"""Shared UI elements."""
from __future__ import annotations

import streamlit as st


def render_hint_block(title: str, hints: list[str], *, level: str = "info") -> None:
    if level == "warning":
        st.warning(title)
    elif level == "error":
        st.error(title)
    else:
        st.info(title)
    st.markdown("\n".join([f"- {h}" for h in hints]))

