"""Streamlit full-stack host that boots the FastAPI backend and renders the React frontend."""

from __future__ import annotations

import socket
import threading
import time

import streamlit as st
import streamlit.components.v1 as components
import uvicorn

st.set_page_config(
    page_title="Nexus AI — Multi-Provider React + Streamlit Chatbot",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000
BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) == 0


@st.cache_resource
def ensure_backend_running() -> str:
    if not _is_port_open(BACKEND_HOST, BACKEND_PORT):
        def _run() -> None:
            uvicorn.run("backend:app", host=BACKEND_HOST, port=BACKEND_PORT, log_level="warning")

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        for _ in range(30):
            if _is_port_open(BACKEND_HOST, BACKEND_PORT):
                break
            time.sleep(0.15)
    return BACKEND_URL


ensure_backend_running()

st.markdown(
    """
    <style>
        .block-container {
            padding: 0.4rem 0.75rem 0.4rem 0.75rem;
            max-width: 100%;
        }
        header[data-testid="stHeader"] {
            height: 2.2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

c1, c2 = st.columns([6, 2])
with c1:
    st.caption("⚡ **Full-Stack Streamlit + FastAPI + React** — Gemini · OpenAI · OpenRouter · Image & Avatar Studio")
with c2:
    st.markdown(
        f'<div style="text-align:right;font-size:0.82rem;"><a href="{BACKEND_URL}" target="_blank">↗ Open React App Fullscreen</a></div>',
        unsafe_allow_html=True,
    )

components.iframe(BACKEND_URL, height=840, scrolling=True)
