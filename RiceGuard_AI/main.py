"""Streamlit entry point. Run: streamlit run main.py

IMPORTANT: this app must never import training/evaluation code or retrain models.
"""
import streamlit as st

from app import detection, disease_library, history, home

st.set_page_config(page_title="RiceGuard AI", page_icon="🌾", layout="wide")

PAGES = {
    "Home": home.render,
    "Detect": detection.render,
    "Disease Library": disease_library.render,
    "History": history.render,
}

st.sidebar.title("RiceGuard AI")
choice = st.sidebar.radio("Navigate", list(PAGES))

PAGES[choice]()
