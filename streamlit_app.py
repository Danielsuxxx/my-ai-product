#!/usr/bin/env python3
"""
Backward-compatible entry: delegates to ``app.py`` (dark ChatGPT-style UI).

Prefer::

    streamlit run app.py
"""

from __future__ import annotations

from app import main

if __name__ == "__main__":
    main()
