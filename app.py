#!/usr/bin/env python3
"""
Modern dark-mode Streamlit chat UI for GitHubResearchAgent (ChatGPT/Claude–style).

Run from project root::

    streamlit run app.py
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import streamlit as st

from agent_chatbot import GitHubResearchAgent

logging.basicConfig(level=logging.WARNING)


def _deployment_label() -> str:
    return (os.getenv("AZURE_OPENAI_DEPLOYMENT") or "gpt-4.1-mini").strip()


def _inject_dark_ui_css() -> None:
    st.markdown(
        """
        <style>
        /* Hide Streamlit chrome */
        #MainMenu {visibility: hidden !important;}
        header {visibility: hidden !important;}
        footer {visibility: hidden !important;}
        [data-testid="stHeader"] {display: none !important;}
        [data-testid="stToolbar"] {display: none !important;}
        [data-testid="stDecoration"] {display: none !important;}

        /* App shell — dark */
        .stApp {
            background: linear-gradient(180deg, #0d1117 0%, #010409 100%);
            color: #e6edf3;
        }
        [data-testid="stAppViewContainer"] > .main {
            background: transparent;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
            border-right: 1px solid #30363d;
        }
        [data-testid="stSidebar"] .stMarkdown { color: #e6edf3; }

        /* Chat bubbles */
        [data-testid="stChatMessage"] {
            background-color: #161b22 !important;
            border: none !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 0 rgba(255,255,255,0.04);
            padding: 0.75rem 1rem !important;
            margin-bottom: 0.65rem !important;
        }
        [data-testid="stChatMessage"] [data-testid="stVerticalBlock"] {
            gap: 0.35rem;
        }

        /* Floating chat input */
        [data-testid="stChatInput"] {
            border-radius: 14px !important;
            border: 1px solid #30363d !important;
            background-color: #0d1117 !important;
            box-shadow: 0 -8px 32px rgba(0,0,0,0.45), 0 0 0 1px rgba(255,255,255,0.06) inset !important;
        }
        [data-testid="stChatInputContainer"] {
            padding-bottom: 0.5rem;
            background: linear-gradient(to top, #010409 60%, transparent);
            border-top: 1px solid #21262d;
            margin-top: 0.5rem;
        }

        /* Markdown in chat — tables & code */
        [data-testid="stChatMessage"] table {
            border-collapse: collapse;
            width: 100%;
            font-size: 0.9rem;
        }
        [data-testid="stChatMessage"] th,
        [data-testid="stChatMessage"] td {
            border: 1px solid #30363d;
            padding: 0.45rem 0.65rem;
            text-align: left;
        }
        [data-testid="stChatMessage"] th {
            background: #21262d;
            color: #f0f6fc;
        }
        [data-testid="stChatMessage"] tr:nth-child(even) td {
            background: rgba(22, 27, 34, 0.6);
        }
        [data-testid="stChatMessage"] code {
            background: #21262d !important;
            color: #79c0ff !important;
            padding: 0.15rem 0.4rem;
            border-radius: 6px;
        }
        [data-testid="stChatMessage"] pre {
            background: #161b22 !important;
            border: 1px solid #30363d;
            border-radius: 10px;
            padding: 0.75rem;
        }
        [data-testid="stChatMessage"] a { color: #58a6ff; }

        /* Status / expanders */
        [data-testid="stStatus"] {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
        }
        .streamlit-expanderHeader {
            color: #e6edf3;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_assistant_message(result: dict[str, Any]) -> str:
    answer = (result.get("answer") or "").strip()
    err = result.get("error")
    if err:
        if answer:
            return f"**API / 运行错误：** `{err}`\n\n---\n\n{answer}"
        return f"**API / 运行错误：** `{err}`"
    return answer if answer else "_（模型未返回正文）_"


def _init_session() -> None:
    if "agent" not in st.session_state:
        st.session_state.agent = GitHubResearchAgent()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None


def _new_conversation() -> None:
    if "agent" in st.session_state:
        st.session_state.agent.reset_conversation(clear_persisted_memory=True)
    else:
        st.session_state.agent = GitHubResearchAgent()
    st.session_state.messages = []
    st.session_state.last_result = None


def main() -> None:
    st.set_page_config(
        page_title="GitHub Research Agent",
        page_icon="🐙",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _inject_dark_ui_css()
    _init_session()

    with st.sidebar:
        st.markdown("## 🐙 GitHub Research Agent")
        st.caption("Azure OpenAI · GitHub REST · Function calling")
        st.divider()

        if st.button("🗑️ 清除历史记录 / 新对话", use_container_width=True, type="primary"):
            _new_conversation()
            st.rerun()

        st.divider()
        st.markdown("**模型部署**")
        st.code(_deployment_label(), language=None)

        st.divider()
        st.subheader("调试")
        show_trace = st.checkbox("显示最近一次 JSON trace", value=False)

        st.caption(
            "配置 `.env`：`AZURE_OPENAI_*`，建议 `GITHUB_TOKEN`。"
            " 摘要写入 `memory.json`（`AGENT_PERSIST_MEMORY=0` 关闭）。"
        )

    # Main column — centered chat feel inside wide layout
    col_left, col_mid, col_right = st.columns([1, 3, 1])
    with col_mid:
        st.markdown(
            "<h1 style='font-weight:600; font-size:1.75rem; margin-bottom:0.25rem;'>GitHub 研究助手</h1>"
            "<p style='color:#8b949e; font-size:0.95rem; margin-top:0;'>搜索仓库 · 元数据 · 多仓对比 · 滚动上下文摘要</p>",
            unsafe_allow_html=True,
        )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("询问 GitHub 仓库、热门项目或对比 owner/repo…"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                try:
                    with st.status(
                        "🤖 AI 正在思考并调用 GitHub API...",
                        expanded=True,
                    ) as status:
                        status.write("已接入 Azure OpenAI，正在规划工具调用与检索…")
                        reply_area = st.empty()
                        stream_buf: list[str] = []

                        def on_delta(t: str) -> None:
                            stream_buf.append(t)
                            reply_area.markdown("".join(stream_buf) or " ")

                        def on_phase(phase: str, detail: str) -> None:
                            if phase == "llm":
                                status.write(f"🧠 **推理** — {detail}")
                            elif phase == "tools":
                                status.write(f"🔧 **GitHub API** — {detail}")

                        result = st.session_state.agent.chat(
                            prompt,
                            on_stream_delta=on_delta,
                            on_phase=on_phase,
                        )
                        status.write("✅ 本回合完成")

                    text = _format_assistant_message(result)
                    usage = result.get("usage")
                    if usage:
                        text += (
                            f"\n\n<sub>Tokens — prompt: {usage.get('prompt_tokens', '—')} · "
                            f"completion: {usage.get('completion_tokens', '—')} · "
                            f"total: {usage.get('total_tokens', '—')}</sub>"
                        )
                    reply_area.markdown(text)
                except Exception as e:
                    result = {"answer": "", "error": str(e), "messages": [], "usage": None}
                    text = _format_assistant_message(result)
                    st.markdown(text)

            st.session_state.messages.append({"role": "assistant", "content": text})
            st.session_state.last_result = result

    last = st.session_state.last_result
    if show_trace and last is not None:
        with st.sidebar:
            st.divider()
            st.subheader("Last trace")
            st.download_button(
                "下载 trace JSON",
                data=json.dumps(last.get("messages", []), ensure_ascii=False, indent=2),
                file_name="github_agent_trace.json",
                mime="application/json",
                use_container_width=True,
            )
            with st.expander("预览 messages", expanded=False):
                st.json(last.get("messages", []))


if __name__ == "__main__":
    main()
