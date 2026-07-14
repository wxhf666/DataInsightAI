from __future__ import annotations

import streamlit as st
import requests
import json
import uuid
from datetime import datetime
import pandas as pd

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="DataInsight AI",
    page_icon="",
    layout="wide",
)

st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: bold; margin-bottom: 1rem; }
    .chat-message { padding: 1rem; border-radius: 0.5rem; margin: 0.5rem 0; }
    .user-message { background-color: #2b313e; }
    .assistant-message { background-color: #1a1d24; }
    .status-box { padding: 0.5rem; border-left: 3px solid #4CAF50; margin: 0.5rem 0; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">DataInsight AI</p>', unsafe_allow_html=True)

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_file_info" not in st.session_state:
    st.session_state.uploaded_file_info = None


def upload_file_to_api(file) -> dict | None:
    try:
        files = {"file": (file.name, file.getvalue(), file.type)}
        resp = requests.post(f"{API_BASE}/upload", files=files, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"Upload failed: {resp.text}")
            return None
    except requests.ConnectionError:
        st.error(f"Cannot connect to API server at {API_BASE}")
        return None


def send_chat(query: str, filepath: str, schema_info: dict) -> dict | None:
    try:
        resp = requests.post(
            f"{API_BASE}/chat",
            json={
                "query": query,
                "filepath": filepath,
                "schema_info": schema_info,
                "session_id": st.session_state.session_id,
            },
            timeout=300,
        )
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"Chat failed: {resp.text}")
            return None
    except requests.ConnectionError:
        st.error(f"Cannot connect to API server at {API_BASE}")
        return None
    except requests.Timeout:
        st.error("分析超时，数据量过大或 LLM 响应慢，请简化问题重试")
        return None


with st.sidebar:
    st.header("数据上传")
    uploaded_file = st.file_uploader(
        "上传数据文件",
        type=["csv", "xlsx", "xls", "json", "txt"],
        help="支持 CSV, Excel, JSON, TXT 格式",
    )

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        if col1.button("加载数据", use_container_width=True):
            with st.spinner("正在解析数据..."):
                result = upload_file_to_api(uploaded_file)
                if result:
                    st.session_state.uploaded_file_info = result
                    st.success(f"已加载: {result['filename']}")
                    st.rerun()

        if col2.button("清除数据", use_container_width=True):
            st.session_state.uploaded_file_info = None
            st.rerun()

    if st.session_state.uploaded_file_info:
        info = st.session_state.uploaded_file_info
        st.markdown("---")
        st.markdown("### 数据概览")
        st.write(f"**文件**: {info['filename']}")
        st.write(f"**行数**: {info['schema']['row_count']}")
        st.write(f"**列数**: {len(info['schema']['columns'])}")

        if info['schema']['columns']:
            st.markdown("**列信息**:")
            cols_df = pd.DataFrame(
                [
                    {"列名": col, "类型": info['schema']['dtypes'].get(col, "?"),
                     "缺失值": info['schema']['null_counts'].get(col, 0)}
                    for col in info['schema']['columns']
                ]
            )
            st.dataframe(cols_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.caption(f"会话: {st.session_state.session_id[:8]}...")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


if prompt := st.chat_input("输入你的数据分析问题..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if st.session_state.uploaded_file_info is None:
            st.warning("请先在侧边栏上传数据文件")
        else:
            info = st.session_state.uploaded_file_info
            status_container = st.empty()
            status_container.markdown('<div class="status-box">正在分析...</div>', unsafe_allow_html=True)

            with st.spinner("分析中，请稍候..."):
                result = send_chat(prompt, info['filepath'], info['schema'])

            status_container.empty()

            if result:
                response_text = result.get("response", "分析完成")
                st.markdown(response_text)

                if result.get("report_markdown"):
                    st.download_button(
                        label="下载分析报告 (Markdown)",
                        data=result["report_markdown"],
                        file_name=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                        mime="text/markdown",
                    )

                st.session_state.messages.append({"role": "assistant", "content": response_text})
            else:
                st.error("分析失败，请检查后端服务是否正常运行")
                st.session_state.messages.append({"role": "assistant", "content": "分析失败，请重试"})
