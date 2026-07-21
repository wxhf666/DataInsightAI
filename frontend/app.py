"""DataInsight AI — Streamlit 前端 v2.1。
新功能：简历分析模式 / JD 上传 / 评分展示 / 对话历史。
"""
from __future__ import annotations

import streamlit as st
import requests
import json
import uuid
from datetime import datetime
import pandas as pd

API_BASE = "http://localhost:8000"

# ── 页面配置 ──────────────────────────────────────────
st.set_page_config(
    page_title="DataInsight AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: bold; margin-bottom: 0.5rem; }
    .status-box { padding: 0.5rem; border-left: 3px solid #4CAF50; margin: 0.5rem 0; font-size: 0.85rem; }
    .resume-box { padding: 0.5rem; border-left: 3px solid #9C27B0; margin: 0.5rem 0; font-size: 0.85rem; }
    .verify-issue { padding: 0.5rem; border-left: 3px solid #FF9800; margin: 0.5rem 0; background-color: #2a2018; }
    .score-badge { display: inline-block; padding: 2px 10px; border-radius: 12px; font-weight: bold; font-size: 0.85rem; }
    .score-S { background-color: #4CAF50; color: white; }
    .score-A { background-color: #8BC34A; color: white; }
    .score-B { background-color: #FFC107; color: #333; }
    .score-C { background-color: #FF9800; color: white; }
    .score-D { background-color: #f44336; color: white; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">📊 DataInsight AI</p>', unsafe_allow_html=True)
st.caption("智能数据分析 & 简历评审 Agent 平台 — v0.3")

# ── Session State ─────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_file_info" not in st.session_state:
    st.session_state.uploaded_file_info = None
if "last_plan" not in st.session_state:
    st.session_state.last_plan = None
if "resume_mode" not in st.session_state:
    st.session_state.resume_mode = False
if "jd_text" not in st.session_state:
    st.session_state.jd_text = ""
if "jd_filename" not in st.session_state:
    st.session_state.jd_filename = ""


# ── API 辅助函数 ──────────────────────────────────────
def upload_file_to_api(file) -> dict | None:
    try:
        files = {"file": (file.name, file.getvalue(), file.type)}
        resp = requests.post(f"{API_BASE}/upload", files=files, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"上传失败: {resp.text}")
            return None
    except requests.ConnectionError:
        st.error(f"无法连接到 API 服务 {API_BASE}")
        return None


def send_chat(query: str, filepath: str, schema_info: dict,
              is_document: bool = False,
              document_text: str = "", document_tables: str = "",
              doc_info: dict | None = None,
              is_resume: bool = False, jd_text: str = "") -> dict | None:
    try:
        resp = requests.post(
            f"{API_BASE}/chat",
            json={
                "query": query,
                "filepath": filepath,
                "schema_info": schema_info,
                "session_id": st.session_state.session_id,
                "is_document": is_document,
                "document_text": document_text,
                "document_tables": document_tables,
                "doc_info": doc_info or {},
                "is_resume": is_resume,
                "jd_text": jd_text,
            },
            timeout=300,
        )
        if resp.status_code == 200:
            return resp.json()
        elif resp.status_code == 202:
            # v2.1: 异步任务模式，返回 task_id
            return resp.json()
        else:
            st.error(f"分析失败: {resp.text}")
            return None
    except requests.ConnectionError:
        st.error(f"无法连接到 API 服务 {API_BASE}")
        return None
    except requests.Timeout:
        st.error("分析超时，数据量过大或 LLM 响应慢，请简化问题重试")
        return None


def get_task_status(task_id: str) -> dict | None:
    """v2.1: 轮询任务状态。"""
    try:
        resp = requests.get(f"{API_BASE}/task/{task_id}", timeout=10)
        if resp.status_code == 200:
            return resp.json()
        return None
    except Exception:
        return None


def cancel_task(task_id: str) -> bool:
    """v2.1: 取消正在执行的任务。"""
    try:
        resp = requests.post(f"{API_BASE}/task/{task_id}/cancel", timeout=10)
        return resp.status_code == 200
    except Exception:
        return False


def submit_and_wait(query: str, filepath: str, schema_info: dict,
                    is_document: bool = False,
                    document_text: str = "", document_tables: str = "",
                    doc_info: dict | None = None,
                    is_resume: bool = False, jd_text: str = "",
                    status_container=None) -> dict | None:
    """v2.1: 提交任务 → 轮询等待 → 返回最终结果。
    优先走异步模式（Redis 可用时），fallback 同步模式。
    """
    # 1. 提交
    response = send_chat(query, filepath, schema_info,
                         is_document, document_text, document_tables,
                         doc_info, is_resume, jd_text)
    if response is None:
        return None

    # 2. 检查是否是异步模式（有 task_id 且状态不是 completed）
    task_id = response.get("task_id", "")
    task_status = response.get("status", "")

    if task_status == "completed":
        # 同步 fallback 模式：直接返回（需要再查一次 task）
        return response

    if not task_id or task_status != "queued":
        return response

    # 3. 异步模式：轮询等待
    import time as _time
    progress_bar = None
    cancel_placeholder = None

    if status_container:
        progress_bar = status_container.empty()
        cancel_placeholder = status_container.empty()

    cancelled = False
    try:
        for i in range(150):  # 最多等 5 分钟（150 × 2s）
            # 检查取消
            if cancel_placeholder and cancel_placeholder.button(
                "⏹️ 取消分析", key=f"cancel_{task_id}",
                help="取消当前正在执行的分析任务"
            ):
                cancel_task(task_id)
                cancelled = True
                break

            task = get_task_status(task_id)
            if task is None:
                _time.sleep(2)
                continue

            status = task.get("status", "")
            current_node = task.get("current_node", "")
            progress = task.get("progress", 0)

            # 更新进度条
            node_labels = {
                "intent": "🔍 理解意图中...",
                "retrieve": "📚 检索知识库...",
                "plan": "📋 规划分析步骤...",
                "executor": "⚙️ 执行分析...",
                "verify": "✅ 验证结果...",
                "analysis": "📊 数据分析中...",
                "sql": "🗄️ SQL 查询中...",
                "document": "📄 文档分析中...",
                "resume": "📄 简历评审中...",
                "report": "📝 生成报告...",
                "finalize": "📦 组装结果...",
            }
            label = node_labels.get(current_node, f"⏳ {current_node}" if current_node else "🤔 分析中...")

            if progress_bar:
                progress_bar.progress(progress, label)

            if status == "completed":
                if progress_bar:
                    progress_bar.progress(1.0, "✅ 分析完成")
                return {"response": task.get("result", {}).get("final_response", ""),
                        "intent": task.get("intent", ""),
                        "status": "completed",
                        "task_id": task_id}
            elif status == "failed":
                error = task.get("error", "未知错误")
                st.error(f"❌ 分析失败: {error}")
                return None
            elif status == "cancelled":
                st.info("🚫 任务已取消")
                return None

            _time.sleep(2)

        st.warning("⏰ 分析超时（超过 5 分钟），请简化问题重试")
        return None

    finally:
        if progress_bar:
            progress_bar.empty()
        if cancel_placeholder:
            cancel_placeholder.empty()

    if cancelled:
        return None


def send_feedback(session_id: str, rating: int | None, helpful: int | None, comment: str = ""):
    try:
        requests.post(
            f"{API_BASE}/chat/feedback",
            json={"session_id": session_id, "rating": rating, "helpful": helpful, "comment": comment},
            timeout=10,
        )
    except Exception:
        pass


# ── 侧边栏 ────────────────────────────────────────────
with st.sidebar:
    # ── 模式切换 ──────────────────────────────────────
    st.header("⚙️ 分析模式")
    mode_col1, mode_col2 = st.columns(2)
    with mode_col1:
        if st.button("📊 数据分析", use_container_width=True,
                     type="secondary" if st.session_state.resume_mode else "primary",
                     key="mode_data"):
            st.session_state.resume_mode = False
            st.rerun()
    with mode_col2:
        if st.button("📄 简历评审", use_container_width=True,
                     type="primary" if st.session_state.resume_mode else "secondary",
                     key="mode_resume"):
            st.session_state.resume_mode = True
            st.rerun()

    st.markdown("---")

    # ── 文件上传 ──────────────────────────────────────
    if st.session_state.resume_mode:
        st.header("📄 简历上传")
        uploaded_file = st.file_uploader(
            "上传简历文件",
            type=["pdf", "docx", "doc"],
            help="支持 PDF、Word 格式的简历",
        )

        st.markdown("---")
        st.header("🎯 目标岗位 JD（可选）")
        jd_text_input = st.text_area(
            "粘贴岗位描述，用于人岗匹配分析",
            value=st.session_state.jd_text,
            height=120,
            placeholder="粘贴目标岗位的 JD 内容…\n\n例如：\n负责公司核心业务的数据分析，搭建指标体系…\n要求：3年以上数据分析经验，精通 SQL/Python…",
            help="可选。粘贴 JD 后，分析时会自动进行简历-岗位匹配度分析",
        )
        if jd_text_input != st.session_state.jd_text:
            st.session_state.jd_text = jd_text_input
            if jd_text_input:
                st.session_state.jd_filename = "手动输入"
            else:
                st.session_state.jd_filename = ""
    else:
        st.header("📁 数据上传")
        uploaded_file = st.file_uploader(
            "上传数据文件",
            type=["csv", "xlsx", "xls", "json", "txt", "pdf", "docx", "doc"],
            help="支持 CSV, Excel, JSON, TXT, PDF, Word 格式",
        )

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        if col1.button("📥 加载", use_container_width=True):
            with st.spinner("正在解析..."):
                result = upload_file_to_api(uploaded_file)
                if result:
                    st.session_state.uploaded_file_info = result
                    st.success(f"已加载: {result['filename']}")
                    st.rerun()

        if col2.button("🗑️ 清除", use_container_width=True):
            st.session_state.uploaded_file_info = None
            st.session_state.messages = []
            st.session_state.jd_text = ""
            st.session_state.jd_filename = ""
            st.rerun()

    # JD 输入状态提示
    if st.session_state.get("jd_filename"):
        st.caption(f"📌 JD 已输入 ({len(st.session_state.jd_text)} 字)")

    # ── 文件信息展示 ──────────────────────────────────
    if st.session_state.uploaded_file_info:
        info = st.session_state.uploaded_file_info
        st.markdown("---")

        if st.session_state.resume_mode:
            st.markdown("### 📄 简历概况")
            doc = info.get("doc_info", {})
            st.write(f"**文件**: {info['filename']}")
            st.write(f"**格式**: {info.get('file_type', 'document').upper()}")
            if doc.get("page_count"):
                st.write(f"**页数**: {doc['page_count']}")
            st.write(f"**字符数**: {doc.get('text_length', 0):,}")

            if doc.get("text_preview"):
                with st.expander("📝 内容预览"):
                    st.text(doc["text_preview"][:800])
        elif info.get("is_document"):
            st.markdown("### 📊 文档概览")
            doc = info.get("doc_info", {})
            st.write(f"**文件**: {info['filename']}")
            st.write(f"**类型**: 📄 {info.get('file_type', 'document').upper()}")
            if doc.get("page_count"):
                st.write(f"**页数**: {doc['page_count']}")
            st.write(f"**文本长度**: {doc.get('text_length', 0):,} 字符")
            st.write(f"**表格数**: {doc.get('table_count', 0)} ({doc.get('table_rows', 0)} 行)")

            if doc.get("text_preview"):
                with st.expander("📝 文本预览"):
                    st.text(doc["text_preview"][:500])
        else:
            st.markdown("### 📊 数据概览")
            st.write(f"**文件**: {info['filename']}")
            st.write(f"**行数**: {info['schema']['row_count']}")
            st.write(f"**列数**: {len(info['schema']['columns'])}")

            if info['schema']['columns']:
                st.markdown("**列信息**:")
                cols_df = pd.DataFrame([
                    {"列名": col, "类型": info['schema']['dtypes'].get(col, "?"),
                     "缺失值": info['schema']['null_counts'].get(col, 0)}
                    for col in info['schema']['columns']
                ])
                st.dataframe(cols_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.caption(f"会话: `{st.session_state.session_id[:8]}...`")

    if st.button("🔄 新会话"):
        st.session_state.session_id = uuid.uuid4().hex
        st.session_state.messages = []
        st.session_state.last_plan = None
        st.session_state.jd_text = ""
        st.session_state.jd_filename = ""
        st.rerun()


# ── 对话区域 ──────────────────────────────────────────
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("timing"):
            st.caption(f"⏱️ {msg['timing']}")
        if msg.get("report_markdown"):
            st.download_button(
                label="📥 下载 Markdown 报告",
                data=msg["report_markdown"],
                file_name=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown",
                key=f"dl_{i}",
            )
        # 反馈按钮（仅对 assistant 消息）
        if msg["role"] == "assistant" and not msg.get("feedback_given"):
            col1, col2, col3 = st.columns([1, 1, 4])
            if col1.button("👍", key=f"like_{i}", help="有用"):
                send_feedback(st.session_state.session_id, rating=None, helpful=1)
                msg["feedback_given"] = True
                st.success("感谢反馈！")
            if col2.button("👎", key=f"dislike_{i}", help="无用"):
                send_feedback(st.session_state.session_id, rating=None, helpful=0)
                msg["feedback_given"] = True
                st.info("感谢反馈，我们会改进")


# ── 快捷问题按钮（简历模式） ──────────────────────────
if st.session_state.resume_mode and st.session_state.uploaded_file_info:
    with st.expander("💡 快捷提问（点击展开）"):
        quick_cols = st.columns(4)
        quick_questions = [
            "请全面分析这份简历并给出评分和修改建议",
            "这份简历有哪些主要问题？列出前5条",
            "只用100字总结这份简历的核心亮点",
            "用 STAR 法则改写我最弱的一段工作经历",
        ]
        for idx, q in enumerate(quick_questions):
            col_idx = idx % 4
            if quick_cols[col_idx].button(q[:18] + "…", key=f"quick_{idx}"):
                st.session_state["_quick_prompt"] = q
                st.rerun()


# ── 输入区域 ──────────────────────────────────────────
placeholder = (
    "💬 描述你的简历问题..." if st.session_state.resume_mode
    else "💬 输入你的数据分析问题..."
)
prompt = st.chat_input(placeholder)

# 处理快捷问题
if "_quick_prompt" in st.session_state:
    prompt = st.session_state.pop("_quick_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if st.session_state.uploaded_file_info is None:
            mode_name = "简历文件" if st.session_state.resume_mode else "数据文件"
            st.warning(f"⚠️ 请先在侧边栏上传{mode_name}")
        else:
            info = st.session_state.uploaded_file_info
            status_container = st.empty()

            with st.spinner("🤔 分析中，请稍候..."):
                if st.session_state.resume_mode:
                    status_container.markdown(
                        '<div class="resume-box">📄 正在深度分析简历：解析结构 → 多维评分 → 逐段建议 → 生成报告...</div>',
                        unsafe_allow_html=True,
                    )
                    doc = info.get("doc_info", {})
                    result = submit_and_wait(
                        prompt, info['filepath'], info['schema'],
                        is_document=True,
                        document_text=doc.get("text_preview", ""),
                        document_tables=f"表格数: {doc.get('table_count', 0)}",
                        doc_info=doc,
                        is_resume=True,
                        jd_text=st.session_state.jd_text,
                        status_container=status_container,
                    )
                elif info.get("is_document"):
                    status_container.markdown(
                        '<div class="status-box">📄 正在分析文档内容...</div>',
                        unsafe_allow_html=True,
                    )
                    doc = info.get("doc_info", {})
                    result = submit_and_wait(
                        prompt, info['filepath'], info['schema'],
                        is_document=True,
                        document_text=doc.get("text_preview", ""),
                        document_tables=f"表格数: {doc.get('table_count', 0)}, 行数: {doc.get('table_rows', 0)}",
                        doc_info=doc,
                        status_container=status_container,
                    )
                else:
                    status_container.markdown(
                        '<div class="status-box">🔍 正在理解意图 → 规划任务 → 执行分析 → 生成报告...</div>',
                        unsafe_allow_html=True,
                    )
                    result = submit_and_wait(prompt, info['filepath'], info['schema'],
                                             status_container=status_container)

            status_container.empty()

            if result:
                response_text = result.get("response", "分析完成")
                st.markdown(response_text)
                st.caption(f"🎯 意图: {result.get('intent', '?')}")

                if result.get("report_markdown"):
                    st.download_button(
                        label="📥 下载分析报告 (Markdown)",
                        data=result["report_markdown"],
                        file_name=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                        mime="text/markdown",
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text,
                    "report_markdown": result.get("report_markdown", ""),
                    "intent": result.get("intent", ""),
                    "feedback_given": False,
                })
            else:
                st.error("❌ 分析失败，请检查后端服务是否正常运行")
                st.session_state.messages.append({"role": "assistant", "content": "分析失败，请重试"})
