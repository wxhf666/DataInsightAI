"""对话接口：异步任务提交 + 状态查询 + SSE 流式 + 反馈。"""
from __future__ import annotations

import uuid
import json
import asyncio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from loguru import logger
from arq import ArqRedis
from arq.connections import create_pool

from src.orchestrator.graph import analysis_graph
from src.orchestrator.state import AgentState
from src.db.crud import save_conversation, save_report, get_conversation_history, save_feedback
from src.rag.retriever import retriever
from src.utils.metrics import analysis_duration, active_analyses
from src.utils.context_manager import context_manager
from src.tasks.models import TaskSubmitResponse
from src.tasks.manager import task_manager
from src.config import get_settings
import time


class ChatRequest(BaseModel):
    query: str
    filepath: str = ""
    schema_info: dict = {}
    session_id: str = ""
    is_document: bool = False
    document_text: str = ""
    document_tables: str = ""
    doc_info: dict = {}
    is_resume: bool = False
    jd_text: str = ""


class ChatResponse(BaseModel):
    session_id: str
    response: str
    intent: str = ""
    report_markdown: str = ""


class ApproveRequest(BaseModel):
    """用户确认分析计划。"""
    session_id: str
    approved: bool = True
    modifications: str = ""  # 用户对计划的修改意见


router = APIRouter(prefix="/chat", tags=["chat"])


async def _build_initial_state(request: ChatRequest) -> AgentState:
    """构造初始 AgentState，注入对话历史并触发上下文压缩。"""
    session_id = request.session_id or uuid.uuid4().hex

    # 加载历史对话
    history = get_conversation_history(session_id, limit=10)
    conversation_history = []
    for h in reversed(history):
        conversation_history.append({"role": "user", "content": h.user_query})
        if h.response:
            conversation_history.append({"role": "assistant", "content": h.response[:1000]})

    # ── 上下文压缩：超过阈值触发 LLM 摘要 ──
    conversation_summary = ""
    if context_manager.should_summarize(conversation_history):
        logger.info(f"Triggering summarization: {len(conversation_history)} messages")
        try:
            conversation_summary = await context_manager.summarize_conversation(
                conversation_history,
                existing_summary=None,
            )
        except Exception as e:
            logger.warning(f"Summarization failed (will continue without summary): {e}")
            conversation_summary = ""

    # 裁剪对话历史
    trimmed_history = context_manager.truncate_history(
        conversation_history,
        max_messages=context_manager.max_history * 2,
        max_chars_per_message=1000,
    )

    # 为各 Agent 预计算上下文
    context_slots = context_manager.assemble_context(
        history=trimmed_history,
        summary=conversation_summary,
        documents=request.document_text if request.is_document else "",
        agent_type="default",
    )

    return {
        "request_id": uuid.uuid4().hex[:12],
        "session_id": session_id,
        "user_query": request.query,
        "filepath": request.filepath,
        "schema_info": request.schema_info,
        "rag_context": "",
        "conversation_history": trimmed_history,
        "conversation_summary": conversation_summary,
        "summary_generated_at": len(conversation_history),
        "is_document": request.is_document,
        "document_text": request.document_text,
        "document_tables": request.document_tables,
        "doc_info": request.doc_info,
        "is_resume": request.is_resume,
        "jd_text": request.jd_text,
        "intent": "",
        "sub_tasks": [],
        "intent_reasoning": "",
        "task_plan": [],
        "task_results": {},
        "pending_approval": False,
        "analysis_code": "",
        "analysis_output": "",
        "analysis_results": {},
        "analysis_success": False,
        "sql_query": "",
        "sql_columns": [],
        "sql_results": [],
        "sql_success": False,
        "verified": False,
        "verify_issues": [],
        "verify_confidence": 0.0,
        "report_markdown": "",
        "report_generated": False,
        "charts": [],
        "error": None,
        "final_response": "",
        "trace_timings": {},
    }


# ── arq pool (lazy init) ──────────────────────────────

_arq_pool: ArqRedis | None = None


async def _get_arq() -> ArqRedis | None:
    """懒加载 arq Redis 连接池。"""
    global _arq_pool
    if _arq_pool is None:
        settings = get_settings()
        if settings.redis_url:
            try:
                _arq_pool = await create_pool(settings.redis_url)
                logger.info("arq pool connected")
            except Exception as e:
                logger.warning(f"arq pool failed: {e}. Async tasks disabled, falling back to sync.")
                _arq_pool = None
    return _arq_pool


# ── POST /chat (v2.1: 异步任务提交) ──────────────────

@router.post("")
async def chat(request: ChatRequest):
    """提交分析任务。v2.1: 异步任务模式，立即返回 task_id。"""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    initial_state = await _build_initial_state(request)
    session_id = initial_state["session_id"]

    # 尝试异步任务模式
    arq = await _get_arq()
    if arq is not None:
        # ── Async: 提交任务到 arq 队列 ──
        task_id = await task_manager.create_task(
            session_id=session_id,
            user_query=request.query,
            initial_state=initial_state,
        )

        await arq.enqueue_job(
            "execute_analysis_job",
            task_id,
            initial_state,
            _job_id=task_id,
        )

        logger.info(f"Task enqueued: {task_id} (session={session_id})")
        return TaskSubmitResponse(
            task_id=task_id,
            status="queued",
            session_id=session_id,
        )

    # ── Fallback: 同步模式（Redis 不可用时） ──
    logger.info(f"Processing chat (sync fallback): session={session_id}")
    active_analyses.inc()
    start = time.monotonic()

    try:
        result = await analysis_graph.ainvoke(initial_state)
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        active_analyses.dec()
        raise HTTPException(status_code=500, detail=str(e))

    elapsed = time.monotonic() - start
    final_response = result.get("final_response", "处理完成")
    intent = result.get("intent", "")

    analysis_duration.labels(intent=intent).observe(elapsed)

    save_conversation(
        session_id=session_id,
        user_query=request.query,
        intent=intent,
        response=final_response,
        metadata={"elapsed": round(elapsed, 2), "timings": result.get("trace_timings", {})},
    )

    if result.get("report_markdown"):
        save_report(
            session_id=session_id,
            filename=request.filepath,
            report_markdown=result["report_markdown"],
        )

    active_analyses.dec()

    # Sync fallback 返回旧格式以兼容前端
    return {
        "session_id": session_id,
        "response": final_response,
        "intent": intent,
        "report_markdown": result.get("report_markdown", ""),
        "status": "completed",
        "task_id": f"sync_{session_id[:8]}",
    }


@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """SSE 流式分析（兼容旧接口）。"""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    initial_state = await _build_initial_state(request)
    session_id = initial_state["session_id"]
    active_analyses.inc()
    start = time.monotonic()

    async def event_generator():
        nonlocal start
        yield f"data: {json.dumps({'type': 'session', 'session_id': session_id}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'type': 'status', 'message': '开始分析...'}, ensure_ascii=False)}\n\n"

        try:
            result = await analysis_graph.ainvoke(initial_state)

            if result.get("intent"):
                yield f"data: {json.dumps({'type': 'intent', 'intent': result['intent'], 'reasoning': result.get('intent_reasoning', ''), 'sub_tasks': result.get('sub_tasks', [])}, ensure_ascii=False)}\n\n"

            if result.get("task_plan"):
                yield f"data: {json.dumps({'type': 'plan', 'tasks': result['task_plan']}, ensure_ascii=False)}\n\n"

            if result.get("analysis_output"):
                yield f"data: {json.dumps({'type': 'analysis_result', 'output': result['analysis_output'][:3000]}, ensure_ascii=False)}\n\n"

            if result.get("sql_results"):
                yield f"data: {json.dumps({'type': 'sql_result', 'columns': result['sql_columns'], 'rows': result['sql_results'][:100]}, ensure_ascii=False)}\n\n"

            if result.get("verify_issues"):
                yield f"data: {json.dumps({'type': 'verify', 'verified': result.get('verified'), 'confidence': result.get('verify_confidence', 0), 'issues': result['verify_issues']}, ensure_ascii=False)}\n\n"

            if result.get("charts"):
                yield f"data: {json.dumps({'type': 'charts', 'charts': result['charts']}, ensure_ascii=False)}\n\n"

            if result.get("report_markdown"):
                yield f"data: {json.dumps({'type': 'report', 'markdown': result['report_markdown']}, ensure_ascii=False)}\n\n"

            final_response = result.get("final_response", "处理完成")
            elapsed = time.monotonic() - start
            analysis_duration.labels(intent=result.get("intent", "unknown")).observe(elapsed)

            save_conversation(
                session_id=session_id,
                user_query=request.query,
                intent=result.get("intent", ""),
                response=final_response,
                metadata={"elapsed": round(elapsed, 2), "timings": result.get("trace_timings", {})},
            )

            yield f"data: {json.dumps({'type': 'final', 'response': final_response, 'timings': result.get('trace_timings', {})}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            logger.error(f"Stream error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"
        finally:
            active_analyses.dec()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ── 反馈 API ──────────────────────────────────────────

class FeedbackRequest(BaseModel):
    session_id: str
    rating: int | None = None   # 1-5
    helpful: int | None = None  # 1/0
    comment: str = ""


@router.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """用户提交分析反馈（👍/👎 + 评分 + 文字）。"""
    if not request.session_id:
        raise HTTPException(status_code=400, detail="session_id required")

    save_feedback(
        session_id=request.session_id,
        rating=request.rating,
        helpful=request.helpful,
        comment=request.comment,
    )
    return {"status": "ok", "message": "Feedback saved"}
