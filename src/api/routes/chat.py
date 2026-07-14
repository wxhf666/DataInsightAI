from __future__ import annotations

import uuid
import json
import asyncio
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from loguru import logger
from src.orchestrator.graph import analysis_graph
from src.orchestrator.state import AgentState
from src.db.crud import save_conversation, save_report
from src.rag.retriever import retriever


class ChatRequest(BaseModel):
    query: str
    filepath: str = ""
    schema_info: dict = {}
    session_id: str = ""


class ChatResponse(BaseModel):
    session_id: str
    response: str
    intent: str = ""
    report_markdown: str = ""


router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    session_id = request.session_id or uuid.uuid4().hex

    initial_state: AgentState = {
        "user_query": request.query,
        "filepath": request.filepath,
        "schema_info": request.schema_info,
        "rag_context": "",
        "intent": "",
        "sub_tasks": [],
        "intent_reasoning": "",
        "analysis_code": "",
        "analysis_output": "",
        "analysis_results": {},
        "analysis_success": False,
        "sql_query": "",
        "sql_columns": [],
        "sql_results": [],
        "sql_success": False,
        "report_markdown": "",
        "report_generated": False,
        "charts": [],
        "error": None,
        "final_response": "",
    }

    logger.info(f"Processing chat request: session={session_id}, query={request.query[:100]}")
    result = await analysis_graph.ainvoke(initial_state)

    final_response = result.get("final_response", "处理完成")
    intent = result.get("intent", "")

    save_conversation(
        session_id=session_id,
        user_query=request.query,
        intent=intent,
        response=final_response,
    )

    if result.get("report_markdown"):
        save_report(
            session_id=session_id,
            filename=request.filepath,
            report_markdown=result["report_markdown"],
        )

    return ChatResponse(
        session_id=session_id,
        response=final_response,
        intent=intent,
        report_markdown=result.get("report_markdown", ""),
    )


@router.post("/stream")
async def chat_stream(request: ChatRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    session_id = request.session_id or uuid.uuid4().hex

    initial_state: AgentState = {
        "user_query": request.query,
        "filepath": request.filepath,
        "schema_info": request.schema_info,
        "rag_context": "",
        "intent": "",
        "sub_tasks": [],
        "intent_reasoning": "",
        "analysis_code": "",
        "analysis_output": "",
        "analysis_results": {},
        "analysis_success": False,
        "sql_query": "",
        "sql_columns": [],
        "sql_results": [],
        "sql_success": False,
        "report_markdown": "",
        "report_generated": False,
        "charts": [],
        "error": None,
        "final_response": "",
    }

    async def event_generator():
        yield f"data: {json.dumps({'type': 'session', 'session_id': session_id}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'type': 'status', 'message': '开始分析...'}, ensure_ascii=False)}\n\n"

        try:
            result = await analysis_graph.ainvoke(initial_state)

            if result.get("intent"):
                yield f"data: {json.dumps({'type': 'intent', 'intent': result['intent'], 'reasoning': result.get('intent_reasoning', '')}, ensure_ascii=False)}\n\n"

            if result.get("analysis_output"):
                yield f"data: {json.dumps({'type': 'analysis_result', 'output': result['analysis_output'][:3000]}, ensure_ascii=False)}\n\n"

            if result.get("sql_results"):
                yield f"data: {json.dumps({'type': 'sql_result', 'columns': result['sql_columns'], 'rows': result['sql_results'][:100]}, ensure_ascii=False)}\n\n"

            if result.get("report_markdown"):
                yield f"data: {json.dumps({'type': 'report', 'markdown': result['report_markdown']}, ensure_ascii=False)}\n\n"

            final_response = result.get("final_response", "处理完成")
            save_conversation(
                session_id=session_id,
                user_query=request.query,
                intent=result.get("intent", ""),
                response=final_response,
            )

            yield f"data: {json.dumps({'type': 'final', 'response': final_response}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            logger.error(f"Stream error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
