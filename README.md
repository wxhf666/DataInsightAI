# DataInsight AI

智能数据分析 & 简历评审 Agent 平台 — 上传文件，AI 自动完成数据分析、可视化、报告生成和简历优化建议。

## 架构

```
Streamlit UI → FastAPI SSE → LangGraph Orchestrator (Plan → Execute → Verify)
                              ├── Intent Agent         (意图识别 + 规则预检)
                              ├── Planner Agent         (任务 DAG 拆解)
                              ├── Data Analysis Agent   (pandas 分析 + 自纠错)
                              ├── SQL Agent             (SQLite 查询)
                              ├── Document Agent        (PDF/Word 内容分析)
                              ├── Resume Agent          (多维度评分 + STAR 改写 + JD 匹配)
                              ├── Verify Agent          (结果验证 + 自动修复)
                              ├── Reporter Agent        (Markdown 报告生成)
                              └── RAG 知识库            (bge-m3 + ChromaDB)
```

## 功能亮点

- **📊 数据分析** — 自然语言驱动，自动生成 Python/SQL 代码执行分析
- **📄 简历评审** — 六大维度评分 + JD 匹配度 + STAR 法则改写建议
- **🔄 失败恢复** — LLM 重试 → 简化 prompt → 数据摘要兜底，三级降级策略
- **✅ 结果验证** — Verify Agent 从相关性/完整性/准确性/可读性四维度验证
- **📈 监控体系** — Prometheus 指标 + 结构化 JSON 日志 + 链路追踪

## 快速启动

### 1. 环境准备

```bash
cd DataInsightAI

# 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置

```bash
copy .env.example .env
# 编辑 .env，填入 DeepSeek API Key
```

### 3. 初始化

```bash
# 数据库迁移
alembic upgrade head

# 构建知识库（可选，knowledge_base/ 中的文档会自动索引）
python scripts/build_knowledge_base.py
```

### 4. 启动

```bash
# 终端 1: 启动后端
uvicorn src.main:app --reload --port 8000

# 终端 2: 启动前端
python -m streamlit run frontend/app.py --server.port 8600
```

访问 http://localhost:8600

## Docker 启动

```bash
docker-compose -f docker/docker-compose.yml up -d
```

## API 文档

启动后端后访问 http://localhost:8000/docs

### 接口

| 端点 | 说明 |
|------|------|
| `POST /upload` | 上传数据/文档/简历文件 |
| `POST /chat` | 同步分析对话 |
| `POST /chat/stream` | SSE 流式分析 |
| `POST /chat/feedback` | 用户反馈（👍/👎） |
| `GET /metrics` | Prometheus 指标 |
| `GET /health` | 健康检查 |

## 项目结构

```
DataInsightAI/
├── frontend/
│   └── app.py                    # Streamlit 前端 v2.1（双模式）
├── src/
│   ├── agents/                   # 7 个专业 Agent
│   │   ├── intent_agent.py       # 意图识别（含简历规则预检）
│   │   ├── planner_agent.py      # 任务规划（DAG 拆解）
│   │   ├── data_analysis_agent.py
│   │   ├── sql_agent.py
│   │   ├── document_agent.py
│   │   ├── resume_agent.py       # 简历分析（评分 + JD 匹配 + STAR）
│   │   ├── verify_agent.py       # 结果验证
│   │   └── reporter_agent.py
│   ├── api/                      # FastAPI 路由 + 中间件
│   │   ├── routes/
│   │   │   ├── chat.py
│   │   │   └── upload.py
│   │   ├── dependencies.py       # 限流 + API Key 认证
│   │   └── middleware.py         # 全局异常处理
│   ├── config/                   # 配置分层
│   │   ├── base.py
│   │   ├── dev.py
│   │   └── prod.py
│   ├── db/                       # 数据库模型 + CRUD
│   ├── llm/                      # LLM 客户端 + Prompt 模板
│   ├── orchestrator/             # LangGraph StateGraph
│   ├── rag/                      # ChromaDB 检索
│   ├── tools/                    # 工具注册表 + Python/SQL 执行器
│   └── utils/                    # 日志/指标/上下文管理/文档解析
├── knowledge_base/               # RAG 知识文档（含简历写作指南）
├── migrations/                   # Alembic 迁移脚本
├── tests/                        # 分层测试
│   ├── unit/                     # 单元测试
│   ├── eval/                     # 离线评估集
│   └── conftest.py
├── docker/
├── pyproject.toml
└── requirements.txt
```

## 技术栈

| 层级 | 技术 |
|------|------|
| Agent 框架 | LangGraph + LangChain |
| LLM | DeepSeek V3（OpenAI 兼容接口） |
| 向量数据库 | ChromaDB |
| Embedding | BAAI/bge-m3 |
| 数据分析 | pandas + NumPy + SciPy + scikit-learn |
| SQL | SQLite（动态建表查询） |
| 可视化 | pyecharts + matplotlib |
| 文档解析 | PyMuPDF + python-docx + unstructured |
| 前端 | Streamlit |
| 后端 | FastAPI + SSE |
| 数据库 | SQLAlchemy + Alembic |
| 监控 | Prometheus + Loguru 结构化日志 |
| 重试 | tenacity（指数退避） |
