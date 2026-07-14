# DataInsight AI

智能数据分析 Agent 平台 — 上传数据文件，AI 自动完成数据分析和报告生成。

## 架构

```
Streamlit UI → FastAPI SSE → LangGraph Orchestrator
                              ├── Intent Agent (意图理解)
                              ├── Data Analysis Agent (pandas/代码执行/自纠错)
                              ├── SQL Agent (SQLite 查询)
                              ├── Reporter Agent (Markdown 报告)
                              └── RAG 知识库 (bge-m3 + ChromaDB)
```

## 快速启动

### 1. 环境准备

```bash
# 克隆项目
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
# 初始化数据库
python scripts/init_db.py

# 构建知识库 (可选，放入 knowledge_base/ 中的文档)
python scripts/build_knowledge_base.py
```

### 4. 启动

```bash
# 终端 1: 启动后端
uvicorn src.main:app --reload --port 8000

# 终端 2: 启动前端
streamlit run frontend/app.py --server.port 8501
```

访问 http://localhost:8501

## Docker 启动

```bash
docker-compose -f docker/docker-compose.yml up -d
```

## API 文档

启动后端后访问 http://localhost:8000/docs

### 接口

- `POST /upload` — 上传数据文件
- `POST /chat` — 同步分析对话
- `POST /chat/stream` — SSE 流式分析
- `GET /health` — 健康检查

## 技术栈

| 层级 | 技术 |
|------|------|
| Agent 框架 | LangGraph |
| LLM | DeepSeek V3 (OpenAI 兼容接口) |
| 向量数据库 | ChromaDB |
| Embedding | BAAI/bge-m3 |
| 分析执行 | pandas + SQLite |
| 前端 | Streamlit |
| 后端 | FastAPI + SSE |
| 可视化 | pyecharts |
