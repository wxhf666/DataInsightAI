# DataInsight AI — PRD

> v0.4 | 2026-07 | 最后更新：2026-07-26

---

## 1. 产品概述

### 1.1 一句话描述

上传数据/文档/简历，用自然语言提问，AI 自动完成分析、可视化、报告生成。

### 1.2 解决的问题

| 痛点 | 解决方案 |
|------|---------|
| 业务人员不会写 Python/SQL | 自然语言 → AI 自动生成代码并执行 |
| 数据分析师重复做描述性统计 | AI 自动完成 EDA + 图表 + 报告 |
| HR 筛选简历耗时 | AI 六维评分 + STAR 改写建议 + JD 匹配 |
| 长文档阅读效率低 | 上传 PDF/Word，AI 摘要 + 问答 |
| 复杂分析任务中途崩溃 | Redis checkpoint 断点恢复，不重跑 |

### 1.3 目标用户

| 角色 | 典型场景 |
|------|---------|
| 数据分析师 | "分析巴西电商 Olist 数据集中评分低于 3 的订单特征" |
| 业务运营 | "上月销售额下滑，帮我找出原因" |
| HR / 猎头 | "分析这份简历，看看哪里需要改" |
| 管理者 | "把这份季度报告总结成 3 个要点" |

---

## 2. 用户故事

| ID | 角色 | 要做什么 | 目的 | 优先级 |
|----|------|---------|------|--------|
| US-01 | 数据分析师 | 上传 CSV，用自然语言问"各品类销售额排名" | 不用写 SQL | P0 |
| US-02 | 数据分析师 | 问"帮我找出异常订单"，AI 自动分析并生成图表 | 快速发现数据问题 | P0 |
| US-03 | 数据分析师 | 在多轮对话中追问，AI 记住上下文 | 渐进式深入分析 | P0 |
| US-04 | HR | 上传简历 PDF，获得六维评分 + 逐段修改建议 | 替代人工简历初审 | P1 |
| US-05 | HR | 粘贴 JD，AI 对比简历做匹配分析 | 快速筛候选人 | P1 |
| US-06 | 管理者 | 上传 Word 报告，AI 生成结构化摘要 | 快速消化长文档 | P1 |
| US-07 | 所有用户 | 提交任务后关闭页面，稍后回来看结果 | 长任务不阻塞 | P1 |
| US-08 | 所有用户 | 分析出错了能自动重试，不会白等 | 可靠性 | P0 |

---

## 3. 功能范围

### 3.1 已完成（v0.4）

| 模块 | 功能 | 版本 |
|------|------|------|
| 智能分析 | CSV/Excel 上传 → 自然语言 → Python 自动分析 | v0.1 |
| 智能分析 | 自然语言 → SQL 自动生成 + 执行 | v0.2 |
| 智能分析 | 图表自动生成（柱状图/折线图/饼图/散点图） | v0.2 |
| 智能分析 | Plan-Execute-Verify 三轮转多 Agent 编排 | v0.2 |
| 智能分析 | 任务 DAG 拆解 + 拓扑分层并行执行 | v0.4 |
| 文档分析 | PDF/Word 上传 → 摘要 + 问答 | v0.3 |
| 简历分析 | 结构解析 + 六维评分 + STAR 改写 + JD 匹配 | v0.3 |
| 可靠性 | 六层重试与降级防线 | v0.2 |
| 可靠性 | Redis 异步任务队列 + 断点恢复 + 进度推送 | v0.3 |
| 可靠性 | LLM 对话摘要驱动上下文压缩 | v0.4 |
| 基础设施 | FastAPI + Streamlit + Prometheus 监控 | v0.1 |
| 基础设施 | RAG 知识库（bge-m3 + ChromaDB） | v0.1 |

### 3.2 规划中（v0.5+）

| 模块 | 功能 | 优先级 |
|------|------|--------|
| 智能分析 | 多文件关联分析（跨表 JOIN） | P1 |
| 智能分析 | 分析报告导出 PDF | P1 |
| 智能分析 | 用户自定义分析模板 | P2 |
| 简历分析 | 批量简历对比排名 | P2 |
| 基础设施 | 用户登录 + 历史会话管理 | P1 |
| 基础设施 | Docker 一键部署 | P1 |

### 3.3 明确不做

- 实时流数据处理（Spark/Flink）
- BI 仪表盘编辑器（对标 Metabase/Superset）
- 多人协作编辑
- 移动端 App

---

## 4. 核心流程

### 4.1 整体架构

```mermaid
graph TB
    User[👤 用户] -->|上传文件 + 自然语言| UI[Streamlit 前端]
    UI -->|POST /chat| API[FastAPI 后端]
    API -->|enqueue| arq[arq 任务队列]
    arq -->|execute| Graph[LangGraph 编排引擎]
    Graph --> Redis[(Redis<br/>checkpoint + pub/sub)]

    Graph --> Intent[Intent Agent<br/>意图识别]
    Intent --> Retrieve[RAG 检索<br/>ChromaDB]
    Retrieve --> Planner[Planner Agent<br/>任务 DAG 拆解]
    Planner --> Executor[Executor Node<br/>拓扑分层并行执行]

    Executor --> Python[Data Analysis Agent<br/>pandas 自动分析]
    Executor --> SQL[SQL Agent<br/>SQLite 查询]
    Executor --> Chart[Chart Generator<br/>pyecharts 图表]

    Python --> Verify[Verify Agent<br/>四维质量审核]
    SQL --> Verify
    Chart --> Verify

    Verify -->|不通过| Executor
    Verify -->|通过| Reporter[Reporter Agent<br/>Markdown 报告]
    Reporter --> UI

    UI -.->|SSE 流式| User
```

### 4.2 Agent 编排流程（Plan-Execute-Verify）

```mermaid
sequenceDiagram
    participant U as 用户
    participant I as Intent Agent
    participant R as RAG 检索
    participant P as Planner Agent
    participant E as Executor
    participant V as Verify Agent
    participant RP as Reporter Agent

    U->>I: "分析评分低于3的订单特征"
    I->>I: 意图 = exploratory_analysis<br/>子任务 = [加载数据, 统计描述, 低分订单筛选, 特征对比]
    I->>R: 检索相关分析知识
    R-->>P: RAG context

    P->>P: 生成 Task DAG:<br/>t1: 加载订单表 []<br/>t2: 加载客户表 []<br/>t3: 合并 + 筛选低分 [t1,t2]<br/>t4: 特征对比分析 [t3]<br/>t5: 可视化 [t4]

    P->>E: 执行 Task DAG
    Note over E: 第0层: t1, t2 并行<br/>第1层: t3<br/>第2层: t4<br/>第3层: t5

    E-->>V: 分析结果 + 图表

    V->>V: 相关性? ✅<br/>完整性? ✅<br/>准确性? ✅<br/>可读性? ✅

    alt 验证不通过
        V-->>E: 修复建议 → 重新执行
    else 验证通过
        V-->>RP: 审核通过
    end

    RP-->>U: Markdown 报告 + 图表
```

### 4.3 重试与降级策略

```mermaid
graph TD
    Task[任务执行] --> L1{成功?}
    L1 -->|是| Done[✅ 完成]
    L1 -->|否| L2{tenacity 重试<br/>指数退避 3 次}
    L2 -->|成功| Done
    L2 -->|失败| L3{LLM 代码自修正<br/>传入错误信息}
    L3 -->|成功| Done
    L3 -->|失败| L4{简化 Prompt 重试<br/>降级复杂度}
    L4 -->|成功| Done
    L4 -->|失败| L5{统计摘要兜底<br/>describe/head}
    L5 --> Done

    Task -->|全局异常| Mid[全局中间件<br/>捕获 + 日志 + 返回部分结果]
    Mid --> Done
```

---

## 5. 关键设计决策

| 决策点 | 选型 | 备选 | 理由 |
|--------|------|------|------|
| Agent 框架 | LangGraph StateGraph | CrewAI, AutoGen | 需要显式状态流转 + checkpoint |
| LLM | DeepSeek V4 | GPT-4o, Qwen | 性价比最高，FIM 对代码生成友好，中文能力强 |
| 任务队列 | arq + Redis | Celery, RQ | 纯 Python asyncio，无需单独 Worker 进程管理 |
| 向量库 | ChromaDB | Milvus, Pinecone | 单机轻量，知识库文档 < 100 个无需分布式 |
| 前端 | Streamlit | Gradio, Next.js | 数据分析场景，Python 生态直接渲染 DataFrame |
| 数据库 | SQLite | PostgreSQL | 单用户/小团队场景，零运维 |
| 图表 | pyecharts | Plotly, ECharts | 中文文档好，配置灵活，Streamlit 兼容 |
| 上下文压缩 | LLM 增量摘要 | 纯截断, 滑动窗口 | 多轮对话需要语义保留，纯截断会丢失关键信息 |

---

## 6. Token 预算分配

不同 Agent 类型按权重分配上下文窗口（总额 8000 tokens，预留 4000 给 system prompt）：

| Agent | history | docs/RAG | SQL | analysis |
|-------|---------|----------|-----|----------|
| planner | 30% | 40% | 20% | 10% |
| data_analysis | 20% | 10% | 60% | 10% |
| reporter | 20% | 10% | 20% | 50% |
| verify | 10% | 10% | 40% | 40% |

---

## 7. 非功能需求

| 维度 | 目标 | 当前状态 |
|------|------|---------|
| 响应时间 | 首字 < 1s（SSE），完整分析 < 60s | ✅ |
| 可用性 | 分析失败自动降级，不白等 | ✅ 六层降级 |
| 并发 | 最大 5 个并发分析任务 | ✅ 可配置 |
| 数据安全 | API Key 认证 + 限流 | ✅ 可选启用 |
| 可恢复性 | 进程崩溃后从 checkpoint 恢复 | ✅ Redis |
| 可观测性 | Prometheus 指标 + 结构化日志 + 链路追踪 | ✅ |

---

## 8. 页面原型

→ [原型图预览](prototypes/index.html)

### 页面清单

| 页面 | 路由 | 说明 |
|------|------|------|
| 首页 — 数据分析 | `/` | 文件上传 + 输入框 + 会话历史 |
| 分析过程 | 内嵌卡片 | 任务计划 DAG + 实时进度条 |
| 分析结果 | 内嵌卡片 | Markdown 报告 + 图表 + SQL 结果表 |
| 简历分析 | `/resume` | 上传简历 + 六维雷达图 + 逐段建议 |
| 文档问答 | `/document` | 上传文档 + 摘要 + 追问 |

---

## 9. 里程碑

| 版本 | 日期 | 内容 |
|------|------|------|
| v0.1 | 2026-07-14 | 基础架构：FastAPI + Streamlit + LangGraph + RAG |
| v0.2 | 2026-07-14 | Plan-Execute-Verify 三轮转 + 六层降级 |
| v0.3 | 2026-07-21 | 简历分析 + 文档分析 + Redis 异步队列 + checkpoin |
| v0.4 | 2026-07-25 | 拓扑分层并行执行 + LLM 摘要上下文压缩 |
| v0.5 | 计划中 | 用户系统 + PDF 导出 + 多文件关联分析 |
