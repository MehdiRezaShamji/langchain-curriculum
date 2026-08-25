# LangChain + LangGraph Curriculum

A structured 30-project curriculum building toward production-level AI engineering.
Each project maps a LangChain/LangGraph abstraction back to raw Python fundamentals —
the goal is not just to use the library but to understand what it's replacing.

**Stack:** Python · LangChain 1.3.15 · LangGraph 1.2.11 · Groq API · ChromaDB · LangSmith

---

## Background

Before this curriculum, I completed:
- **20 raw Python projects** building an agent skeleton from scratch (no frameworks)
- **6-project RAG Phase 1 series** — document loading, chunking, embeddings (sentence-transformers),
  ChromaDB, retriever functions, a basic RAG pipeline, and a conversational RAG agent — all in pure Python

This curriculum picks up from there, replacing hand-written implementations with
LangChain/LangGraph abstractions, one concept at a time.

---

## Curriculum

### Phase 1 — LangChain Core (Projects 1–6)

| # | Project | Concepts |
|---|---------|----------|
| 01 | ChatGroq + LangChain LLM Wrapper | ChatGroq, BaseChatModel, LangChain LLM interface |
| 02 | Prompt Templates | PromptTemplate, ChatPromptTemplate, message roles |
| 03 | LCEL — The Pipe Operator | Runnable protocol, `\|` operator, chain composition |
| 04 | Output Parsers + Pydantic | StrOutputParser, PydanticOutputParser, structured outputs |
| 05 | Memory Types | ConversationBufferMemory, message history, stateful chains |
| 06 | Tools with @tool Decorator | Tool creation, @tool decorator, schema inference |

### Phase 2 — Agents + Observability (Projects 7–10)

| # | Project | Concepts |
|---|---------|----------|
| 07 | ReAct Agent | create_react_agent (langgraph.prebuilt), tool-calling loop |
| 08 | LangSmith Tracing | Run tracing, LangSmith dashboard, observability setup |
| 09 | Callbacks + Streaming | Streaming tokens, BaseCallbackHandler, real-time output |
| 10 | Fallbacks + Retry | .with_fallbacks(), .with_retry(), RunnableLambda, resilience patterns |

### Phase 3 — RAG with LangChain (Projects 11+)

| # | Project | Concepts |
|---|---------|----------|
| 11 | LangChain RAG Chain | LCEL RAG pipeline, RunnablePassthrough, dict-fork pattern, ChromaDB, RecursiveCharacterTextSplitter |

---

## Project Structure

langchain-curriculum/
├── project_01_chatgroq_llm_wrapper/
├── project_02_prompt_templates/
├── project_03_lcel_pipe_operator/
├── project_04_output_parsers_pydantic/
├── project_05_memory_types/
├── project_06_tools_decorator/
├── project_07_react_agent/
├── project_08_langsmith_tracing/
├── project_09_callbacks_streaming/
├── project_10_fallbacks_retry/
├── project_11_rag_chain/
├── .env.example
├── .gitignore
└── README.md


---

## Setup

```bash
git clone https://github.com/your-username/langchain-curriculum
cd langchain-curriculum
python -m venv venv
venv\Scripts\activate                           # Windows
pip install langchain langchain-groq langchain-community langchain-text-splitters langgraph langsmith chromadb sentence-transformers
cp .env.example .env                            # then fill in your keys
```

---

## Environment Variables

GROQ_API_KEY=your_groq_api_key_here
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=your_project_name_here


---

## Key Version Notes

- **LangChain 1.3.15 + LangGraph 1.2.11** — `AgentExecutor` and `create_tool_calling_agent`
  are absent; correct pattern is `create_react_agent` from `langgraph.prebuilt`
- **`RecursiveCharacterTextSplitter`** lives in `langchain_text_splitters`, not `langchain.text_splitter`
- **LLM:** Groq model `openai/gpt-oss-120b` — `llama-3.3-70b-versatile` was deprecated by Groq in June 2026
- LangSmith tracing is active from Project 8 onwards