# Azure OpenAI GitHub Agent

这是一个基于 **Azure OpenAI 函数调用** 的智能代理，**仅支持调用两个 GitHub REST API**：

1. `GET https://api.github.com/search/repositories`  
2. `GET https://api.github.com/repos/{owner}/{repo}`  

## 项目结构

- `prompt_engineering.py` — 定义系统提示词与指令模板  
- `function_calling.py` — 工具 JSON schema、GitHub HTTP 客户端与执行逻辑  
- `agent_chatbot.py` — 单智能体循环，Azure 重试退避，工具并行调用，多轮对话状态管理，支持 **滚动 LLM 摘要**  
- `azure_openai_client.py` — 轻量级 Azure OpenAI 封装  
- `main.py` — CLI（支持单次或交互模式）  
- `app.py` — Web UI（运行方式：`streamlit run app.py`）  
- `streamlit_app.py` — 与 `app.py` 等效  

## 环境配置

```bash
cd your_project_directory
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# 编辑 .env: 设置 AZURE_OPENAI_*，可选设置 GITHUB_TOKEN（未设置时可能受限于 GitHub API 速率）
```

## 运行方式

### 单次运行
```bash
python main.py
python main.py "查找热门的 Python 机器学习仓库"
python main.py --trace-json "比较 microsoft/vscode 和 facebook/react"
```
> `--trace-json` 会输出工具调用与结果的 JSON trace，便于调试。

### 交互式多轮会话
```bash
python main.py -i
python main.py -i --no-banner
```
支持多轮追问与上下文保持，长对话自动摘要。

### CLI 流式输出
```bash
python main.py --stream -i
python main.py --stream "你的问题"
```
逐 token 打印答案，stderr 显示阶段信息。

### Web UI
```bash
streamlit run app.py
# 或
streamlit run streamlit_app.py
```
深色主题，流式输出，`st.status` 展示代理与 GitHub 阶段。

## 上下文与摘要

- `CONTEXT_SUMMARIZE_THRESHOLD` — 消息数超过阈值时，将旧内容折叠为滚动摘要（默认 `28`）  
- `CONTEXT_RECENT_KEEP` — 每次折叠后保留的最近消息数（默认 `10`）  

滚动摘要持久化：默认存储在项目根目录的 `memory.json`，可通过 `AGENT_PERSIST_MEMORY=0` 禁用。  
日志开关：`AGENT_STEP_LOG=1`。   

