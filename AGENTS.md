# AGENTS.md

## 技术栈

- Python 3.14
- LangChain（`langchain_community`）
- Chroma 向量数据库（Embedding + 检索）
- 智谱 ZhipuAI Embedding API（`embedding-3` 模型）
- DeepSeek Chat API（`deepseek-chat` 模型，通过 OpenAI 兼容接口）
- `python-dotenv` — 环境变量管理

## 目录结构

```
ks_ai/
├── AGENTS.md              # 本文件 — 项目规范
├── .env                   # 本地环境变量（不提交）
├── .env.example           # 环境变量模板（可提交）
├── .gitignore             # Git 排除规则
├── rag_demo.py            # 主程序 — RAG 问答系统
├── text.py                # 测试脚本 — DeepSeek Embedding 测试
└── 我的知识库/             # 知识库目录（纯文本，可公开）
    ├── 生活常识/
    │   ├── 用电安全.txt
    │   └── 饮水知识.txt
    ├── 计算机基础/
    │   ├── Python基础.txt
    │   └── 网络协议.txt
    └── 问答题库/
        ├── 常识问答1.txt
        └── 技术问答.txt
```

## 规范

1. **API Key 管理**：所有 API key 通过 `.env` 文件 + `os.getenv()` 读取，禁止硬编码。
2. **提交前检查**：确认 `.env` 在 `.gitignore` 中，`venv/` 不提交。
3. **编码**：UTF-8。
4. **依赖**：使用 `pip install python-dotenv` 安装依赖。
