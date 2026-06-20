# filename: rag_demo.py
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from zhipuai import ZhipuAI
# ========== 配置 ==========
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("❌ 请在 .env 中设置 DEEPSEEK_API_KEY")
if not ZHIPU_API_KEY:
    raise ValueError("❌ 请在 .env 中设置 ZHIPU_API_KEY")
KNOWLEDGE_BASE_DIR = "我的知识库"

# ========== 自定义智谱Embedding ==========
class ZhipuEmbeddings:
    def __init__(self, api_key):
        self.client = ZhipuAI(api_key=api_key)
    
    def embed_documents(self, texts):
        embeddings = []
        for text in texts:
            response = self.client.embeddings.create(
                model="embedding-3",
                input=text
            )
            embeddings.append(response.data[0].embedding)
        return embeddings
    
    def embed_query(self, query):
        response = self.client.embeddings.create(
            model="embedding-3",
            input=query
        )
        return response.data[0].embedding

# ========== 扫描知识库目录，加载所有 .txt 文件 ==========
def load_knowledge_base(kb_dir):
    """递归扫描知识库目录，加载所有 .txt 文件，附带分类元数据"""
    documents = []
    script_dir = os.path.dirname(os.path.abspath(__file__))
    kb_path = os.path.join(script_dir, kb_dir)
    if not os.path.exists(kb_path):
        print(f"\u26a0\ufe0f 未找到知识库目录: {kb_path}")
        return documents
    print(f"\U0001f4c1 正在扫描知识库: {kb_path}")
    for root, dirs, files in os.walk(kb_path):
        category = os.path.relpath(root, kb_path)
        for fname in sorted(files):
            if not fname.endswith(".txt"):
                continue
            fpath = os.path.join(root, fname)
            loader = TextLoader(fpath, encoding="utf-8")
            docs = loader.load()
            for doc in docs:
                doc.metadata["category"] = category
                doc.metadata["source"] = fname
            documents.extend(docs)
            print(f"  \U0001f4c4 已加载: {category}\\{fname}")
    print(f"\u2705 共加载 {len(documents)} 个文档")
    return documents

# ========== 加载与切分 ==========
documents = load_knowledge_base(KNOWLEDGE_BASE_DIR)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
docs = text_splitter.split_documents(documents)

# ========== 向量库 ==========
print("\U0001f4e6 正在建立向量索引...")
embeddings = ZhipuEmbeddings(ZHIPU_API_KEY)
vectorstore = Chroma.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ========== 配置DeepSeek ==========
os.environ["OPENAI_API_KEY"] = DEEPSEEK_API_KEY
os.environ["OPENAI_API_BASE"] = "https://api.deepseek.com/v1"
llm = ChatOpenAI(model_name="deepseek-chat", temperature=0)

# ========== RAG链 ==========
prompt = ChatPromptTemplate.from_template("""
根据以下知识库内容回答问题。只回答知识库里有的，没有就说不知道。

【知识库内容】
{context}

【问题】
{question}

【回答】
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ========== 问答 ==========
def ask(question):
    return rag_chain.invoke(question)

# ========== 启动 ==========
print("\u2705 智谱Embedding + DeepSeek RAG已启动")
while True:
    q = input("\n\U0001f4ac 问题（q退出）：")
    if q.lower() == "q":
        break
    print("\U0001f916 回答：", ask(q))
