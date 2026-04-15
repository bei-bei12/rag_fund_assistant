import os
from typing import List, Dict, Any
import streamlit as st

# LangChain 相关导入
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_models.moonshot import MoonshotChat
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ======================== 配置区域 ========================
# Kimi API 配置（请替换为你的真实 Key，或设置环境变量 MOONSHOT_API_KEY）
MOONSHOT_API_KEY = os.getenv("MOONSHOT_API_KEY", "MOONSHOT_API_KEY") 
MOONSHOT_BASE_URL = "https://api.moonshot.cn/v1"
MOONSHOT_MODEL = "moonshot-v1-8k"   # 可选：moonshot-v1-8k, moonshot-v1-32k, moonshot-v1-128k

# Embedding 模型配置（使用免费的 HuggingFace 中文模型）
EMBEDDING_MODEL_NAME = "BAAI/bge-large-zh-v1.5"
# 若显存不足或无需 GPU，可设置 device='cpu'
EMBEDDING_DEVICE = "cpu"   # 或 "cuda"

# 向量数据库持久化目录
PERSIST_DIR = "chroma_db"

# ======================== 文档加载与切片 ========================
def load_documents(doc_dir: str = "docs") -> List:
    """加载 docs 目录下的所有 PDF 和 Word 文档"""
    documents = []
    if not os.path.exists(doc_dir):
        os.makedirs(doc_dir)
        st.warning(f"请将基金文档放入 {doc_dir} 目录")
        return documents
    
    for file in os.listdir(doc_dir):
        file_path = os.path.join(doc_dir, file)
        if file.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
        elif file.endswith(".docx"):
            loader = Docx2txtLoader(file_path)
            documents.extend(loader.load())
    return documents

def split_documents(documents: List, chunk_size: int = 500, chunk_overlap: int = 50) -> List:
    """将文档切分为小块"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        length_function=len,
    )
    return text_splitter.split_documents(documents)

# ======================== 向量数据库构建与加载 ========================
def get_embedding_model():
    """获取 HuggingFace Embedding 模型实例"""
    model_kwargs = {'device': EMBEDDING_DEVICE}
    encode_kwargs = {'normalize_embeddings': True}  # 余弦相似度需要归一化
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

def build_vectorstore(chunks: List, persist_dir: str = PERSIST_DIR) -> Chroma:
    """创建向量数据库并持久化"""
    embeddings = get_embedding_model()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    vectorstore.persist()
    return vectorstore

def load_vectorstore(persist_dir: str = PERSIST_DIR) -> Chroma:
    """从磁盘加载已存在的向量数据库"""
    embeddings = get_embedding_model()
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)

# ======================== 问答链构建 ========================
def get_qa_chain(vectorstore: Chroma) -> RetrievalQA:
    """返回一个简单的 RetrievalQA 链（无对话记忆）"""
    # 简化的 Prompt，不含 chat_history
    template = """你是一个专业的基金客服助手。请基于以下【检索到的内容】回答用户的问题。
如果你不知道答案，或者检索内容中没有相关信息，请直接说“根据现有文档，我无法回答这个问题”，不要编造答案。
在回答末尾，请列出你参考的文档片段（用引号括起来）。

【检索到的内容】
{context}

【用户问题】
{question}

【回答】："""
    
    prompt = PromptTemplate(template=template, input_variables=["context", "question"])
    
    llm = MoonshotChat(
        model=MOONSHOT_MODEL,
        moonshot_api_key=MOONSHOT_API_KEY,
        base_url=MOONSHOT_BASE_URL,
        temperature=0.3,
        max_tokens=1024
    )
    
    # 直接构建 chain，不使用 chain_type_kwargs 中的 memory
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        chain_type_kwargs={"prompt": prompt},   # 只传入 prompt
        return_source_documents=True
    )
    return qa

def answer_question(qa_chain: RetrievalQA, question: str) -> tuple:
    """执行问答并返回答案和来源"""
    result = qa_chain({"query": question})
    answer = result["result"]
    source_docs = result["source_documents"]
    sources = []
    for doc in source_docs:
        sources.append({
            "content": doc.page_content[:200] + "...",   # 截取前200字符
            "metadata": doc.metadata
        })
    return answer, sources