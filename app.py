import streamlit as st
import os
from utils import (
    load_documents, split_documents, build_vectorstore,
    load_vectorstore, get_qa_chain, answer_question,
    PERSIST_DIR
)

# 页面配置
st.set_page_config(page_title="基金智能客服助手 (Kimi版)", layout="wide")
st.title("📈 基金智能客服助手")
st.markdown("基于 **Kimi API** + **RAG** 技术，从基金法律文档中检索并生成合规回答")

# 侧边栏：文档管理
with st.sidebar:
    st.header("📁 文档管理")
    if st.button("🔄 重新加载并建立索引"):
        with st.spinner("正在加载文档并建立向量索引..."):
            docs = load_documents("docs")
            if not docs:
                st.error("❌ 未在 docs 文件夹中找到任何 PDF 或 Word 文档，请先放入文件。")
            else:
                chunks = split_documents(docs)
                vectorstore = build_vectorstore(chunks)
                st.session_state["vectorstore"] = vectorstore
                st.success(f"✅ 成功加载 {len(docs)} 个文档，切分为 {len(chunks)} 个片段，已建立索引。")
    
    st.markdown("---")
    st.markdown("**📖 使用说明**")
    st.markdown("1. 将基金招募说明书（PDF/Word）放入 `docs` 文件夹")
    st.markdown("2. 点击左侧「重新加载并建立索引」")
    st.markdown("3. 在下方提问框输入问题")
    st.markdown("4. 回答会引用原始文档片段")
    st.markdown("5. 本系统使用 **Kimi API** 和 **免费Embedding模型**，不依赖OpenAI")
    
    # 显示当前向量库状态
    if "vectorstore" in st.session_state:
        st.success("✅ 向量库已就绪")
    else:
        # 尝试从磁盘加载已有数据库（如果存在）
        if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
            try:
                with st.spinner("正在从磁盘加载已有向量库..."):
                    st.session_state["vectorstore"] = load_vectorstore()
                st.success("✅ 成功加载已有向量库")
            except Exception as e:
                st.warning(f"⚠️ 加载已有向量库失败: {e}\n请点击上方按钮重新建立索引。")
        else:
            st.warning("⚠️ 尚未加载向量库，请点击上方按钮建立索引")

# 主区域：聊天界面
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("📚 查看引用来源"):
                for i, src in enumerate(msg["sources"]):
                    st.caption(f"来源 {i+1}: {src['metadata'].get('source', '未知')}")
                    st.text(src['content'])

# 用户输入
if prompt := st.chat_input("请输入关于基金的问题..."):
    # 显示用户消息
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 获取回答
    with st.chat_message("assistant"):
        with st.spinner("🤔 Kimi 正在思考中..."):
            if "vectorstore" not in st.session_state:
                st.error("❌ 请先在左侧加载文档并建立索引。")
                st.stop()
            vectorstore = st.session_state["vectorstore"]
            qa_chain = get_qa_chain(vectorstore) 
            answer, sources = answer_question(qa_chain, prompt)
            st.markdown(answer)
            if sources:
                with st.expander("📚 引用来源"):
                    for i, src in enumerate(sources):
                        st.caption(f"来源 {i+1}: {src['metadata'].get('source', '未知')}")
                        st.text(src['content'])
            # 保存到历史
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })