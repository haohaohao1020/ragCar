import os
import sys
import tempfile
import time
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from modules.rag_engine import RAGEngine
from modules.doc_loader import DocumentLoader
from config.config import (
    UPLOADED_DOCS_PATH,
    SAMPLE_DOCS_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K_RETRIEVAL,
    SIMILARITY_THRESHOLD,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_TOP_P,
)

st.set_page_config(
    page_title="汽车知识智能问答系统",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = RAGEngine()
if "system_initialized" not in st.session_state:
    st.session_state.system_initialized = False
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []


def initialize_system():
    with st.spinner("正在初始化系统..."):
        status = st.session_state.rag_engine.initialize()
        st.session_state.system_initialized = True
        st.session_state.chat_messages = st.session_state.rag_engine.get_chat_history()
        return status


def render_sidebar():
    with st.sidebar:
        st.title("🚗 汽车知识问答系统")
        st.markdown("---")

        if not st.session_state.system_initialized:
            if st.button("🔄 初始化系统", use_container_width=True):
                status = initialize_system()
                if status.get("vector_store"):
                    st.success("向量库加载成功")
                if status.get("llm_model"):
                    st.success("大模型加载成功")
                st.rerun()
        else:
            if st.button("🔄 重新初始化", use_container_width=True):
                st.session_state.system_initialized = False
                st.rerun()

        st.markdown("---")

        menu = option_menu(
            "功能菜单",
            ["💬 智能问答", "📚 知识库管理", "📋 历史记录", "⚙️ 系统配置"],
            icons=["chat", "book", "clock", "gear"],
            default_index=0,
            styles={
                "container": {"padding": "0!important", "background-color": "#f0f2f6"},
                "icon": {"color": "#1f77b4", "font-size": "18px"},
                "nav-link": {
                    "font-size": "15px",
                    "text-align": "left",
                    "margin": "0px",
                    "--hover-color": "#e0e0e0",
                },
                "nav-link-selected": {"background-color": "#1f77b4"},
            },
        )

        st.markdown("---")
        st.markdown("### 系统状态")
        if st.session_state.system_initialized:
            status = st.session_state.rag_engine.get_system_status()
            vs_status = status.get("vector_store", {})
            llm_status = status.get("llm_engine", {})

            st.info(f"📚 向量库: {vs_status.get('total_chunks', 0)} 条")
            st.info(f"🤖 大模型: {'已加载' if llm_status.get('is_loaded') else '未加载'}")
            st.info(f"💬 对话记录: {status.get('chat_history_count', 0)} 条")
        else:
            st.warning("系统未初始化")

        return menu


def render_qa_page():
    st.header("💬 汽车知识智能问答")
    st.markdown("---")

    if not st.session_state.system_initialized:
        st.warning("请先在侧边栏点击「初始化系统」")
        return

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("对话区")

        chat_container = st.container(height=500)
        with chat_container:
            for msg in st.session_state.chat_messages:
                if msg.role == "user":
                    with st.chat_message("user", avatar="👤"):
                        st.write(msg.content)
                elif msg.role == "assistant":
                    with st.chat_message("assistant", avatar="🤖"):
                        st.write(msg.content)
                        if msg.sources:
                            with st.expander("📖 查看参考资料"):
                                for i, source in enumerate(msg.sources, 1):
                                    st.markdown(f"**来源{i}** - 相似度: {source.get('score', 0):.2f}")
                                    st.info(source.get("content", "")[:200] + "...")

        st.markdown("---")

        user_input = st.text_area("请输入您的问题:", height=100, placeholder="例如：汽车发动机过热怎么办？")

        col_q1, col_q2, col_q3 = st.columns([1, 1, 2])
        with col_q1:
            use_rag = st.checkbox("启用RAG", value=True)
        with col_q2:
            if st.button("🗑️ 清空对话", use_container_width=True):
                st.session_state.rag_engine.clear_chat_history()
                st.session_state.chat_messages = []
                st.rerun()
        with col_q3:
            pass

        if st.button("🚀 发送问题", use_container_width=True, type="primary"):
            if user_input.strip():
                with st.spinner("正在思考..."):
                    response = st.session_state.rag_engine.query(user_input, use_rag=use_rag)
                    st.session_state.chat_messages = st.session_state.rag_engine.get_chat_history()
                st.rerun()

    with col2:
        st.subheader("快速提问")
        st.markdown("---")

        quick_questions = [
            "汽车发动机过热怎么办？",
            "如何判断刹车片需要更换？",
            "汽车保养周期是多久？",
            "电动汽车和燃油车有什么区别？",
            "如何判断电瓶是否亏电？",
            "汽车轮胎气压多少合适？",
            "新车磨合期需要注意什么？",
            "如何正确使用汽车空调？",
        ]

        for q in quick_questions:
            if st.button(f"❓ {q}", use_container_width=True, key=f"quick_{q}"):
                with st.spinner("正在思考..."):
                    response = st.session_state.rag_engine.query(q, use_rag=True)
                    st.session_state.chat_messages = st.session_state.rag_engine.get_chat_history()
                st.rerun()

        st.markdown("---")
        st.subheader("问答场景")
        st.markdown("""
        - 🔧 **故障咨询**: 汽车故障诊断与维修
        - 🛠️ **保养建议**: 日常保养与维护知识
        - 🚗 **车型解读**: 车型参数与特点介绍
        - 📚 **常识问答**: 汽车基础知识
        - 🛣️ **驾驶技巧**: 安全驾驶指南
        """)


def render_knowledge_page():
    st.header("📚 知识库管理")
    st.markdown("---")

    if not st.session_state.system_initialized:
        st.warning("请先在侧边栏点击「初始化系统」")
        return

    tab1, tab2, tab3 = st.tabs(["📤 上传文档", "📋 文档列表", "🔄 向量库操作"])

    with tab1:
        st.subheader("上传文档")
        st.markdown("支持 TXT、MD、PDF 格式的文档")

        uploaded_files = st.file_uploader(
            "选择要上传的文档:",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            st.info(f"已选择 {len(uploaded_files)} 个文件")

            file_paths = []
            for uploaded_file in uploaded_files:
                file_path = os.path.join(UPLOADED_DOCS_PATH, uploaded_file.name)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                file_paths.append(file_path)
                st.success(f"✓ 已上传: {uploaded_file.name}")

            st.session_state.uploaded_files = file_paths

            if st.button("🔄 开始处理文档", type="primary", use_container_width=True):
                with st.spinner("正在处理文档..."):
                    result = st.session_state.rag_engine.process_documents(file_paths)
                    if result["success"]:
                        st.success(f"✅ {result['message']}")
                        st.info(f"📊 共生成 {result['chunks_count']} 个文本块")
                    else:
                        st.error(f"❌ {result['message']}")

        st.markdown("---")
        st.subheader("加载示例文档")
        if st.button("📂 加载测试文档", use_container_width=True):
            sample_files = []
            if os.path.exists(SAMPLE_DOCS_PATH):
                for f in os.listdir(SAMPLE_DOCS_PATH):
                    sample_files.append(os.path.join(SAMPLE_DOCS_PATH, f))

            if sample_files:
                with st.spinner("正在处理示例文档..."):
                    result = st.session_state.rag_engine.process_documents(sample_files)
                    if result["success"]:
                        st.success(f"✅ {result['message']}")
                        st.info(f"📊 共生成 {result['chunks_count']} 个文本块")
                    else:
                        st.error(f"❌ {result['message']}")
            else:
                st.warning("未找到示例文档")

    with tab2:
        st.subheader("已上传文档")
        files = st.session_state.rag_engine.doc_loader.list_uploaded_files()

        if files:
            df = pd.DataFrame(files)
            df["upload_time"] = pd.to_datetime(df["upload_time"], unit="s")
            df.columns = ["文件名", "文件路径", "上传时间"]
            st.dataframe(df, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                if st.button("🗑️ 清空所有文档", use_container_width=True):
                    if st.session_state.rag_engine.doc_loader.delete_all_files():
                        st.success("已清空所有文档")
                        st.rerun()
            with col2:
                pass
        else:
            st.info("暂无上传的文档")

    with tab3:
        st.subheader("向量库操作")
        status = st.session_state.rag_engine.vector_store.get_vectorstore_stats()

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("文本块总数", status.get("total_chunks", 0))
        with col2:
            st.metric("状态", status.get("status", "未知"))
        with col3:
            st.metric("类型", status.get("type", "FAISS"))

        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 重建向量库", use_container_width=True):
                files = st.session_state.rag_engine.doc_loader.list_uploaded_files()
                if files:
                    st.session_state.rag_engine.vector_store.delete_vectorstore()
                    file_paths = [f["file_path"] for f in files]
                    with st.spinner("正在重建向量库..."):
                        result = st.session_state.rag_engine.process_documents(file_paths)
                        if result["success"]:
                            st.success("向量库重建成功")
                        else:
                            st.error(f"重建失败: {result['message']}")
                else:
                    st.warning("没有可处理的文档")

        with col2:
            if st.button("🗑️ 清空向量库", use_container_width=True):
                if st.session_state.rag_engine.clear_vectorstore():
                    st.success("向量库已清空")
                    st.rerun()


def render_history_page():
    st.header("📋 对话历史")
    st.markdown("---")

    if not st.session_state.system_initialized:
        st.warning("请先在侧边栏点击「初始化系统」")
        return

    history = st.session_state.rag_engine.get_chat_history()

    if not history:
        st.info("暂无对话记录")
        return

    col1, col2 = st.columns([4, 1])

    with col1:
        st.subheader(f"共 {len(history)//2} 轮对话")

    with col2:
        if st.button("🗑️ 清空历史", use_container_width=True):
            st.session_state.rag_engine.clear_chat_history()
            st.session_state.chat_messages = []
            st.success("历史记录已清空")
            st.rerun()

    st.markdown("---")

    for i in range(0, len(history), 2):
        user_msg = history[i] if i < len(history) else None
        assistant_msg = history[i + 1] if i + 1 < len(history) else None

        if user_msg and assistant_msg:
            with st.expander(f"📝 {user_msg.content[:50]}...", expanded=(i == 0)):
                st.markdown("**用户:**")
                st.info(user_msg.content)
                st.markdown("**助手:**")
                st.success(assistant_msg.content)

                if assistant_msg.sources:
                    st.markdown("**参考资料:**")
                    for j, source in enumerate(assistant_msg.sources, 1):
                        with st.expander(f"来源{j} - 相似度: {source.get('score', 0):.2f}"):
                            st.write(source.get("content", ""))


def render_config_page():
    st.header("⚙️ 系统配置")
    st.markdown("---")

    if not st.session_state.system_initialized:
        st.warning("请先在侧边栏点击「初始化系统」")
        return

    tab1, tab2, tab3 = st.tabs(["📝 切片参数", "🔍 检索参数", "🤖 模型参数"])

    with tab1:
        st.subheader("文档切片参数")
        st.markdown("调整这些参数会影响文档切分的粒度")

        chunk_size = st.slider(
            "块大小 (字符数)",
            min_value=100,
            max_value=2000,
            value=CHUNK_SIZE,
            step=50,
            help="每个文本块的最大字符数",
        )

        chunk_overlap = st.slider(
            "块重叠大小 (字符数)",
            min_value=0,
            max_value=500,
            value=CHUNK_OVERLAP,
            step=25,
            help="相邻文本块的重叠字符数，保证上下文连续性",
        )

        if st.button("💾 保存切片参数", use_container_width=True):
            st.session_state.rag_engine.update_params(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            st.success(f"已保存: chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")

    with tab2:
        st.subheader("检索参数")

        top_k = st.slider(
            "检索数量 (Top-K)",
            min_value=1,
            max_value=10,
            value=TOP_K_RETRIEVAL,
            help="返回的最相关文本块数量",
        )

        similarity_threshold = st.slider(
            "相似度阈值",
            min_value=0.1,
            max_value=0.9,
            value=SIMILARITY_THRESHOLD,
            step=0.05,
            help="过滤低于此阈值的结果",
        )

        if st.button("💾 保存检索参数", use_container_width=True):
            st.session_state.rag_engine.update_params(
                top_k=top_k,
                similarity_threshold=similarity_threshold,
            )
            st.success(f"已保存: top_k={top_k}, similarity_threshold={similarity_threshold}")

    with tab3:
        st.subheader("大模型参数")

        temperature = st.slider(
            "Temperature (随机性)",
            min_value=0.0,
            max_value=1.0,
            value=LLM_TEMPERATURE,
            step=0.1,
            help="值越大回答越随机，值越小回答越确定",
        )

        max_tokens = st.slider(
            "最大生成长度 (tokens)",
            min_value=256,
            max_value=4096,
            value=LLM_MAX_TOKENS,
            step=128,
            help="生成回答的最大token数",
        )

        top_p = st.slider(
            "Top-P (核采样)",
            min_value=0.5,
            max_value=1.0,
            value=LLM_TOP_P,
            step=0.05,
            help="控制生成的多样性",
        )

        if st.button("💾 保存模型参数", use_container_width=True):
            st.session_state.rag_engine.update_params(
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
            )
            st.success(f"已保存: temperature={temperature}, max_tokens={max_tokens}, top_p={top_p}")

    st.markdown("---")
    st.subheader("当前系统配置")
    status = st.session_state.rag_engine.get_system_status()
    st.json(status)


def main():
    menu = render_sidebar()

    if menu == "💬 智能问答":
        render_qa_page()
    elif menu == "📚 知识库管理":
        render_knowledge_page()
    elif menu == "📋 历史记录":
        render_history_page()
    elif menu == "⚙️ 系统配置":
        render_config_page()


if __name__ == "__main__":
    main()
