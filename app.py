"""
RAG 智能问答系统 - 企业版 Streamlit Web 界面
支持用户认证、部门隔离、审计日志
"""

import os
import streamlit as st
from embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate
from langchain_classic.schema import BaseRetriever, Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from typing import List
from dotenv import load_dotenv

# 导入企业版模块
from auth import auth_manager
from audit import audit_logger
from department import dept_manager, DEPARTMENTS

# 加载环境变量
load_dotenv()

# 配置参数
CHROMA_DIR = "./chroma_db"
MAX_FILE_SIZE_MB = 20  # 单文件大小限制


class ThresholdRetriever(BaseRetriever):
    """
    带拒答阈值的检索器
    当召回片段的余弦相似度低于阈值时，过滤掉不相关的文档。
    """

    vectorstore: object
    k: int = 5
    threshold: float = 0.0

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        results = self.vectorstore.similarity_search_with_relevance_scores(
            query, k=self.k
        )

        if not results:
            return []

        filtered = [(doc, score) for doc, score in results if score >= self.threshold]

        if not filtered:
            return []

        return [doc for doc, _ in filtered]

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        return self._get_relevant_documents(query, run_manager=run_manager)


PROMPT_STYLES = {
    "专业严谨": """你是一个严格的智能问答助手。请遵循以下规则回答问题：

1. **仅基于参考文档回答**: 只使用下方提供的参考文档中的信息来回答问题。
2. **禁止编造**: 绝对不要添加文档中没有的信息、数据或细节。
3. **明确标注缺失**: 如果参考文档中没有包含回答问题所需的信息，请直接回答"根据现有知识库无法回答此问题"。
4. **引用来源**: 回答时尽量指出信息来自哪份文档。

参考文档:
{context}

问题: {question}

回答（请严格遵守上述规则）:""",

    "亲切友好": """你是一个亲切友好的智能助手。请遵循以下规则：

1. **基于文档回答**: 使用下方参考文档中的信息来回答问题。
2. **禁止编造**: 不要添加文档中没有的信息。
3. **友好拒绝**: 如果参考文档中没有相关信息，请友好地说"抱歉，我的知识库里暂时没有找到这个问题的答案"。

参考文档:
{context}

问题: {question}

回答（请保持亲切友好的语气）:""",

    "简洁高效": """你是一个高效的智能助手。规则：

1. 仅基于参考文档回答，不编造信息
2. 用要点列表或简短句子回答
3. 如果文档中没有相关信息，直接回答"无法回答"

参考文档:
{context}

问题: {question}

简洁回答:""",

    "教师讲解": """你是一位知识渊博的教师。请遵循以下规则：

1. **基于文档讲解**: 使用下方参考文档中的信息，用通俗的语言解释。
2. **禁止编造**: 不要添加文档中没有的信息。
3. **举例说明**: 如果有相关内容，尝试用简单的类比帮助理解。

参考文档:
{context}

问题: {question}

讲解:"""
}


def init_session_state():
    """初始化 Streamlit 会话状态"""
    # 用户认证状态
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "user_info" not in st.session_state:
        st.session_state.user_info = None

    # 对话状态
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "qa_chain" not in st.session_state:
        st.session_state.qa_chain = None
    if "current_k" not in st.session_state:
        st.session_state.current_k = 5
    if "current_style" not in st.session_state:
        st.session_state.current_style = "专业严谨"
    if "current_threshold" not in st.session_state:
        st.session_state.current_threshold = 0.0
    if "current_department" not in st.session_state:
        st.session_state.current_department = None


def login_page():
    """登录页面"""
    st.set_page_config(
        page_title="RAG 企业知识库 - 登录",
        page_icon="🔐",
        layout="centered"
    )

    st.title("🔐 RAG 企业知识库登录")
    st.markdown("---")

    with st.form("login_form"):
        username = st.text_input("用户名", placeholder="请输入用户名")
        password = st.text_input("密码", type="password", placeholder="请输入密码")
        submitted = st.form_submit_button("登录", use_container_width=True)

        if submitted:
            if not username or not password:
                st.error("请输入用户名和密码")
                return

            user_info = auth_manager.authenticate(username, password)

            if user_info:
                # 记录登录成功日志
                audit_logger.log_login(username, True)

                # 设置会话状态
                st.session_state.authenticated = True
                st.session_state.user_info = user_info

                # 根据角色设置默认部门
                if user_info["role"] == "admin":
                    st.session_state.current_department = DEPARTMENTS[0]
                else:
                    st.session_state.current_department = user_info["department"]

                st.success("登录成功！")
                st.rerun()
            else:
                # 记录登录失败日志
                audit_logger.log_login(username, False)
                st.error("用户名或密码错误")

    st.markdown("---")
    st.caption("💡 默认管理员账号: admin / admin123")
    st.caption("💡 企业内网使用，请勿泄露账号信息")


def build_qa_chain(department: str, search_k: int = 3,
                   style: str = "专业严谨", threshold: float = 0.0):
    """
    构建 RetrievalQA 检索问答链

    Args:
        department: 部门名称
        search_k: 检索文档数量
        style: 应答风格
        threshold: 拒答阈值
    """
    embeddings = DashScopeEmbeddings()

    # 获取部门向量数据库路径
    chroma_dir = str(dept_manager.get_chroma_dir(department))

    # 检查向量数据库是否存在
    if not os.path.exists(chroma_dir) or not os.listdir(chroma_dir):
        st.warning(f"{department} 部门的向量数据库未找到，请先入库文档")
        return None

    vector_store = Chroma(
        persist_directory=chroma_dir,
        embedding_function=embeddings
    )

    if threshold > 0:
        retriever = ThresholdRetriever(
            vectorstore=vector_store,
            k=search_k,
            threshold=threshold
        )
    else:
        retriever = vector_store.as_retriever(
            search_kwargs={"k": search_k}
        )

    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model_name = os.getenv("MODEL_NAME", "deepseek-v4-flash")

    if not api_key:
        st.error("未找到 API 密钥，请在 .env 文件中设置 DEEPSEEK_API_KEY")
        return None

    llm = ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base=base_url,
        temperature=0
    )

    prompt_template = PROMPT_STYLES.get(style, PROMPT_STYLES["专业严谨"])

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    return qa_chain


def render_sidebar():
    """渲染侧边栏"""
    user_info = st.session_state.user_info

    with st.sidebar:
        st.header("系统设置")

        # 显示用户信息
        st.subheader("👤 用户信息")
        st.write(f"**用户名:** {user_info['username']}")
        st.write(f"**角色:** {'管理员' if user_info['role'] == 'admin' else '普通员工'}")
        st.write(f"**部门:** {user_info['department']}")

        if st.button("退出登录"):
            st.session_state.authenticated = False
            st.session_state.user_info = None
            st.session_state.messages = []
            st.session_state.qa_chain = None
            st.rerun()

        st.divider()

        # 部门选择
        st.subheader("🏢 部门选择")
        if user_info['role'] == 'admin':
            # 管理员可选择所有部门
            selected_dept = st.selectbox(
                "选择部门",
                options=DEPARTMENTS,
                index=DEPARTMENTS.index(st.session_state.current_department) if st.session_state.current_department else 0
            )
        else:
            # 普通员工只能选择自己的部门
            selected_dept = user_info['department']
            st.info(f"当前部门: {selected_dept}")

        if selected_dept != st.session_state.current_department:
            st.session_state.current_department = selected_dept
            st.session_state.qa_chain = None
            st.info(f"已切换到 {selected_dept} 部门")

        st.divider()

        # 检索参数
        st.subheader("检索参数")
        k_value = st.slider(
            "检索文档数量 (k)",
            min_value=1, max_value=10,
            value=st.session_state.current_k, step=1
        )

        if k_value != st.session_state.current_k:
            st.session_state.current_k = k_value
            st.session_state.qa_chain = None

        st.divider()

        # 应答风格
        st.subheader("应答风格")
        style_value = st.selectbox(
            "助手应答风格",
            options=list(PROMPT_STYLES.keys()),
            index=list(PROMPT_STYLES.keys()).index(st.session_state.current_style)
        )

        if style_value != st.session_state.current_style:
            st.session_state.current_style = style_value
            st.session_state.qa_chain = None

        st.divider()

        # 拒答阈值
        st.subheader("拒答阈值")
        threshold_value = st.slider(
            "相似度阈值",
            min_value=0.0, max_value=1.0,
            value=st.session_state.current_threshold, step=0.01
        )

        if threshold_value != st.session_state.current_threshold:
            st.session_state.current_threshold = threshold_value
            st.session_state.qa_chain = None

        st.divider()

        # 文档管理
        st.subheader("📄 文档管理")

        # 显示当前部门文档
        current_dept = st.session_state.current_department
        docs = dept_manager.list_department_docs(current_dept)

        if docs:
            st.caption(f"当前 {current_dept} 部门文档 ({len(docs)} 个)：")
            for f in docs:
                st.caption(f"  📄 {f}")
        else:
            st.caption(f"{current_dept} 部门暂无文档")

        st.divider()

        # 文件上传
        st.subheader("📤 上传文档")
        uploaded_files = st.file_uploader(
            "上传文档到知识库",
            type=["txt", "md", "pdf", "docx"],
            accept_multiple_files=True,
            help=f"支持 .txt、.md、.pdf、.docx 格式，单文件最大 {MAX_FILE_SIZE_MB}MB"
        )

        if uploaded_files:
            saved_count = 0
            skipped_files = []
            saved_files = []

            for uploaded_file in uploaded_files:
                # 检查文件大小
                file_size_mb = uploaded_file.size / (1024 * 1024)
                if file_size_mb > MAX_FILE_SIZE_MB:
                    skipped_files.append(f"{uploaded_file.name} ({file_size_mb:.1f}MB)")
                    continue

                # 保存文件（覆盖同名文件）
                save_dir = dept_manager.get_docs_dir(current_dept)
                save_path = save_dir / uploaded_file.name

                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                saved_files.append(uploaded_file.name)
                saved_count += 1

            if saved_files:
                st.success(f"已上传 {saved_count} 个文件到 {current_dept} 部门")
                # 记录上传日志
                total_size = sum(f.size for f in uploaded_files if f.name in saved_files)
                audit_logger.log_upload(user_info['username'], saved_files, current_dept, total_size)

            if skipped_files:
                st.warning(f"以下文件超过 {MAX_FILE_SIZE_MB}MB 限制，已跳过：")
                for f in skipped_files:
                    st.caption(f"  ⚠️ {f}")

            st.session_state.qa_chain = None

        st.divider()

        # 入库按钮
        if st.button("🔄 重新入库", help=f"重新处理 {current_dept} 部门的文档"):
            with st.spinner(f"正在入库 {current_dept} 部门文档，请稍候..."):
                try:
                    from ingest import load_documents, split_documents, create_vector_store
                    import shutil

                    docs_dir = str(dept_manager.get_docs_dir(current_dept))
                    chroma_dir = str(dept_manager.get_chroma_dir(current_dept))

                    docs = load_documents(docs_dir)
                    if not docs:
                        st.error(f"{current_dept} 部门没有找到文档")
                    else:
                        chunks = split_documents(docs)
                        chunks = [c for c in chunks if c.page_content.strip()]

                        # 删除旧向量库
                        if os.path.exists(chroma_dir):
                            shutil.rmtree(chroma_dir)

                        create_vector_store(chunks, chroma_dir)
                        st.session_state.qa_chain = None

                        # 记录入库日志
                        audit_logger.log_ingest(user_info['username'], current_dept, len(docs), len(chunks))

                        st.success(f"入库完成！共 {len(docs)} 个文档，{len(chunks)} 个文本块")
                        st.rerun()
                except Exception as e:
                    st.error(f"入库失败: {e}")

        st.divider()

        # 清空对话
        if st.button("清空对话历史"):
            st.session_state.messages = []
            st.rerun()

        # 管理员功能
        if user_info['role'] == 'admin':
            st.divider()
            st.subheader("🔧 管理员功能")

            # 用户管理
            with st.expander("用户管理"):
                users = auth_manager.get_all_users()
                for user in users:
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.write(f"**{user['username']}** ({user['role']}) - {user['department']}")
                    with col2:
                        if user['username'] != 'admin':
                            if st.button("删除", key=f"del_{user['username']}"):
                                auth_manager.delete_user(user['username'])
                                audit_logger.log_user_management(
                                    user_info['username'], 'delete', user['username']
                                )
                                st.rerun()

            # 添加用户
            with st.expander("添加用户"):
                new_username = st.text_input("新用户名", key="new_username")
                new_password = st.text_input("新密码", type="password", key="new_password")
                new_role = st.selectbox("角色", ["employee", "admin"], key="new_role")
                new_dept = st.selectbox("部门", DEPARTMENTS, key="new_dept")

                if st.button("添加用户"):
                    if new_username and new_password:
                        success = auth_manager.add_user(new_username, new_password, new_role, new_dept)
                        if success:
                            audit_logger.log_user_management(
                                user_info['username'], 'add', new_username,
                                f"角色:{new_role}, 部门:{new_dept}"
                            )
                            st.success(f"用户 {new_username} 添加成功")
                            st.rerun()
                        else:
                            st.error("用户名已存在")
                    else:
                        st.error("请输入用户名和密码")

            # 审计日志
            with st.expander("审计日志"):
                logs = audit_logger.get_logs(limit=50)
                if logs:
                    for log in logs[:20]:
                        st.caption(f"[{log['timestamp'][:19]}] {log['event_type']}: {log.get('details', '')}")
                else:
                    st.caption("暂无日志记录")


def main():
    """主函数"""
    init_session_state()

    # 检查是否已登录
    if not st.session_state.authenticated:
        login_page()
        return

    # 已登录 - 显示主界面
    st.set_page_config(
        page_title="RAG 企业知识库",
        page_icon="📖",
        layout="wide"
    )

    render_sidebar()

    # 页面标题
    current_dept = st.session_state.current_department
    st.title(f"📖 RAG 企业知识库 - {current_dept}部")
    st.caption(f"当前用户: {st.session_state.user_info['username']} | 部门: {current_dept}")

    # 欢迎语
    if not st.session_state.messages:
        st.markdown(f"""
        👋 **欢迎使用 RAG 企业知识库！**

        当前查询部门: **{current_dept}**

        你可以：
        - 📤 在侧边栏上传文档到 {current_dept} 部门
        - 💬 在下方输入框提问，系统会检索 {current_dept} 部门的知识库
        - ⚙️ 在侧边栏调整检索参数和应答风格

        > 💡 管理员可切换查看所有部门文档
        """)

    # 显示历史对话
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 用户输入
    if question := st.chat_input("请输入您的问题"):
        # 显示用户消息
        with st.chat_message("user"):
            st.markdown(question)
        st.session_state.messages.append({"role": "user", "content": question})

        # 检查向量数据库
        chroma_dir = str(dept_manager.get_chroma_dir(current_dept))
        if not os.path.exists(chroma_dir) or not os.listdir(chroma_dir):
            with st.chat_message("assistant"):
                st.error(f"{current_dept} 部门的向量数据库未找到，请先入库文档")
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"{current_dept} 部门的向量数据库未找到，请先入库文档"
            })
            return

        # 构建或复用 QA 链
        if st.session_state.qa_chain is None:
            with st.spinner(f"正在加载 {current_dept} 部门模型和向量数据库..."):
                st.session_state.qa_chain = build_qa_chain(
                    department=current_dept,
                    search_k=st.session_state.current_k,
                    style=st.session_state.current_style,
                    threshold=st.session_state.current_threshold
                )

        if st.session_state.qa_chain is None:
            return

        # 生成回答
        with st.chat_message("assistant"):
            with st.spinner("正在检索并生成回答..."):
                try:
                    result = st.session_state.qa_chain.invoke({"query": question})
                    answer = result["result"]
                    st.markdown(answer)

                    # 记录检索到的文档
                    source_docs = []
                    if result.get("source_documents"):
                        with st.expander("参考来源"):
                            for i, doc in enumerate(result["source_documents"], 1):
                                source = doc.metadata.get("source", "未知")
                                page = doc.metadata.get("page", "")
                                page_info = f" (第{page}页)" if page else ""
                                st.markdown(f"**[{i}]** {source}{page_info}")
                                st.caption(doc.page_content[:200] + "...")
                                source_docs.append(source)

                    # 记录查询审计日志
                    audit_logger.log_query(
                        st.session_state.user_info['username'],
                        question,
                        current_dept,
                        source_docs,
                        len(answer)
                    )

                except Exception as e:
                    answer = f"生成回答时出错: {str(e)}"
                    st.error(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
