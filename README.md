# RAG (Retrieval-Augmented Generation) 智能问答系统

基于 BGE 嵌入模型和 DeepSeek LLM 的 RAG 系统实现。

## 功能特性

- 本地嵌入模型,无需联网即可进行文档检索
- 支持 DeepSeek API 进行智能问答生成
- Streamlit Web界面,友好的用户体验
- 支持多种文档格式 (TXT, PDF, DOCX, MD)
- 智能文本分块和向量检索

## 项目结构

```
test/
├── app.py              # Streamlit Web应用
├── rag_system.py       # RAG核心系统
├── document_loader.py  # 文档加载器
├── vector_store.py     # 向量存储管理
├── llm_client.py       # DeepSeek API客户端
├── requirements.txt    # 依赖包
├── .env.example        # 环境变量示例
├── docs/               # 示例文档目录
└── README.md           # 项目说明
```

## 环境要求

- Python 3.8+
- Conda环境: class

## 快速开始

### 1. 安装依赖

```bash
conda activate class
pip install -r requirements.txt
```

### 2. 配置DeepSeek API (可选)

如果需要AI生成功能,需要配置DeepSeek API密钥:

**方式一: 通过Web界面**
- 启动应用后在侧边栏输入API密钥

**方式二: 通过环境变量**
```bash
# 复制示例文件
cp .env.example .env

# 编辑.env文件,填入你的API密钥
# 从 https://platform.deepseek.com 获取API密钥
```

### 3. 启动Web应用

```bash
streamlit run app.py
```

浏览器会自动打开 http://localhost:8501

## 使用说明

### 基本流程

1. **初始化系统**: 点击侧边栏的"初始化/重新加载系统"按钮
2. **添加文档**:
   - 上传单个文件: 使用文件上传器
   - 批量加载: 指定文档目录路径
3. **开始查询**:
   - 不启用LLM: 仅返回相关文档片段
   - 启用LLM: AI会基于文档生成自然语言回答

### 两种查询模式

**检索模式 (无需API)**
- 返回相关的文档片段
- 显示相似度得分
- 适合快速查阅文档

**AI问答模式 (需要API密钥)**
- AI基于检索到的文档生成回答
- 自然语言,更易理解
- 显示参考文档来源

## 技术架构

### 嵌入模型
- 使用本地 BGE-large-zh-v1.5 模型
- 中文优化,高质量语义表示
- 无需联网,完全本地运行

### 向量数据库
- ChromaDB 持久化存储
- 余弦相似度检索
- 支持大规模文档索引

### LLM集成
- DeepSeek API (兼容OpenAI格式)
- 基于检索内容生成回答
- 减少幻觉,提高准确性

## API密钥获取

1. 访问 https://platform.deepseek.com
2. 注册/登录账号
3. 在控制台创建API密钥
4. 复制到应用的API密钥输入框

## 常见问题

**Q: 没有API密钥能用吗?**
A: 可以!系统支持纯检索模式,只是不会生成AI回答。

**Q: 嵌入模型需要下载吗?**
A: 不需要,已使用本地缓存的模型。

**Q: 支持哪些文档格式?**
A: TXT, Markdown, PDF, Word (DOCX)

**Q: 如何添加更多文档?**
A: 通过侧边栏的文件上传或目录加载功能。
