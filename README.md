# RAG 企业知识库系统

基于 Streamlit + BGE 嵌入 + DeepSeek LLM + ChromaDB 的企业级 RAG 问答系统。

## 功能特性

### 核心功能
- 🔍 智能文档检索和问答
- 📄 支持多种文档格式（TXT、PDF、DOCX、MD）
- 💬 多种应答风格（专业严谨、亲切友好、简洁高效、教师讲解）
- 🎯 拒答阈值机制，减少幻觉回答
- 📊 参考来源展示

### 企业级功能
- 🔐 用户认证系统（管理员/普通员工角色）
- 🏢 部门隔离（行政、人事、技术、财务）
- 📝 完整审计日志（JSON持久化）
- 📤 批量文档上传（单文件20MB限制）
- 👥 用户管理（管理员可添加/删除用户）

## 项目结构

```
rag_demo/
├── app.py                  # Streamlit Web 应用主界面
├── auth.py                 # 用户认证模块（新增）
├── audit.py                # 审计日志模块（新增）
├── department.py           # 部门管理模块（新增）
├── ingest.py               # 文档入库脚本（支持部门隔离）
├── vector_store.py         # 向量存储管理（支持部门隔离）
├── document_loader.py      # 文档加载器
├── embeddings.py           # DashScope 嵌入模型封装
├── llm_client.py           # DeepSeek LLM 客户端
├── rag_system.py           # RAG 核心系统
├── requirements.txt        # 依赖包
├── .env.example            # 环境变量示例
├── .gitignore              # Git 忽略配置
├── start.bat               # Windows 启动脚本
├── config/                 # 配置目录
│   └── users.json          # 用户数据（自动生成）
├── docs/                   # 文档目录（按部门隔离）
│   ├── 行政/
│   ├── 人事/
│   ├── 技术/
│   └── 财务/
├── chroma_db/              # 向量数据库（按部门隔离）
│   ├── 行政/
│   ├── 人事/
│   ├── 技术/
│   └── 财务/
└── logs/                   # 日志目录
    └── audit.json          # 审计日志
```

## 环境要求

- Python 3.8+
- Conda 环境: class

## 快速开始

### 1. 安装依赖

```bash
conda activate class
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
# 复制示例文件
cp .env.example .env

# 编辑 .env 文件，填入 API 密钥
# DEEPSEEK_API_KEY=your_api_key
# DASHSCOPE_API_KEY=your_api_key
```

### 3. 启动系统

**方式一：使用启动脚本（推荐）**
```bash
# Windows
start.bat

# 或手动启动
streamlit run app.py
```

**方式二：命令行入库**
```bash
# 入库所有部门文档
python ingest.py

# 入库指定部门文档
python ingest.py --department 技术
```

### 4. 登录系统

浏览器会自动打开 http://localhost:8501

**默认管理员账号：**
- 用户名: `admin`
- 密码: `admin123`

> ⚠️ 首次登录后请立即修改管理员密码！

## 使用说明

### 管理员功能

1. **用户管理**
   - 添加/删除用户
   - 设置用户角色和部门
   - 查看用户列表

2. **部门管理**
   - 切换查看各部门文档
   - 管理各部门知识库

3. **审计日志**
   - 查看系统操作记录
   - 包括登录、查询、上传等操作

### 普通员工功能

1. **文档查询**
   - 查询本部门知识库
   - 调整检索参数
   - 选择应答风格

2. **文档上传**
   - 上传文档到本部门
   - 支持批量上传
   - 单文件限制 20MB

### 部门隔离

- 每个部门有独立的文档目录和向量数据库
- 普通员工只能访问自己部门的文档
- 管理员可以访问所有部门的文档

### 审计日志

系统会自动记录以下操作：
- 用户登录（成功/失败）
- 文档查询（问题、检索结果）
- 文档上传（文件名、大小）
- 文档入库（部门、文档数、分块数）
- 用户管理（添加/删除用户）

日志保存在 `logs/audit.json` 文件中。

## API 密钥获取

### DeepSeek API
1. 访问 https://platform.deepseek.com
2. 注册/登录账号
3. 在控制台创建 API 密钥

### DashScope API（嵌入模型）
1. 访问 https://dashscope.aliyun.com
2. 注册/登录阿里云账号
3. 开通百炼服务并获取 API 密钥

## 常见问题

**Q: 默认管理员密码是什么？**
A: 默认管理员账号是 `admin`，密码是 `admin123`。首次登录后请立即修改密码。

**Q: 如何添加新部门？**
A: 目前支持固定四个部门（行政、人事、技术、财务）。如需添加新部门，请修改 `department.py` 中的 `DEPARTMENTS` 列表。

**Q: 文档上传后为什么检索不到？**
A: 上传文档后需要点击"重新入库"按钮，系统会重新处理文档并更新向量数据库。

**Q: 如何查看审计日志？**
A: 管理员登录后，在侧边栏的"管理员功能"中可以查看审计日志。

**Q: 普通员工可以切换部门吗？**
A: 不可以。普通员工只能访问自己所属部门的文档。

## 技术架构

### 嵌入模型
- DashScope API (text-embedding-v3)
- 支持 LangChain 接口
- 自动 L2 归一化

### 向量数据库
- ChromaDB 持久化存储
- 余弦相似度检索
- 按部门隔离存储

### LLM 集成
- DeepSeek API (兼容 OpenAI 格式)
- 基于检索内容生成回答
- 多种应答风格

## 更新日志

### v2.0.0 (企业版)
- ✅ 新增用户认证系统
- ✅ 新增部门隔离功能
- ✅ 新增审计日志系统
- ✅ 新增 DOCX 文档支持
- ✅ 优化批量上传逻辑
- ✅ 新增用户管理功能
- ✅ 更新项目文档

### v1.0.0
- 初始版本
- 基础 RAG 问答功能
- Streamlit Web 界面

## 许可证

MIT License
