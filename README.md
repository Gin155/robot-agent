# 机器人任务规划 Agent

输入一句自然语言指令，Agent 自动拆解任务、调用工具、检索操作规范，输出可执行的动作序列。

## 功能
- 大模型任务拆解（DeepSeek API）
- 工具调用：物体位置查询、距离计算
- RAG 知识库检索：机器人操作安全规范
- 多轮工具调用循环，支持交互式输入

## 运行
pip install -r requirements.txt
在 .env 中配置 DEEPSEEK_API_KEY
python agent.py