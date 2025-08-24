设置RAG系统
poetry run python main.py --setup --url "https://langchain-ai.github.io/langgraph/llms-full.txt"

查询并评估召回率

# 简单查询
poetry run python main.py --question "如何在LangGraph中使用Functional API？"

# 查询并评估召回率（需要提供相关文档哈希值）
poetry run python main.py --question "如何在LangGraph中使用Functional API？" --evaluate --relevant-hashes '["hash1", "hash2", "hash3"]'

查看评估统计信息
poetry run python main.py --stats


交互式模式
poetry run python main.py --interactive