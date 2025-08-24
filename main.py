from typing import List

from document_processor import DocumentProcessor
from vector_store import VectorStoreManager
from rag_graph import RAGGraph
import argparse
import os
import json
import logging

# 设置日志级别
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def setup_rag_system(url: str, clear_existing: bool = False):
    """设置RAG系统"""
    logger.info(f"开始设置RAG系统，URL: {url}")

    # 处理文档
    processor = DocumentProcessor()
    documents = processor.process_document(url)

    logger.info(f"成功处理 {len(documents)} 个文档块")
    logger.info("文档块类型统计:")

    # 统计块类型
    type_count = {}
    for doc in documents:
        block_type = doc.metadata.get("block_type", "unknown")
        type_count[block_type] = type_count.get(block_type, 0) + 1

    for block_type, count in type_count.items():
        logger.info(f"  {block_type}: {count}")

    # 创建向量存储
    vector_store = VectorStoreManager()

    if clear_existing:
        vector_store.clear_vectorstore()
        logger.info("已清空现有向量存储")

    vector_store.create_vectorstore(documents)

    logger.info("RAG系统设置完成！")


def query_rag_system(question: str, show_sources: bool = True, evaluate: bool = False,
                     relevant_hashes: List[str] = None):
    """查询RAG系统"""
    try:
        rag = RAGGraph()
        result = rag.invoke(question, evaluate, relevant_hashes)

        print(f"\n问题: {question}")
        print(f"\n答案: {result.answer}")

        # 显示召回率评估结果
        if evaluate and hasattr(result, 'recall_evaluation'):
            recall_info = result.recall_evaluation
            print(f"\n召回率评估:")
            print(f"  检索到的文档数: {recall_info['retrieved_count']}")
            print(f"  相关文档总数: {recall_info['relevant_count']}")
            print(f"  召回率: {recall_info['recall']:.2%}")
            print(f"  平均排名: {recall_info['mean_rank']:.2f}")

        if show_sources and result.documents:
            print(f"\n参考文档:")
            for i, doc in enumerate(result.documents):
                section_info = f" (来自: {doc.metadata.get('section_title', '未知章节')})" if doc.metadata.get(
                    'section_title') else ""
                block_type = doc.metadata.get('block_type', 'regular')
                print(f"\n文档 {i + 1}{section_info} [类型: {block_type}]:")

                # 根据内容类型格式化输出
                if block_type == 'code':
                    print(f"```{doc.metadata.get('code_language', '')}")
                    print(doc.page_content)
                    print("```")
                else:
                    print(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
        else:
            print("未找到相关文档")
    except Exception as e:
        logger.error(f"查询过程中出错: {e}")


def show_evaluation_stats():
    """显示评估统计信息"""
    vector_store = VectorStoreManager()
    stats = vector_store.get_evaluation_stats()

    print("\n评估统计信息:")
    print(f"  总评估次数: {stats.get('total_evaluations', 0)}")

    if stats.get('total_evaluations', 0) > 0:
        print(f"  平均召回率: {stats.get('average_recall', 0):.2%}")
        if stats.get('average_rank') != float('inf'):
            print(f"  平均排名: {stats.get('average_rank', 0):.2f}")

        # 显示最后一次评估
        last_eval = stats.get('last_evaluation')
        if last_eval:
            print(f"\n最后一次评估:")
            print(f"  查询: {last_eval.get('query', '未知')}")
            print(f"  时间: {last_eval.get('timestamp', '未知')}")
            print(f"  召回率: {last_eval.get('recall', 0):.2%}")


def interactive_mode():
    """交互式模式"""
    print("进入RAG系统交互模式，输入'quit'退出")

    try:
        rag = RAGGraph()
    except Exception as e:
        logger.error(f"初始化RAG系统失败: {e}")
        return

    while True:
        question = input("\n请输入问题: ").strip()

        if question.lower() in ['quit', 'exit', 'q']:
            break

        if not question:
            continue

        result = rag.invoke(question)

        print(f"\n答案: {result.answer}")

        if result.documents:
            print(f"\n参考了 {len(result.documents)} 个文档片段")
            for i, doc in enumerate(result.documents):
                section_info = f" (来自: {doc.metadata.get('section_title', '未知章节')})" if doc.metadata.get(
                    'section_title') else ""
                block_type = doc.metadata.get('block_type', 'regular')
                print(f"  片段 {i + 1}{section_info} [类型: {block_type}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG系统")
    parser.add_argument("--setup", help="设置RAG系统", action="store_true")
    parser.add_argument("--clear", help="清空现有向量存储", action="store_true")
    parser.add_argument("--url", help="文档URL", default="https://langchain-ai.github.io/langgraph/llms-full.txt")
    parser.add_argument("--question", help="查询问题")
    parser.add_argument("--interactive", help="进入交互模式", action="store_true")
    parser.add_argument("--no-sources", help="不显示来源", action="store_true")
    parser.add_argument("--evaluate", help="评估召回率", action="store_true")
    parser.add_argument("--relevant-hashes", help="相关文档哈希值列表(JSON格式)", type=json.loads)
    parser.add_argument("--stats", help="显示评估统计信息", action="store_true")

    args = parser.parse_args()

    # 检查DEEPSEEK_API_KEY是否设置
    if not os.getenv("DEEPSEEK_API_KEY"):
        logger.warning("DEEPSEEK_API_KEY环境变量未设置")
        print("警告: DEEPSEEK_API_KEY环境变量未设置")
        print("请设置环境变量: export DEEPSEEK_API_KEY=your_api_key")

    if args.setup:
        setup_rag_system(args.url, args.clear)
    elif args.question:
        query_rag_system(args.question, not args.no_sources, args.evaluate, args.relevant_hashes)
    elif args.interactive:
        interactive_mode()
    elif args.stats:
        show_evaluation_stats()
    else:
        print("请提供以下参数之一:")
        print("  --setup: 设置RAG系统")
        print("  --question: 查询问题")
        print("  --interactive: 进入交互模式")
        print("  --stats: 显示评估统计信息")