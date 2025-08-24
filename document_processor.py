import re
import hashlib
import logging
from typing import List, Tuple
from langchain_core.documents import Document
from pydantic import BaseModel, Field
import requests
from bs4 import BeautifulSoup
from enum import Enum

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BlockType(Enum):
    """文档块类型枚举"""
    SECTION = "section"
    CODE = "code"
    TIP = "tip"
    EXAMPLE = "example"
    REGULAR = "regular"


class DocumentChunk(BaseModel):
    content: str
    metadata: dict = Field(default_factory=dict)
    block_type: BlockType = BlockType.REGULAR
    section_title: str = ""
    code_language: str = ""
    chunk_hash: str = ""


class DocumentProcessor:
    def __init__(self, min_chunk_size: int = 200, max_chunk_size: int = 1000):
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

        # 定义Markdown模式
        self.section_pattern = re.compile(r'^(#+)\s+(.+)$', re.MULTILINE)
        self.code_pattern = re.compile(r'```(\w*)\n(.*?)```', re.DOTALL)
        self.special_block_pattern = re.compile(r'^(!!!|\\?\\?\\?)\s+(\w+)(.*?)(?=^!!!|^\\?\\?\\?|^#|\Z)',
                                                re.DOTALL | re.MULTILINE)

        logger.info(f"初始化文档处理器，最小块大小: {min_chunk_size}, 最大块大小: {max_chunk_size}")

    def _generate_chunk_hash(self, content: str) -> str:
        """生成内容哈希值"""
        return hashlib.md5(content.encode()).hexdigest()

    def load_document_from_url(self, url: str) -> str:
        """从URL加载文档内容"""
        logger.info(f"开始从URL加载文档: {url}")
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()

            # 对于原始文本文件，直接返回内容
            if url.endswith('.md') or url.endswith('.txt'):
                logger.info("文档类型为文本文件，直接返回内容")
                return response.text

            # 尝试解析HTML
            soup = BeautifulSoup(response.text, 'html.parser')

            # 提取文本内容
            text = soup.get_text()
            # 清理多余的空格和换行
            text = re.sub(r'\s+', ' ', text).strip()

            logger.info(f"成功从URL加载文档，内容长度: {len(text)} 字符")
            return text
        except Exception as e:
            logger.error(f"从URL加载文档时出错: {e}")
            # 如果HTML解析失败，返回原始文本
            return response.text

    def identify_block_type(self, content: str) -> Tuple[BlockType, str]:
        """识别内容块类型"""
        content = content.strip()

        # 检查是否是章节标题
        section_match = self.section_pattern.match(content)
        if section_match:
            return BlockType.SECTION, section_match.group(2)

        # 检查是否是代码块
        code_match = self.code_pattern.search(content)
        if code_match:
            return BlockType.CODE, code_match.group(1) or "text"

        # 检查是否是特殊块
        special_match = self.special_block_pattern.match(content)
        if special_match:
            block_type = special_match.group(1)
            if block_type == "!!!":
                return BlockType.TIP, special_match.group(2)
            elif block_type == "???":
                return BlockType.EXAMPLE, special_match.group(2)

        return BlockType.REGULAR, ""

    def semantic_split(self, text: str) -> List[DocumentChunk]:
        """基于语义的分割，保持内容完整性"""
        logger.info("开始语义分割文档")
        chunks = []

        # 首先按章节分割
        sections = re.split(r'(?=^# )', text, flags=re.MULTILINE)
        logger.info(f"检测到 {len(sections)} 个章节")

        for i, section in enumerate(sections):
            if not section.strip():
                continue

            logger.debug(f"处理章节 {i + 1}/{len(sections)}")

            # 检查是否是顶级章节
            if section.startswith('# '):
                # 处理顶级章节
                self._process_section(section, chunks, level=1)
            else:
                # 处理没有章节标记的内容（文档开头部分）
                self._process_regular_content(section, chunks)

        logger.info(f"语义分割完成，共生成 {len(chunks)} 个文档块")
        return chunks

    def _process_section(self, section_content: str, chunks: List[DocumentChunk], level: int):
        """处理章节内容"""
        # 提取章节标题
        lines = section_content.split('\n')
        title = lines[0].replace('#', '').strip()
        content = '\n'.join(lines[1:])

        logger.debug(f"处理章节: {title}")

        # 分割子章节
        sub_sections = re.split(r'(?=^#{2,' + str(level + 1) + r'} )', content, flags=re.MULTILINE)

        if len(sub_sections) == 1:
            # 没有子章节，直接处理内容
            self._process_content_with_blocks(content, chunks, title)
        else:
            # 有子章节，递归处理
            chunks.append(DocumentChunk(
                content=title,
                block_type=BlockType.SECTION,
                section_title=title,
                chunk_hash=self._generate_chunk_hash(title)
            ))

            for sub_section in sub_sections:
                if not sub_section.strip():
                    continue

                if sub_section.startswith('#' * (level + 1) + ' '):
                    self._process_section(sub_section, chunks, level + 1)
                else:
                    self._process_regular_content(sub_section, chunks)

    def _process_content_with_blocks(self, content: str, chunks: List[DocumentChunk], section_title: str):
        """处理包含特殊块的内容"""
        # 分割特殊块和常规内容
        parts = []
        last_end = 0

        # 查找所有特殊块
        for match in self.special_block_pattern.finditer(content):
            # 添加特殊块之前的内容
            if match.start() > last_end:
                regular_content = content[last_end:match.start()].strip()
                if regular_content:
                    parts.append(('regular', regular_content))

            # 添加特殊块
            parts.append((match.group(1), match.group(0)))
            last_end = match.end()

        # 添加最后的内容
        if last_end < len(content):
            regular_content = content[last_end:].strip()
            if regular_content:
                parts.append(('regular', regular_content))

        # 如果没有找到特殊块，直接处理整个内容
        if not parts:
            self._process_regular_content(content, chunks, section_title)
            return

        # 处理每个部分
        for part_type, part_content in parts:
            if part_type == 'regular':
                self._process_regular_content(part_content, chunks, section_title)
            else:
                block_type = BlockType.TIP if part_type == '!!!' else BlockType.EXAMPLE
                chunks.append(DocumentChunk(
                    content=part_content,
                    block_type=block_type,
                    section_title=section_title,
                    chunk_hash=self._generate_chunk_hash(part_content)
                ))

    def _process_regular_content(self, content: str, chunks: List[DocumentChunk], section_title: str = ""):
        """处理常规内容"""
        if not content.strip():
            return

        # 分割代码块和文本
        parts = []
        last_end = 0

        # 查找所有代码块
        for match in self.code_pattern.finditer(content):
            # 添加代码块之前的内容
            if match.start() > last_end:
                text_content = content[last_end:match.start()].strip()
                if text_content:
                    parts.append(('text', text_content))

            # 添加代码块
            parts.append(('code', match.group(0)))
            last_end = match.end()

        # 添加最后的内容
        if last_end < len(content):
            text_content = content[last_end:].strip()
            if text_content:
                parts.append(('text', text_content))

        # 如果没有找到代码块，直接处理整个内容
        if not parts:
            self._add_content_chunk(content, chunks, section_title)
            return

        # 处理每个部分
        for part_type, part_content in parts:
            if part_type == 'text':
                self._add_content_chunk(part_content, chunks, section_title)
            else:
                # 提取代码语言
                code_match = self.code_pattern.match(part_content)
                language = code_match.group(1) if code_match and code_match.group(1) else "text"

                chunks.append(DocumentChunk(
                    content=part_content,
                    block_type=BlockType.CODE,
                    section_title=section_title,
                    code_language=language,
                    chunk_hash=self._generate_chunk_hash(part_content)
                ))

    def _add_content_chunk(self, content: str, chunks: List[DocumentChunk], section_title: str):
        """添加内容块，根据需要分割"""
        if len(content) <= self.max_chunk_size:
            chunks.append(DocumentChunk(
                content=content,
                section_title=section_title,
                chunk_hash=self._generate_chunk_hash(content)
            ))
        else:
            # 按段落分割过长的内容
            paragraphs = re.split(r'\n\s*\n', content)
            current_chunk = ""

            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue

                if len(current_chunk) + len(para) + 2 > self.max_chunk_size and current_chunk:
                    chunks.append(DocumentChunk(
                        content=current_chunk,
                        section_title=section_title,
                        chunk_hash=self._generate_chunk_hash(current_chunk)
                    ))
                    current_chunk = para
                else:
                    if current_chunk:
                        current_chunk += "\n\n" + para
                    else:
                        current_chunk = para

            if current_chunk:
                chunks.append(DocumentChunk(
                    content=current_chunk,
                    section_title=section_title,
                    chunk_hash=self._generate_chunk_hash(current_chunk)
                ))

    def process_document(self, url: str) -> List[Document]:
        """处理文档并返回LangChain Document对象"""
        logger.info(f"开始处理文档: {url}")
        text = self.load_document_from_url(url)
        chunks = self.semantic_split(text)

        documents = []
        for i, chunk in enumerate(chunks):
            metadata = {
                "chunk_id": i,
                "source": url,
                "block_type": chunk.block_type.value,
                "section_title": chunk.section_title,
                "chunk_hash": chunk.chunk_hash,
                **chunk.metadata
            }

            if chunk.block_type == BlockType.CODE:
                metadata["code_language"] = chunk.code_language

            documents.append(Document(
                page_content=chunk.content,
                metadata=metadata
            ))

        logger.info(f"文档处理完成，共生成 {len(documents)} 个文档块")
        return documents