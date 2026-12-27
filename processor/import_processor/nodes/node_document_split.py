import sys
from common.logging.logger import logger, node_log
import json                 # step_5：json.dumps 把 chunks 转成字符串
import os                   # __main__ 测试里拼路径用
import re                   # step_2：正则判断是不是标题
from pathlib import Path    # step_5：拿 md_path 的父目录、拼 .json 路径
from typing import Any      # 类型标注 list[dict[str, Any]]
from langchain_text_splitters import RecursiveCharacterTextSplitter   # step_3：精细化切分器
from processor.import_processor.state import ImportGraphState
from utils.task_utils import add_running_task, add_done_task
#第一步先,拿到要用的数据打包出来，从state里面，文档切分需要拿到上一步的文件地址，拿到文件名，拿到文件内容
def step_1_validate_and_get_data(state):
    md_content = state["md_content"]
    md_path = state["md_path"]
    file_title = state["file_title"]
    if not md_content:
        logger.error("md_content 为空")
        raise ValueError("md_content 为空")
    if not md_path:
        logger.error("md_path 为空")
        raise ValueError("md_path 为空")
    if not file_title:
        logger.error("file_title 为空")
        raise ValueError("file_title 为空")

    return md_content, md_path, file_title


def step_2_split_document_by_title(md_content, file_title):
    # 1. 备料
    chunks: list[dict[str, Any]] = []        # 切好的块都放这
    # orphan_lines: list[str] = []             # 游离数据缓冲（还没遇到任何标题时的行）
    # has_flushed_first_chunk: bool = False    # 游离数据是否已经并进第一块（防止重复并）
    heading_stack: list[str|None] = [file_title,None,None,None,None,None]     # 标题栈：存当前路径上的各级标题
    current_title: str  = file_title         # 当前完整标题文本（"H2_H3" 这种）
    current_content_lines: list[str] = []    # 当前标题下的正文行缓冲
    is_code: bool = False                    # 是否在代码块内部
    last_level: int = 1                             #标题层级
    #用splitline函数切成行

    document_lines = md_content.splitlines()

    for line in document_lines:
        line_strip = line.strip()
        if not line_strip:
            continue

    #如果是代码块就直接压入

        if line_strip.startswith("```") or line_strip.startswith("~~~"):
            is_code=not is_code
            current_content_lines.append(line_strip)
            continue

        if is_code:
            current_content_lines.append(line_strip)
            continue
        #如果是标题就给结算结算一次
        if re.match(r"^#{1,6}\s.+", line_strip):
            heading_level = len(line_strip) - len(line_strip.lstrip("#"))#判断当前标题级别

            #结算
            if current_content_lines:
                chunks.append(
                    {
                        'title': current_title,
                        'file_title': file_title,
                        'content': current_title + ":" + "\n".join(current_content_lines),
                    }
                )
            elif current_title != file_title and heading_level <= last_level:  # 空节
                chunks.append({
                    "title": current_title,
                    "file_title": file_title,
                    "content": current_title + ":" + current_title,
                })
            current_content_lines = []

            #更新标题
            heading_stack[heading_level:] = [None] * (len(heading_stack) - heading_level)
            heading_stack[heading_level-1] = line_strip
            current_title = "_".join(h for h in heading_stack if h)#组装标题
            last_level = heading_level#更新标题层级
            continue
        current_content_lines.append(line_strip)
    if current_content_lines:
        chunks.append({
            "title": current_title,
            "file_title": file_title,
            "content": current_title + ":" + "\n".join(current_content_lines),
        })
    elif current_title != file_title:  # 文档以空标题结尾
        chunks.append({
            "title": current_title,
            "file_title": file_title,
            "content": current_title + ":" + current_title,
        })
    return chunks














@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)
    为什么叫这个名字: 将长文档切分成小的 Chunks (切片) 以便检索。
    未来要实现:
    1. 基于 Markdown 标题层级进行递归切分。
    2. 对过长的段落进行二次切分。
    3. 生成包含 Metadata (标题路径) 的 Chunk 列表。
    """
    return state

if __name__ == "__main__":
    md_path = r"D:\ShopKeeper\output\万用表RS-12的使用1\万用表RS-12的使用1_new.md"
    state = {
        "md_content": Path(md_path).read_text(encoding="utf-8"),
        "md_path": md_path,
        "file_title": "万用表RS-12的使用1",
    }

    # step_1
    md_content, md_path2, file_title = step_1_validate_and_get_data(state)
    logger.info(f"step_1 → 内容长度={len(md_content)} 路径={md_path2} 文件名={file_title}")

    # step_2
    chunks = step_2_split_document_by_title(md_content, file_title)
    logger.info(f"step_2 → 共 {len(chunks)} 块")
    for i, c in enumerate(chunks, start=1):
        logger.info(f"[{i}] title={c['title']!r} | content前25字={c['content'][:25]!r}")