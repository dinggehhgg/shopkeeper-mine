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
    #用splitlines函数切成行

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

CHUNK_SIZE = 500        # 一个子块的目标长度
CHUNK_OVERLAP = 50      # 相邻子块重叠 50 字，防止一句话被切两半
CHUNK_MIN = 400         # 小于它 → 算碎块，后面要考虑合并
CHUNK_MAX_SIZE = 700    # 合并后的天花板，超过就不合

#step_3 精细化切分
def _split_chunk_content(chunk):
    #定义返回值
    sub_chunks = []#切后的属性
    context=chunk["content"]
    title = chunk["title"]+':'
    real_context=context[len(title):]
    chunk_min_size = CHUNK_MIN - len(title)

    spliter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE-len(title),
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n", "。", "!", "！", ",", "，", "?", "？", ";", "；", " "],

    )
    pieces = spliter.split_text(real_context)


    base = None
    merged = []
    for piece in pieces:
        if base is None:
            base = piece
            continue
        if len(base) > chunk_min_size or len(base) + len(piece) + len(title) > CHUNK_MAX_SIZE:
            merged.append(base)  # 够 400 了，或者加起来超 700 → 收起 base
            base = piece
            continue

        base = base + "\n" + piece  # 剩下情况：不够 400 且合了不超 700 → 合
    if base is not None:
        merged.append(base)



    #编号
    for index, text in enumerate(merged, start=1):
        sub_chunks.append({
            "title": f"{chunk['title']}_{index}",
            "file_title": chunk["file_title"],
            "content": title + text,
            "parent_title": chunk["title"],
            "part": index,
        })
    return sub_chunks

def step_3_refine_split_and_merge_chunks(chunks):
    refine_chunks = []
    for chunk in chunks:
        if len(chunk["content"]) > 600:      # 只切超长的，其他原样留下
            refine_chunks.extend(_split_chunk_content(chunk))
        else:
            refine_chunks.append(chunk)
    return refine_chunks


def step_4_padding_chunks_metadata(chunks):
    # 逐块检查，缺啥补啥（就地改，不用返回）
    for chunk in chunks:
        if not chunk.get("parent_title"):
            chunk["parent_title"] = chunk["title"]   # 没被切过的块：它的父标题就是自己
        if not chunk.get("part"):
            chunk["part"] = 1                        # 没被切过的块：只有 1 片


def step_5_backup_chunks_json(chunks, md_path):
    md_dir = Path(md_path).parent                        # md 文件所在的文件夹
    file_title = chunks[0]["file_title"]                 # 用文档名当 json 文件名
    json_path = md_dir / f"{file_title}.json"            # 拼出 xxx.json 的完整路径
    json_path.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),  # 中文不转义 \uXXXX，缩进 2 格好看
        encoding="utf-8",
    )
    logger.info(f"step_5 → chunks 已备份到 {json_path}")



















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
    # 0. 标记节点开始
    add_running_task(state["task_id"], "node_document_split")

    # 1. 取数 + 校验
    md_content, md_path, file_title = step_1_validate_and_get_data(state)

    # 2. 按标题切
    chunks = step_2_split_document_by_title(md_content, file_title)

    # 3. 超长块再切 + 合并
    chunks = step_3_refine_split_and_merge_chunks(chunks)

    # 4. 补属性
    step_4_padding_chunks_metadata(chunks)

    # 5. 备份 json
    step_5_backup_chunks_json(chunks, md_path)

    # 6. 写回 state —— 下游节点只认 state["chunks"]
    state["chunks"] = chunks

    # x. 标记节点完成
    add_done_task(state["task_id"], "node_document_split")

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

    # step_3
    chunks = step_3_refine_split_and_merge_chunks(chunks)
    logger.info(f"step_3 → 共 {len(chunks)} 块")
    for i, c in enumerate(chunks, start=1):
        logger.info(f"[{i}] title={c['title']!r} part={c.get('part')} 长度={len(c['content'])}")

    # step_4
    step_4_padding_chunks_metadata(chunks)
    logger.info(f"step_4 → 补完属性，缺属性的块: "
                f"{[i for i, c in enumerate(chunks, 1) if not c.get('parent_title') or not c.get('part')]}")

    # step_5
    step_5_backup_chunks_json(chunks, md_path)
    logger.info(f"step_5 → json 备份完成，共 {len(chunks)} 块")