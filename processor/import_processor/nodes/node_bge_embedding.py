import chunk
import json
from pathlib import Path
from typing import Any

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.lm.embedding_utils import generate_embeddings
from utils.task_utils import add_running_task, add_done_task


#首先规定切为EMBEDDING_BATCH_SIZE为5块
EMBEDDING_BATCH_SIZE=5
@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state: ImportGraphState) -> list[dict[str, Any]]:
    """
    验证并返回相应的chunks,如果存在就返回chunks,不必再就把json打包为chunks返回
    如果chunks纯在就直接返回chunks,如果不

    :param state:
    :return:
    """
    #如果chunks纯在就直接返回chunks,如果不
    chunks=state["chunks"]
    if chunks:
        return chunks
    file_title = state["file_title"]
    json_path=Path(state["md_path"]).with_name(f"{file_title}.json")
    if json_path.is_file():
        logger.info(f"json_path: {json_path}存在")
        with open(json_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
            for chunk in chunks:
                chunk['item_name']=state["item_name"]
            state["chunks"] = chunks  # 写回 state，下游才看得到
    else:
        logger.error(f"chunks 为空，且备份不存在：{json_path}")  # 先记日志
        raise ValueError(f"chunks 为空，且备份不存在：{json_path}")  # 再抛错停掉节点
    return chunks
"""
    取 chunks 并校验：
    1. state.get("chunks") 有值 → 直接返回
    2. 没有 → 用 md_path 的父目录 + file_title 拼 JSON 备份路径
    3. 备份存在 → 读、解析；给每条补 item_name；写回 state["chunks"] → 返回
    4. 备份不存在 → logger.error + raise ValueError
    """

@step_log("step_2_batch_generate_vector")
def step_2_batch_generate_vector(chunks: list[dict[str, Any]]):
    '''
    取出五条,加上item_name拼接成
    :param chunks:
    :return:
    '''



@node_log("node_bge_embedding")
def node_bge_embedding(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 向量化 (node_bge_embedding)
    为什么叫这个名字: 使用 BGE-M3 模型将文本转换为向量 (Embedding)。
    未来要实现:
    1. 加载 BGE-M3 模型。
    2. 对每个 Chunk 的文本进行 Dense (稠密) 和 Sparse (稀疏) 向量化。
    3. 准备好写入 Milvus 的数据格式。
    """
    return state