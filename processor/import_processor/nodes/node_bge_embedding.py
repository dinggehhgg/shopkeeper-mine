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
    #先拿到client连接大模型
    res=[]
    for i in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        new_chunks = chunks[i:i+EMBEDDING_BATCH_SIZE]
        chunks_list=[x.get('item_name')+'_'+x.get('content') for x in new_chunks]
        result = generate_embeddings(chunks_list)
        dense=result["dense"]
        sparse=result["sparse"]
        #拿到了相关的
        res+=list(zip( new_chunks,dense, sparse))
    for (chunk, dense_vector ,sparse_vector) in res:
        chunk['dense_vector'] = dense_vector
        chunk['sparse_vector'] = sparse_vector
    return chunks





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
    add_running_task(state["task_id"], "node_bge_embedding")



    chunks = step_1_validate_and_get_data(state)

    chunks=step_2_batch_generate_vector(chunks)

    state["embeddings_content"] = chunks

    add_done_task(state["task_id"], "node_bge_embedding")


    return state




if __name__ == '__main__':
    from processor.import_processor.state import create_default_state

    test_task_id = "test-item-name-001"
    test_file_title = "华为 Mate 60 Pro 手机使用说明书"
    test_item_name = "华为Mate 60 Pro 智能手机"      # ← 新增：模拟 06 节点识别出的主体名

    test_chunks = [
        {"file_title": test_file_title, "item_name": test_item_name,   # ← 每条都补 item_name
         "title": "产品简介", "parent_title": "产品简介", "part": 1,
         "content": "华为 Mate 60 Pro 是华为推出的旗舰智能手机，搭载鸿蒙操作系统。"},
        {"file_title": test_file_title, "item_name": test_item_name,
         "title": "拍照功能", "parent_title": "拍照功能", "part": 1,
         "content": "后置超光变摄像头，支持 4K 视频录制。"},
        {"file_title": test_file_title, "item_name": test_item_name,
         "title": "电池参数", "parent_title": "电池参数", "part": 1,
         "content": "电池容量 5000mAh，支持 88W 有线快充。"},
        {"file_title": test_file_title, "item_name": test_item_name,
         "title": "视频效果", "parent_title": "视频效果", "part": 1,
         "content": "视频效果 贼拉好"},
    ]

    test_state = create_default_state(
        task_id=test_task_id,
        file_title=test_file_title,
        chunks=test_chunks,
    )
    step_2_batch_generate_vector(test_chunks)