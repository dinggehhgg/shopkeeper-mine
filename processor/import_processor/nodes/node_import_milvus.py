import logging
from typing import Any

from attr.validators import max_len
from pymilvus import DataType
from common.logging.logger import logger, node_log, step_log
from utils.clients.milvus_utils import get_milvus_client
from utils.task_utils import add_running_task, add_done_task
from common.config.milvus_config import milvus_config
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState


CHUNKS_COLLECTION_NAME = milvus_config.chunks_collection
#先检查数据是否存在，这个节点是把前面，这个节点首先要核验上个节点传入的embeddings_content（是否存在）
@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state: ImportGraphState) -> list[dict[str, Any]]:
    embeddings_content=state.get("embeddings_content")
    if not embeddings_content:
        logger.warning("embeddings_content is None")
        raise ValueError("embeddings_content 没有值，业务无法继续，提前终止！")

    return embeddings_content


#拿到环境里面的我们需要的集合名称，以及创建一个链接对象
@step_log("step_2_prepared_item_name_collection")
def step_2_prepared_item_name_collection():
    collection_name = CHUNKS_COLLECTION_NAME
    milvus_client = get_milvus_client()
    #往数据库里面添加，如果有重名的，因为是测试，所以要把
    has_collection = milvus_client.has_collection(collection_name=CHUNKS_COLLECTION_NAME)#这一步是判断是否有这个名称的集合
    #如果存在的话就不管，不存在就创建
    if not has_collection:
        logger.info(f'没有集合{collection_name},开始创建')
        #先定一个schema对象
        #用数据库链接对象

        schema = milvus_client.create_schema(auto_id=True, enable_dynamic_field=True)
        schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True)
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="part", datatype=DataType.INT8)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
        # schema.add_field(field_name='chunk_id',datatype=DataType.INT64, is_primary=True)
        # schema.add_field(field_name='file_title',datatype=DataType.VARCHAR,max_length=65535)
        # schema.add_field(field_name='title',datatype=DataType.VARCHAR,max_length=65535)
        # schema.add_field(field_name='parent_title', datatype=DataType.VARCHAR, max_length=65535)
        # schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        # schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        # schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
        # schema.add_field(field_name="part", datatype=DataType.INT8)
        # schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
        # 3. 建索引：稠密 HNSW + COSINE，稀疏倒排 + IP
        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector", index_name="dense_vector_index",
            index_type="HNSW", params={"M": 64, "efConstruction": 100}, metric_type="COSINE",
        )
        index_params.add_index(
            field_name="sparse_vector", index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX",
            params={"inverted_index_algo": "DAAT_MAXSCORE"}, metric_type="IP",
        )

        # 4. 建集合 + 加载进内存
        milvus_client.create_collection(
            collection_name=CHUNKS_COLLECTION_NAME, schema=schema, index_params=index_params,
        )
        milvus_client.load_collection(collection_name=CHUNKS_COLLECTION_NAME)
    return
@step_log("step_3_insert_item_name_data")
def step_3_insert_item_name_data(embeddings_content: list[dict]) -> None:
    #先删后插，用文件名，删掉文件名，先定义一个删对象，先拿连接对象
    milvus_client = get_milvus_client()
    file_title = embeddings_content[0].get("file_title")
    if not milvus_client :
        logger.warning("milvus_client is 处理错误")
        raise RuntimeError("Milvus 连接失败")

    milvus_client.delete(
        collection_name=CHUNKS_COLLECTION_NAME,
        filter=f"file_title == '{file_title}'",
    )

    # 再插：chunks 的 8 个键刚好对上 schema，直接整批插
    milvus_client.insert(
        collection_name=CHUNKS_COLLECTION_NAME,
        data=embeddings_content,
    )
    logger.info(f"step_3 → {file_title} 入库完成，共 {len(embeddings_content)} 条")











@node_log("node_import_milvus")
def node_import_milvus(state: ImportGraphState) -> ImportGraphState:
    add_running_task(state["task_id"], "node_import_milvus")
    embeddings_content = step_1_validate_and_get_data(state)
    step_2_prepared_item_name_collection()
    step_3_insert_item_name_data(embeddings_content)
    logger.info(f"{embeddings_content[0].get('file_title')} 导入完成，数量: {len(embeddings_content)}")
    add_done_task(state["task_id"], "node_import_milvus")
    return state


if __name__ == "__main__":
    # 整节点测试：不调模型，用假向量测「建集合 + 先删后插」
    # 注意：会真实写 Milvus，首次运行会创建 kb_chunks 集合
    from processor.import_processor.state import create_default_state
    from utils.task_utils import get_done_task_list, get_running_task_list

    test_task_id = "test-import-milvus-001"
    test_file_title = "测试文档-导入向量库"
    test_item_name = "测试设备"

    test_chunks = [
        {"file_title": test_file_title, "item_name": test_item_name,
         "title": "产品简介", "parent_title": "产品简介", "part": 1,
         "content": "这是第一条测试切片。",
         "dense_vector": [0.1] * 1024, "sparse_vector": {1: 0.5, 10: 0.8}},
        {"file_title": test_file_title, "item_name": test_item_name,
         "title": "使用说明", "parent_title": "使用说明", "part": 1,
         "content": "这是第二条测试切片。",
         "dense_vector": [0.2] * 1024, "sparse_vector": {2: 0.4, 20: 0.6}},
        {"file_title": test_file_title, "item_name": test_item_name,
         "title": "使用说明", "parent_title": "使用说明", "part": 2,
         "content": "这是第三条测试切片。",
         "dense_vector": [0.3] * 1024, "sparse_vector": {3: 0.3, 30: 0.5}},
    ]

    test_state = create_default_state(
        task_id=test_task_id,
        file_title=test_file_title,
        embeddings_content=test_chunks,     # 08 节点读的是这个字段，不是 chunks
    )

    final_state = node_import_milvus(test_state)

    # 1. 任务追踪验收
    print("已完成节点列表:", get_done_task_list(test_task_id))
    print("正在运行节点列表:", get_running_task_list(test_task_id))
    assert "导入向量库" in get_done_task_list(test_task_id)
    assert not get_running_task_list(test_task_id)

    # 2. 入库条数验收：用 query 查回来（只取小字段，别把 1024 维向量打印出来）
    client = get_milvus_client()
    query_filter = f"file_title == '{test_file_title}'"
    rows = client.query(
        collection_name=CHUNKS_COLLECTION_NAME,
        filter=query_filter,
        output_fields=["file_title", "title", "item_name", "part"],
        consistency_level="Strong",
    )
    print("第一次查回条数:", len(rows))
    print(rows)
    assert len(rows) == 3

    # 3. 幂等性验收：同一个 state 再跑一遍，仍是 3 条（先删后插）
    node_import_milvus(test_state)
    rows2 = client.query(
        collection_name=CHUNKS_COLLECTION_NAME,
        filter=query_filter,
        output_fields=["file_title", "title", "item_name", "part"],
    )
    print("第二次查回条数:", len(rows2))
    assert len(rows2) == 3

    print("测试通过 ✅")