import json
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from pymilvus import DataType

from common.config.milvus_config import milvus_config
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState
from utils.clients.milvus_utils import get_milvus_client
from utils.lm.embedding_utils import generate_embeddings
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.task_utils import add_running_task, add_done_task



#第一步检查文件是否有问题，这部分是吧前2000字放入模型，让模型判断主题名，然后如果有就给每一段加上主题名，没有就用标题当主题名，
#分为1.查看是否合法
def step_1_validate_and_get_data(state):
    """
    step_1 取数校验
    入参: state
    返回: (chunks, file_title)
    """
    #从state中取出chunks  file_file_title 并做判空判断
    chunks=state.get('chunks')
    file_title=state.get('file_title')
    if not chunks or not file_title:
        logger.error('参数chunks, file_title,有问题')
        raise ValueError("参数chunks, file_title,有问题")

    return chunks, file_title

def step_2_call_llm_return_item_name(chunks, file_title):
    """
    step_2 调 LLM 认主体名
    入参: chunks(切片列表), file_title(文档名)
    返回: item_name 字符串；识别失败返回 file_title
    """
    context = "\n".join(
        f"标题:{c.get('parent_title')} , 内容: {c.get('content')}"
        for c in chunks[:5]
    )[:2000]
    #拼接提示词
    prompt_text = load_prompt("item_name_recognition", file_title=file_title, context=context)
    llm=get_llm_client()
    #拼接为链
    chain = llm | StrOutputParser()
    item_name=chain.invoke([
        HumanMessage(content=prompt_text)
    ]).strip()
    if not item_name:
        logger.warning(f"LLM 未识别出主体名，使用 file_title 兜底: {file_title}")
        item_name=file_title

    logger.info(f"step_2 → 识别主体名: {item_name}")
    return item_name


def step_3_padding_item_name_to_chunks(chunks, item_name):
    """
    step_3 把 item_name 贴到每个切片上
    入参: chunks, item_name
    返回: 无（就地改 chunks 里的 dict）
    """
    for chunk in chunks:
        chunk['item_name'] = item_name
    logger.info(f"step_3 → 已为 {len(chunks)} 个切片回填 item_name: {item_name}")


def step_4_prepare_item_name_collection():
    """
    step_4 确保 kb_item_names 集合存在
    入参: 无（读 milvus_config.item_name_collection）
    返回: (client, collection_name)
    """

    client = get_milvus_client()
    if not client:
        raise RuntimeError("Milvus 客户端连接失败，无法准备 kb_item_names 集合")
    #拿到集合名称
    collection_name = milvus_config.item_name_collection
    if not client.has_collection(collection_name):


        schema=client.create_schema(auto_id=True, enable_dynamic_field=True)#创建一个schema对象,用这个对象去创建集合

        schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)


        #建立索引
        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 64, "efConstruction": 100},
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"drop_ratio_search": 0.2},
        )
        client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params,
        )
        logger.info(f"集合 {collection_name} 创建成功")
    return client, collection_name

def step_5_insert_item_name_data(item_name, file_title):
    """
    step_5 向量化 + 先删后插
    入参: item_name, file_title
    返回: 无
    """
    # 1) 向量化：单条也要包成列表；返回 {"dense": [...], "sparse": [...]}
    result = generate_embeddings([item_name])
    dense_vector = result["dense"][0]      # 1024 维列表
    sparse_vector = result["sparse"][0]    # {词号: 权重} 字典

    # 2) 拿客户端与集合名（单例 + 配置）
    client = get_milvus_client()
    if not client:
        raise RuntimeError("Milvus 客户端连接失败，无法写入 kb_item_names")
    collection_name = milvus_config.item_name_collection

    # 3) 先删：同 file_title 的旧实体（删的是数据，不是集合）
    filter_expr = f"file_title == '{file_title}'"
    client.delete(collection_name=collection_name, filter=filter_expr)

    # 4) 再插：data 是列表，pk 不写（auto_id 自动生成）
    data = [{
        "file_title": file_title,
        "item_name": item_name,
        "dense_vector": dense_vector,
        "sparse_vector": sparse_vector,
    }]
    client.insert(collection_name=collection_name, data=data)
    logger.info(f"step_5 → 已写入 {collection_name}: file_title={file_title}, item_name={item_name}")


@node_log("node_item_name_recognition")
def node_item_name_recognition(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 主体识别 (node_item_name_recognition)
    为什么叫这个名字: 识别文档核心描述的物品/商品名称 (Item Name)。
    未来要实现:
    1. 取文档前几段内容。
    2. 调用 LLM 识别这篇文档讲的是什么东西 (如: "Fluke 17B+ 万用表")。
    3. 存入 state["item_name"] 用于后续数据幂等性清理。
    """
    add_running_task(state["task_id"], "node_item_name_recognition")

    chunks, file_title=step_1_validate_and_get_data(state)
    item_name=step_2_call_llm_return_item_name(chunks, file_title)

    step_3_padding_item_name_to_chunks(chunks, item_name)

    client, collection_name=step_4_prepare_item_name_collection()

    step_5_insert_item_name_data(item_name, file_title)

    state["item_name"]=item_name

    state["chunks"]=chunks
    add_done_task(state["task_id"], "node_item_name_recognition")

    return state

if __name__ == "__main__":
    # 整节点测试：用华为 Mate 60 Pro 说明书的 3 条切片跑完整 6 步
    # 前置条件：Milvus 虚拟机在线、.env 模型配置有效、embedding_utils 的 logger.success 已改 info
    # 注意：会真实调用 LLM + BGE-M3，并往 Milvus 的 kb_item_names 写 1 行
    from processor.import_processor.state import create_default_state
    from utils.task_utils import get_done_task_list, get_running_task_list

    test_task_id = "test-item-name-001"
    test_file_title = "华为 Mate 60 Pro 手机使用说明书"
    # 模拟 05 节点产出的 chunk 结构（file_title / title / parent_title / part / content）
    test_chunks = [
        {"file_title": test_file_title, "title": "产品简介", "parent_title": "产品简介", "part": 1,
         "content": "华为 Mate 60 Pro 是华为推出的旗舰智能手机，搭载鸿蒙操作系统。"},
        {"file_title": test_file_title, "title": "拍照功能", "parent_title": "拍照功能", "part": 1,
         "content": "后置超光变摄像头，支持 4K 视频录制。"},
        {"file_title": test_file_title, "title": "电池参数", "parent_title": "电池参数", "part": 1,
         "content": "电池容量 5000mAh，支持 88W 有线快充。"},
    ]

    test_state = create_default_state(
        task_id=test_task_id,
        file_title=test_file_title,
        chunks=test_chunks,
    )

    final_state = node_item_name_recognition(test_state)

    # 验收断言
    assert final_state["item_name"], "item_name 不应为空"
    assert all(c.get("item_name") == final_state["item_name"] for c in final_state["chunks"]), "每个 chunk 都应回填 item_name"
    # 注意：get_done_task_list / get_running_task_list 返回的是中文展示名（_to_cn 转换过），不是英文节点名
    assert "主体名称识别" in get_done_task_list(test_task_id), "done 列表应有本节点"
    assert "主体名称识别" not in get_running_task_list(test_task_id), "running 列表不应残留本节点"

    print("item_name:", final_state["item_name"])
    print("chunk[0]['item_name']:", final_state["chunks"][0].get("item_name"))
    print("running:", get_running_task_list(test_task_id))
    print("done:", get_done_task_list(test_task_id))
    print("整节点测试通过")
