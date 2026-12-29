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
    return state

if __name__ == "__main__":
    # 当日老师现场用过的测试样例：华为 Mate 60 Pro 说明书
    test_chunks = [
        {"parent_title": "产品简介", "content": "华为 Mate 60 Pro 是华为推出的旗舰智能手机，搭载鸿蒙操作系统。"},
        {"parent_title": "拍照功能", "content": "后置超光变摄像头，支持 4K 视频录制。"},
        {"parent_title": "电池参数", "content": "电池容量 5000mAh，支持 88W 有线快充。"},
    ]
    result = step_2_call_llm_return_item_name(test_chunks, "华为 Mate 60 Pro 手机使用说明书")
    print("识别结果:", result)
