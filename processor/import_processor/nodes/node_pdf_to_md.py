from dataclasses import dataclass
import os
from dotenv import load_dotenv
import os
import time
import shutil
from pathlib import Path
from typing import Tuple

import requests

from common.logging.logger import logger, node_log, step_log
from common.config.mineru_config import mineru_config
from processor.import_processor.state import ImportGraphState, create_default_state
from utils.task_utils import add_running_task, add_done_task
from utils.path_util import PROJECT_ROOT

from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState


# 1. 先从state中 获取pdf_path,local_dir,file_title
def step_1_validate_and_get_data(state):
    # 1. 先从state中 获取pdf_path,local_dir,file_title
    pdf_path = state.get("pdf_path")
    if not pdf_path:  # ① 先判值，此时它还是 str / None
        raise ValueError("pdf_path 为空")
    pdf_path_obj = Path(pdf_path)  # ② 确认非空再转换

    local_dir = state.get("local_dir")
    if not local_dir:  # ③ 目录同样先判空
        local_dir = PROJECT_ROOT / "output"
        state["local_dir"] = str(local_dir)  # ④ 兜底值回写 state
    local_dir_obj = Path(local_dir)
    file_title = state.get("file_title")
    # 2. 校验参数
    # 2.0 为了方便后续使用 把path字符串转为path对象
    pdf_path_obj = Path(pdf_path)
    local_dir_obj = Path(local_dir)
    # 2.1 校验pdf_path是否是一个文件 如果不是 直接抛异常
    if not pdf_path_obj.is_file():
        logger.error(f"PDF路径不存在或不是文件: {pdf_path}")
        raise ValueError(f"PDF路径不存在或不是文件: {pdf_path}")

    # 2.2 校验local_dir是否存在 如果不存在 则创建
    if not local_dir_obj.is_dir():
        logger.info(f"文件夹不存在，正在创建: {local_dir_obj}")
        local_dir_obj.mkdir(parents=True, exist_ok=True)

    logger.info(f'pdf路径是: {pdf_path_obj}, 文件路径是: {local_dir_obj}')

    return  pdf_path_obj, local_dir_obj, file_title

#上传pdf
def step_2_upload_and_poll(pdf_path_obj:Path):
    #第一步判断token是否存在，url是否存在
    if not mineru_config.api_key or not mineru_config.base_url:
        logger.error("minerU的API_KEY或BASE_URL未配置，请检查环境变量。")
        raise ValueError("minerU的API_KEY或BASE_URL未配置，请检查环境变量。")

    token = mineru_config.api_key
    url = "https://mineru.net/api/v4/file-urls/batch"
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    data = {
        "files": [
            {"name":pdf_path_obj.name, "data_id": pdf_path_obj.stem}
        ],
        "model_version": "vlm"
    }
    response = requests.post(url, json=data, headers=header)
    if response.status_code != 200:
        logger.error(f"申请上传地址失败，状态码: {response.status_code}, 响应内容: {response.text}")
        raise ValueError(f"申请上传地址失败，状态码: {response.status_code}, 响应内容: {response.text}")

    response_dict = response.json()
    print(response_dict)

    if response_dict['code'] != 0:
        logger.error(f"申请上传地址失败，响应内容: {response_dict}")
        raise ValueError(f"申请上传地址失败，响应内容: {response_dict}")

    file_upload_url = response_dict["data"]["file_urls"][0]
    batch_id = response_dict["data"]["batch_id"]
    logger.info(f"申请上传地址成功，上传地址: {file_upload_url}, 回执码: {batch_id}")






step_2_upload_and_poll(Path('D:/ShopKeeper/doc/万用表RS-12的使用1.pdf'))







@node_log("node_pdf_to_md")
def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    """
    节点: PDF转Markdown (node_pdf_to_md)
    为什么叫这个名字: 核心任务是将 PDF 非结构化数据转换为 Markdown 结构化数据。
    未来要实现:
    1. 调用 MinerU (magic-pdf) 工具。
    2. 将 PDF 转换成 Markdown 格式。
    3. 将结果保存到 state["md_content"]。
    """



    return state



# if __name__ == "__main__":
#     print("=" * 20, "用例1：local_dir 传空串", "=" * 20)
#     s1 = create_default_state(
#         task_id="test_task_001",
#         pdf_path=os.path.join(PROJECT_ROOT, "doc", "万用表RS-12的使用1.pdf"),
#         local_dir="",
#         file_title="万用表RS-12的使用1",
#     )
#     r1 = step_1_validate_and_get_data(s1)
#     print("返回:", r1, "| state里的local_dir:", repr(s1["local_dir"]))
#
#     print("=" * 20, "用例2：local_dir 指向不存在的目录", "=" * 20)
#     s2 = create_default_state(
#         task_id="test_task_002",
#         pdf_path=os.path.join(PROJECT_ROOT, "doc", "万用表RS-12的使用1.pdf"),
#         local_dir=os.path.join(PROJECT_ROOT, "output", "tmp_test"),
#         file_title="万用表RS-12的使用1",
#     )
#     r2 = step_1_validate_and_get_data(s2)
#     print("返回:", r2)
#
#     print("=" * 20, "用例3：pdf_path 写错", "=" * 20)
#     s3 = create_default_state(
#         task_id="test_task_003",
#         pdf_path=os.path.join(PROJECT_ROOT, "doc", "没有这个文件.pdf"),
#         local_dir=os.path.join(PROJECT_ROOT, "output"),
#         file_title="x",
#     )
#     try:
#         step_1_validate_and_get_data(s3)
#     except Exception as e:
#         print("抓到异常:", type(e).__name__, ":", e)
#
#     print("=" * 20, "用例4：pdf_path 干脆没传", "=" * 20)
#     s4 = create_default_state(task_id="test_task_004", local_dir=os.path.join(PROJECT_ROOT, "output"))
#     try:
#         step_1_validate_and_get_data(s4)
#     except Exception as e:
#         print("抓到异常:", type(e).__name__, ":", e)
