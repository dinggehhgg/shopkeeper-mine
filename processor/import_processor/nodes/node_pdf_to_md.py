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
    local_dir = state.get("local_dir")
    file_title = state.get("file_title")
    # 2. 校验参数
    # 2.0 为了方便后续使用 把path字符串转为path对象
    pdf_path_obj = Path(pdf_path)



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