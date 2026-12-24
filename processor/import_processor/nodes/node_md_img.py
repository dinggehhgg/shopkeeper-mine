import base64
import os
import re
import sys
from mimetypes import guess_type
from pathlib import Path
from typing import Tuple, List

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject
from openai.resources import images

from common.config.lm_config import lm_config
from common.config.minio_config import minio_config
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState
from utils.clients.minio_utils import get_minio_client
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.task_utils import add_running_task, add_done_task

# MinIO支持的图片格式集合（小写后缀，统一匹配标准）
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}

def is_supported_image(filename: str) -> bool:
    """
    判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
    :param filename: 文件名（含后缀）
    :return: 支持返回True，否则False
    """
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS




@node_log("node_md_img")
def node_md_img(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 图片处理 (node_md_img)
    为什么叫这个名字: 处理 Markdown 中的图片资源 (Image)。
    未来要实现:
    1. 扫描 Markdown 中的图片链接。
    2. 将图片上传到 MinIO 对象存储。
    3. (可选) 调用多模态模型生成图片描述。
    4. 替换 Markdown 中的图片链接为 MinIO URL。
    """
    # step1判断节点传入状态
    # 判断有没有md文件,这不是判断有没有md文件,只是判断传入的state有没有
    if not state['md_path']:
        logger.error("md_path变量为空")
        raise ValueError("md_path变量为空")

    #现在判断是否真的存在md文件,用path对象的is_file方法
        #所以现在先把这个转为path对象
    md_path_obj = Path(state['md_path'])
    if not md_path_obj.is_file():
        logger.error("md_path文件不存在")
        raise ValueError("md_path文件不存在")

    #有就继续往下跑,下一步,找到图片位置
        #从md文档往前找parent的images文件夹

    image_path = md_path_obj.parent/'images'
    #处理原md文档,存入state的md_content,用path对象的read_text方法
    state['md_content']=md_path_obj.read_text(encoding='utf-8')
    md_content=state['md_content']
    #处理图片我给state加了个image_infos的属性我想给里面存元组 (image_name,image_path,(pre_content,post_content))
        #给图片路径转为一个列表用,先处理,再看是否为空
    image_infos  =[]
    for image_info_path in image_path.iterdir():
        image_name = image_info_path.name
        image_path = image_info_path

        # 2.1 检测是否是支持的图片格式
        if not is_supported_image(image_name):
            logger.warning("当前不是支持的图片格式")
            continue

        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")
        search_match = pattern.search(md_content)
        if not search_match:
            logger.warning("当前的图片并没有在md中引用")
            continue

            # 3. 拿到图片的上下文
            ## 3.1 获取被匹配图片的字符串位置 的 起始索引和结束索引
        start = search_match.start()
        end = search_match.end()
        ## 3.2 拿到上下文
        pre_content = md_content[max(0, start - 100): start]
        post_content = md_content[end:min(end + 100, len(md_content))]

        # 4. 把当前图片信息放在 列表中保存
        image_infos.append(
            (image_name, image_path, (pre_content, post_content))
        )
    state['image_infos'] = image_infos
    logger.info(f"!!!!!!!!!!!!!!!!!{image_infos}")


    summary_image_dict = {}

    # 2. 准备模型对象
    vl_model = get_llm_client(lm_config.vl_model)
















    return state


if __name__ == "__main__":
    state= {'task_id': 'test_pdf2md_task_001', 'is_pdf_read_enabled': False, 'is_md_read_enabled': False,
            'local_dir': 'D:\\ShopKeeper\\output', 'local_file_path': '',
            'pdf_path': 'D:\\ShopKeeper\\doc\\万用表RS-12的使用1.pdf',
            'md_path': 'D:\\ShopKeeper\\output\\万用表RS-12的使用1\\万用表RS-12的使用1.md',
            'file_title': '万用表RS-12的使用1', 'md_content': '', 'chunks': [], 'item_name': '', 'image_infos': [],
            'embeddings_content': []}
    node_md_img(state)