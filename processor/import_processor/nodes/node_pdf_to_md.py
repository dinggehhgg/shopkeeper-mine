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
    print(data)
    response = requests.post(url, headers=header, json=data)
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
    #准备文件
    pdf_path_data =pdf_path_obj.read_bytes()
    # 2.2 上传文件
    # requests.put上传文件的时候 有可能会失败
    # 如果你的电脑开了代理,代理就会在请求头中携带额外的信息,导致服务器拒绝处理
    # 真正发请求的是Session对象,我们可以给Sessiond对象添加一个 trust_env = False 这样就没有人动我们的请求头;了
    with requests.session() as session:
        session.trust_env = False#不让外部环境影响我们的请求
        try:
            upload_response = session.put(file_upload_url, data=pdf_path_data)
        except Exception as e:
            logger.error(f'在上传文件的时候发生异常:{e}')
            raise ValueError(f'在上传文件的时候发生异常:{e}')

        if upload_response.status_code != 200:
            logger.error(f"上传文件失败，状态码: {upload_response.status_code}, 响应内容: {upload_response.text}")
            raise ValueError(f"上传文件失败，状态码: {upload_response.status_code}, 响应内容: {upload_response.text}")

    logger.info("文件上传成功......")
    print(upload_response.text)

    #开始轮询准备
    #时间300s
    poll_url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"
    time_out=300
    time_scp=5
    start_time = time.time()
    n=1

    while time.time()-start_time < time_out:
        #查看是否搞定
        res = requests.get(poll_url,headers=header )
        logger.info(f'正在发起第{n}次请求，结果是{res.json()}')

        if res.status_code != 200:
            logger.error(f"轮询结果失败，状态码: {res.status_code}, 响应内容: {res.text}")
            raise ValueError(f"轮询结果失败，状态码: {res.status_code}, 响应内容: {res.text}")

        res_json=res.json()
        if res_json['code'] != 0:
            logger.error(f"轮询结果失败，响应内容: {res_json["msg"]}")
            raise ValueError(f"轮询结果失败，响应内容: {res_json["msg"]}")
        result=res_json["data"]["extract_result"][0]["state"]

        if  result =="failed":
            logger.error(f"轮询失败，处理失败，响应内容: {res_json}")
            raise ValueError(f"轮询失败，处理失败，响应内容: {res_json}")

        if result == 'done':
            full_zip_url=res_json["data"]["extract_result"][0]["full_zip_url"]
            logger.info(f"轮询成功，获取到下载地址: {full_zip_url}")
            return full_zip_url
        n=n+1
        time.sleep(time_scp)


# c=step_2_upload_and_poll(Path('D:/ShopKeeper/doc/万用表RS-12的使用1.pdf'))
# print(c)

#下载并解压
def step_3_download_and_extract(zip_url, local_dir_obj, file_title):
    #下载
    with requests.get(zip_url, stream=True,timeout=30) as r:
        r.raise_for_status()
        md_zip_path_obj = local_dir_obj / f"{file_title}.zip"
        with open(md_zip_path_obj, 'wb') as f:
            for chunk in r.iter_content(chunk_size=1024*1024):
                f.write(chunk)

  # 2. 解压
    ## 2.1 创建解压目录
    extract_path_obj = local_dir_obj / file_title
    if extract_path_obj.is_dir():
        shutil.rmtree(extract_path_obj)

    extract_path_obj.mkdir(parents=True, exist_ok=True)

    # 2.4 解压
    shutil.unpack_archive(md_zip_path_obj,extract_path_obj)



    # 3. 对解压结果处理(1. 把full改名字 2. 删除zip文件 3. 删除其他无关文件)
    # 3.1 拿到full.md的路径
    full_md_path_obj = extract_path_obj / "full.md"
    # 3.2 改名字
    # with_name() 负责生成新的路径对象,不会修改原来的路径对象
    # rename() 重命名(删除掉原来的文件,创建新的文件)
    final_md_path_obj =  full_md_path_obj.rename(full_md_path_obj.with_name(f"{file_title}.md"))
    # 4. 返回md_path
    return str(final_md_path_obj)






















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
    """
      节点: PDF转Markdown (node_pdf_to_md)
      # 0. 任务状态

      # 1. state数据校验

      # 2. minerU的申请上传地址,上传,轮询结果拿到 下载地址

      # 3. 下载和解析

      # x. 任务状态
      """

    # 0. 任务状态
    add_running_task(state["task_id"], "node_pdf_to_md")

    # 1. state数据校验
    # 参数state
    # 返回值(后续要用什么东西) 当前用户上传文件的地址  pdf转md 下载下来保存的地址
    pdf_path_obj, local_dir_obj, file_title = step_1_validate_and_get_data(state)

    # 2. minerU的申请上传地址,上传,轮询结果拿到 下载地址
    zip_url = step_2_upload_and_poll(pdf_path_obj)
    # logger.info(f"!!!!!!!!!!!!!!!!{zip_url}")

    # 3. 下载和解析
    md_path = step_3_download_and_extract(zip_url, local_dir_obj, file_title)

    # 4. 更新state
    state["md_path"] = md_path

    # x. 任务状态
    add_done_task(state["task_id"], "node_pdf_to_md")
    return state


if __name__ == "__main__":
    # 单元测试：验证PDF转MD全流程
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")

    logger.info(f"测试获取根地址：{PROJECT_ROOT}")

    test_pdf_name = os.path.join("doc", "万用表RS-12的使用1.pdf")
    test_pdf_path = os.path.join(PROJECT_ROOT, test_pdf_name)

    # 构造测试状态
    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        pdf_path=test_pdf_path,
        local_dir=os.path.join(PROJECT_ROOT, "output"),
        file_title="万用表RS-12的使用1"
    )

    state = node_pdf_to_md(test_state)
    logger.info(f"state:{state}")

    logger.info("===== 结束node_pdf_to_md节点单元测试 =====")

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
