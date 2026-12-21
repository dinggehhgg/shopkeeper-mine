"""
项目日志工具类（原生 logging 版）
特性：
1. 配置驱动：通过 .env 开关控制台/文件输出、日志级别
2. 自动路径：文件日志输出到 项目根/logs/app.log（按天滚动为 app.log.YYYYMMDD）
3. 自动清理：按 LOG_FILE_RETENTION 保留天数自动删除过期日志
4. 中文友好：utf-8 编码
5. 调用位置精准：显示业务模块实际文件名、函数、行号
"""
import sys
import os
import logging
from logging.handlers import TimedRotatingFileHandler
from functools import wraps
import time
from typing import Mapping

from dotenv import load_dotenv

from utils.path_util import PROJECT_ROOT

# from path_util import PROJECT_ROOT

# -------------------------- 第一步：加载 .env 配置文件 --------------------------
load_dotenv()

# -------------------------- 第二步：读取 .env 配置（带默认值） --------------------------
# 控制台日志开关：True 开启，False 关闭
LOG_CONSOLE_ENABLE = os.getenv("LOG_CONSOLE_ENABLE", "True").lower() == "true"
# 控制台日志级别：DEBUG / INFO / WARNING / ERROR
LOG_CONSOLE_LEVEL = os.getenv("LOG_CONSOLE_LEVEL", "INFO").upper()
# 文件日志开关：True 开启，False 关闭
LOG_FILE_ENABLE = os.getenv("LOG_FILE_ENABLE", "True").lower() == "true"
# 文件日志级别
LOG_FILE_LEVEL = os.getenv("LOG_FILE_LEVEL", "INFO").upper()
# 日志保留策略，例如 "7 days"、"7"、"7d"，默认 7 天
LOG_FILE_RETENTION = os.getenv("LOG_FILE_RETENTION", "7 days")

# -------------------------- 第三步：定义日志路径（自动推导项目根） --------------------------
# 日志目录：项目根/logs
LOG_DIR = PROJECT_ROOT / "logs"
# 确保日志目录存在
LOG_DIR.mkdir(parents=True, exist_ok=True)
# 日志文件基础路径：项目根/logs/app.log（滚动后为 app.log.YYYYMMDD）
LOG_FILE_PATH = LOG_DIR / "app.log"

# -------------------------- 第四步：定义日志格式 --------------------------
# 格式：时间 | 级别 | 文件名:函数名:行号 - 消息
LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | "
    "%(filename)s:%(funcName)s:%(lineno)d - %(message)s"
)
# 时间格式：精确到秒
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# -------------------------- 第五步：初始化全局 logger --------------------------
# 获取/创建名为 project 的 logger，避免使用 root logger 影响第三方库
logger = logging.getLogger("project")
# 设置最低级别为 DEBUG，具体输出级别由 handler 控制
logger.setLevel(logging.DEBUG)
# 禁止向上传播到 root logger，避免重复打印
logger.propagate = False

# 防止模块被重复导入时重复添加 handler
if not logger.handlers:

    # 创建统一格式器
    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # 1. 控制台输出（若 .env 开启）
    if LOG_CONSOLE_ENABLE:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, LOG_CONSOLE_LEVEL, logging.INFO))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # 2. 文件输出（若 .env 开启）
    if LOG_FILE_ENABLE:
        # 解析保留天数，支持 "7 days" / "7" / "7d" 等写法，解析失败默认 7 天
        try:
            retention_days = int(str(LOG_FILE_RETENTION).split()[0])
        except Exception:
            retention_days = 7

        # 按天滚动：每天 00:00 切分，保留 retention_days 份旧日志
        file_handler = TimedRotatingFileHandler(
            filename=LOG_FILE_PATH,
            when="midnight",          # 每天午夜切分
            interval=1,               # 间隔 1 天
            backupCount=retention_days,
            encoding="utf-8",         # 中文友好
        )
        # 滚动后的文件后缀格式：app.log.20261220
        file_handler.suffix = "%Y%m%d"
        file_handler.setLevel(getattr(logging, LOG_FILE_LEVEL, logging.INFO))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)


# -------------------------- 第六步：装饰器（保持原 API） --------------------------
def _trace_id(state) -> str:
    """从 state 中提取追踪 ID（session_id 或 task_id），没有则返回 '-'"""
    if isinstance(state, Mapping):
        return str(state.get("session_id") or state.get("task_id") or "-")
    return "-"


def node_log(node_name: str):
    """节点日志装饰器：记录节点开始、完成耗时、异常堆栈"""
    def deco(func):
        @wraps(func)
        def wrapper(state, *args, **kwargs):
            trace_id = _trace_id(state)
            start_ts = time.time()
            logger.info(f"[{node_name}] 节点开始，追踪ID={trace_id}", stacklevel=2)
            try:
                result = func(state, *args, **kwargs)
                cost_ms = int((time.time() - start_ts) * 1000)
                logger.info(
                    f"[{node_name}] 节点完成，追踪ID={trace_id}，耗时={cost_ms}ms",
                    stacklevel=2,
                )
                return result
            except Exception:
                logger.exception(f"[{node_name}] 节点异常，追踪ID={trace_id}", stacklevel=2)
                raise
        return wrapper
    return deco


def step_log(step_name: str):
    """步骤日志装饰器：记录步骤开始、完成耗时、异常堆栈，不吞异常"""
    def deco(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_ts = time.time()
            logger.info(f"[{step_name}] 步骤开始", stacklevel=2)
            try:
                result = func(*args, **kwargs)
                cost_ms = int((time.time() - start_ts) * 1000)
                logger.info(f"[{step_name}] 步骤完成，耗时={cost_ms}ms", stacklevel=2)
                return result
            except Exception:
                logger.exception(f"[{step_name}] 步骤异常", stacklevel=2)
                raise
        return wrapper
    return deco


# -------------------------- 测试代码 --------------------------
if __name__ == "__main__":
    logger.info("【测试】logging.py 内部调用")
    print(f"日志文件输出路径：{LOG_FILE_PATH}")
    logger.error("【测试】error 输出")

    try:
        result = 10 / 0
        logger.info(f"业务结果：{result}")
    except Exception:
        logger.exception("【测试】捕获到业务异常，输出完整堆栈信息")