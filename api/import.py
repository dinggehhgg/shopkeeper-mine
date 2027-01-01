from fastapi import FastAPI, HTTPException, File, UploadFile   # 原来那行后面加 File, UploadFile
import shutil
from fastapi.responses import FileResponse
from starlette.middleware.cors import CORSMiddleware
from common.logging.logger import logger
from utils.path_util import PROJECT_ROOT
from utils.task_utils import get_task_status, get_done_task_list, get_running_task_list

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def ping():
    return {"code": 200, "message": "pong"}

@app.get("/import.html")
async def get_import_page():
    html_path = PROJECT_ROOT / 'page' / 'import.html'
    logger.info(f"前端页面访问，路径：{html_path}")
    if not html_path.is_file():
        logger.warning('网页没有')
        raise HTTPException(status_code=404, detail="前端页面不存在")

    return FileResponse(path=html_path, media_type="text/html")

@app.get("/status/{task_id}")
async def get_status_progress(task_id: str):
    task_status_info={
        "code": 200,
        "task_id": task_id,
        'status':get_task_status(task_id),
        'done_list':get_done_task_list(task_id),
        'running_list':get_running_task_list(task_id)


    }

    return task_status_info

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    #先定义写哪，再以二进制流接收
    save_path = PROJECT_ROOT/'output'/file.filename
    with open(save_path, 'wb') as f:
        shutil.copyfileobj(file.file, f,1024*1024)

    return {"code": 200, "message": "文件上传成功", "filename": file.filename}

