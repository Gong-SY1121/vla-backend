from fastapi import FastAPI
from pydantic import BaseModel
from celery.result import AsyncResult
from app.celery_app import app as celery_app   # 只 import 配置，安全
from app.tasks import async_vision_qa          # 只 import 任务函数，安全（不会发起推理）
from app.sim_router import router as sim_router   # MuJoCo 仿真的三个接口
import uvicorn

app = FastAPI(title="VLA 异步推理服务")
app.include_router(sim_router)             # ← 新增②：把仿真接口挂到本服务上



class VisionRequest(BaseModel):
    image_url: str
    prompt: str

# 接口1：提交任务
@app.post("/api/vision_qa/submit")
async def submit_task(request: VisionRequest):
    task = async_vision_qa.delay(request.image_url, request.prompt)
    return {"code": 200, "message": "任务已进入队列", "task_id": task.id}

# 接口2：查询结果
@app.get("/api/vision_qa/result/{task_id}")
async def get_result(task_id: str):
    r = AsyncResult(task_id, app=celery_app)

    if r.state == "PENDING":
        return {"code": 202, "status": "queued"}
    if r.state in ("STARTED", "RETRY"):
        return {"code": 202, "status": "processing"}
    if r.state == "FAILURE":
        return {"code": 500, "status": "failed", "error": str(r.result)}

    data = r.result
    if not data.get("ok"):
        return {"code": 500, "status": "failed",
                "error_type": data.get("error_type"),   # ← 加这行
                "error": data.get("error")}


    return {"code": 200, "status": "success", "data": data["data"]}   # 只拆出坐标字典

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
