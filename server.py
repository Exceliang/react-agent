from pydantic import BaseModel, Field
import json
from agent import run_agent
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()
class ChatRequest(BaseModel):
    query:str = Field(...,description="请求体文本")
    max_steps:int = Field(default=5, description="最大步骤数")

async def sse_adapter(query:str, max_steps:int):
    async for i in run_agent(query, max_steps):
        yield f"event: {i['event']}\ndata: {json.dumps(i['data'], ensure_ascii = False)}\n\n"

@app.post("/chat/stream")
async def chat_stream(req:ChatRequest):
    event_stream = sse_adapter(req.query, req.max_steps)
    return StreamingResponse(event_stream, media_type = "text/event-stream", headers={
        "Cache-control":"no-cache",
        "Connection":"keep-alive",
        "X-Accel-Buffering":"no"
    })

