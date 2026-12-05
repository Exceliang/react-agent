import os
from openai import AsyncOpenAI
import asyncio
from dotenv import load_dotenv
from tools import tool, tools, tool_registry
import inspect
import httpx

load_dotenv()

@tool
def multiplier(x:float, y:float):
    return x*y
@tool
def read_dir(dir_path:str):
    return os.listdir(dir_path)
@tool
async def get_url(url:str):
    """请求指定 URL 并返回网页文本内容"""
    async with httpx.AsyncClient() as client:
        response = await client.get(url, follow_redirects=True)
        response.raise_for_status()
        return response.text[0:1000]
    

client=AsyncOpenAI(
    api_key=os.environ.get("api_key"),
    base_url=os.environ.get("base_url")
)

async def run_one_tool(tool_call):
    try:
        name = tool_call.function.name
        param,func=tool_registry[name]
        args=param.model_validate_json(tool_call.function.arguments)
        if inspect.iscoroutinefunction(func):
            task=func(**args.model_dump())
        else:
            task=asyncio.to_thread(func,**args.model_dump())
        result=await asyncio.wait_for(task,timeout=3.0)
        return {"role": "tool", "tool_call_id": tool_call.id, "content": str(result)}
    except asyncio.TimeoutError:
        return {"role":"tool","tool_call_id":tool_call.id,"content":f"工具执行超时"}
    except Exception as e:
        return {"role":"tool","tool_call_id":tool_call.id,"content":f"工具执行出错{e}"}

async def run_agent(query:str, max_steps:int=5):
    messages=[
            {"role":"system","content":"你是一个智能agent，可以根据需要使用工具，输出结果。"},
            {"role":"user", "content": query},
    ]
    step=0
    
    while step<max_steps:
        yield {"event":"step_start", "data": step+1 }
        response=await client.chat.completions.create(
                    model="deepseek-ai/DeepSeek-V4-Flash",
                    messages=messages,
                    tools=tools,
                    temperature=0.1
                )
        
        msg=response.choices[0].message
        messages.append(msg)


        if not msg.tool_calls:
            yield {"event":"final_answer", "data":msg.content}
            break
        else:
            yield {"event": "tool_start", "data": [tc.function.name for tc in msg.tool_calls]}
            tasks = [run_one_tool(tc) for tc in msg.tool_calls]
            results = await asyncio.gather(*tasks)
            yield {"event":"tool_end", "data":results}
            messages.extend(results)
        step+=1
    else: yield {"event": "error", "data": "达到最大执行步数限制"}
async def main():
    async for event in run_agent("帮我同时抓取 [https://www.example.com](https://www.example.com) 和 [https://httpbin.org/delay/5](https://httpbin.org/delay/5) 的内容，并总结结果"):
        if event["event"] == "step_start":
            print(event["data"])
        elif event["event"] == "tool_start":
            print(event["data"])
        elif event["event"] == "tool_end":
            print(event["data"])
        elif event["event"] == "final_answer":
            print(event["data"])
        elif event["event"] == "error":
            print(event["data"])
asyncio.run(main())