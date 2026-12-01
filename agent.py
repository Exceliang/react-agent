import math
import os
from pydantic import Field, BaseModel
from openai import AsyncOpenAI
import asyncio
from dotenv import load_dotenv
from tools import tool, tools, tool_registry
import inspect

load_dotenv()

@tool
def multiplier(x:float, y:float):
    return x*y
@tool
def read_dir(dir_path:str):
    return os.listdir(dir_path)
@tool
async def slow_search(query:str):
    await asyncio.sleep(5)
    return f"搜索完成：{query}"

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

async def main():
    messages=[
         {"role":"system","content":"你是一个智能agent，可以根据需要使用工具，输出结果。"},
         {"role":"user","content":"计算3268*1989，看看.env有什么，搜索天气。"}
    ]
    step=0
    max_steps=5
    while step<max_steps:
        response=await client.chat.completions.create(
                    model="deepseek-ai/DeepSeek-V4-Flash",
                    messages=messages,
                    tools=tools,
                    temperature=0.1
                )
        
        msg=response.choices[0].message
        messages.append(msg)


        if not msg.tool_calls:
            print(msg.content)
            break
        else:
            tasks = [run_one_tool(tc) for tc in msg.tool_calls]
            results = await asyncio.gather(*tasks)
            messages.extend(results)
        step+=1
asyncio.run(main())