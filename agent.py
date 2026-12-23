import os, json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"),
                base_url="https://api.deepseek.com")

# 模拟的家里物体位置表，真实项目里来自感知模块
OBJECTS = {"水杯": "厨房台面", "钥匙": "玄关鞋柜", "遥控器": "客厅茶几"}

def get_object_location(name):
    return OBJECTS.get(name, "没找到这个物体")

# 告诉模型有哪些工具可用
tools = [{
    "type": "function",
    "function": {
        "name": "get_object_location",
        "description": "查询家里某个物体的位置",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "物体名称"}},
            "required": ["name"],
        },
    },
}]

messages = [
    {"role": "system", "content": "你是机器人任务规划助手。需要查物体位置时调用工具，拿到结果后给出动作步骤。"},
    {"role": "user", "content": "帮我把钥匙拿过来"},
]

# 第一轮：模型决定要不要调工具
resp = client.chat.completions.create(model="deepseek-chat", messages=messages, tools=tools)
msg = resp.choices[0].message
messages.append(msg)

if msg.tool_calls:
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        result = get_object_location(args["name"])
        print(f"[工具调用] 查 {args['name']} -> {result}")
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    # 第二轮：模型根据工具结果生成最终回答
    resp2 = client.chat.completions.create(model="deepseek-chat", messages=messages, tools=tools)
    print(resp2.choices[0].message.content)
else:
    print(msg.content)