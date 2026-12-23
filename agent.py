import os, json, math
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"),
                base_url="https://api.deepseek.com")

# 模拟感知模块：物体位置（坐标单位：米）
OBJECTS = {
    "水杯": {"place": "厨房台面", "pos": (3.0, 1.0)},
    "钥匙": {"place": "玄关鞋柜", "pos": (0.5, 4.0)},
    "遥控器": {"place": "客厅茶几", "pos": (1.5, 0.5)},
}
ROBOT_POS = (0.0, 0.0)

def get_object_location(name):
    obj = OBJECTS.get(name)
    return f"{name}在{obj['place']}，坐标{obj['pos']}" if obj else f"没找到{name}"

def calculate_distance(name):
    obj = OBJECTS.get(name)
    if not obj:
        return f"没找到{name}"
    d = math.dist(ROBOT_POS, obj["pos"])
    return f"机器人到{name}的直线距离约{d:.1f}米"

def search_knowledge(query):
    with open("knowledge.txt", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    hits = [l for l in lines if any(k in l for k in query)]
    return "\n".join(hits) if hits else "知识库中没有相关规范"

TOOLS_IMPL = {"get_object_location": get_object_location,
              "calculate_distance": calculate_distance,
              "search_knowledge": search_knowledge}

tools = [
    {"type": "function", "function": {
        "name": "get_object_location", "description": "查询物体位置",
        "parameters": {"type": "object",
                       "properties": {"name": {"type": "string"}},
                       "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "calculate_distance", "description": "计算机器人到物体的距离",
        "parameters": {"type": "object",
                       "properties": {"name": {"type": "string"}},
                       "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "search_knowledge", "description": "检索机器人操作规范知识库",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string", "description": "检索关键词"}},
                       "required": ["query"]}}},
]

def run_agent(instruction):
    messages = [
        {"role": "system", "content": "你是机器人任务规划助手。先用工具查物体位置和距离，涉及安全规范时检索知识库，再输出编号的动作步骤。"},
        {"role": "user", "content": instruction},
    ]
    for _ in range(5):  # 最多循环 5 轮，防止死循环
        resp = client.chat.completions.create(
            model="deepseek-chat", messages=messages, tools=tools)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            print(msg.content)
            return
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            result = TOOLS_IMPL[call.function.name](**args)
            print(f"[工具] {call.function.name}({args}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

if __name__ == "__main__":
    while True:
        cmd = input("\n请输入指令（输入 q 退出）: ")
        if cmd.strip() == "q":
            break
        run_agent(cmd)