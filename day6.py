import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # 读取 .env 里的 Key
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": "你是一个机器人任务规划助手，回答简洁。"},
        {"role": "user", "content": "机器人要去厨房拿一杯水，拆解成 3 个步骤。"},
    ],
)

print(response.choices[0].message.content)