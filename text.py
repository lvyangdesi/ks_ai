import requests
import os
from dotenv import load_dotenv
load_dotenv()

API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not API_KEY:
    raise ValueError("❌ 请在 .env 中设置 DEEPSEEK_API_KEY")

url = "https://api.deepseek.com/v1/embeddings"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

data = {
    "model": "embed-small",
    "input": ["这是一个测试"]
}

response = requests.post(url, headers=headers, json=data)

print("状态码:", response.status_code)
print("返回结果:", response.json())
