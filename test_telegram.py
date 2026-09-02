import requests

bot_token = "8586229165:AAEf49wuZg3Y5LkxRkYcx5wm6wvOV3OSVO0"
chat_id = "6479342853"

url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

data = {
    "chat_id": chat_id,
    "text": "🔥 Test message from Python"
}

res = requests.post(url, data=data)

print(res.status_code)
print(res.text)