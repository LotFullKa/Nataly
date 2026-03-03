# 1. Скопируй .env и заполни ключи
cp .env.example .env
cp n8n_workflows.json.example n8n_workflows.json


# 3. Собери и запусти
sudo docker compose up --build -d