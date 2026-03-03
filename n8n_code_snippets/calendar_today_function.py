# Вставь этот код в ноду "Code" (язык Python) в n8n после ноды Google Calendar.
# Вход: один или несколько items от Google Calendar (Get All Events).

def format_event(e):
    start = e.get("start", {})
    if start.get("dateTime"):
        t = start["dateTime"][:16].replace("T", " ")
    elif start.get("date"):
        t = start["date"]
    else:
        t = "без времени"
    summary = e.get("summary") or "Без названия"
    return f"• {t}: {summary}"


# Собираем события из выхода Google Calendar (n8n передаёт вход в переменную items)
events = []
for item in items:
    data = item.get("json", item)
    if isinstance(data, list):
        events.extend(data)
    elif isinstance(data, dict) and "items" in data:
        events.extend(data["items"])
    elif isinstance(data, dict) and ("summary" in data or "start" in data):
        events.append(data)

# Альтернатива, если Google Calendar отдаёт один item с полем "items":
# events = items[0]["json"].get("items", []) if items else []

if not events:
    return [{"json": {"text": "На сегодня в календаре ничего нет."}}]

lines = [format_event(e) for e in events]
return [{
    "json": {
        "text": "Вот события на сегодня:\n" + "\n".join(lines),
        "rawEvents": events,
    }
}]
