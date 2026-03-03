// Вставь в ноду Function после Google Calendar.
// Учитывает: один item с полем items; несколько items (по одному событию); массив на верхнем уровне.

const allInputs = $input.all();
let events = [];

for (const item of allInputs) {
  const data = item.json;

  if (Array.isArray(data)) {
    events = events.concat(data);
  } else if (data && typeof data === "object") {
    if (Array.isArray(data.items)) {
      events = events.concat(data.items);
    } else if (data.summary !== undefined || (data.start && data.start.dateTime)) {
      events.push(data);
    }
  }
}

if (events.length === 0) {
  const first = allInputs[0]?.json;
  const keys = first && typeof first === "object" ? Object.keys(first).join(", ") : "—";
  return [{
    json: {
      text: "На сегодня в календаре ничего нет. (Пришло полей: " + keys + ")",
      _debug_keys: keys
    }
  }];
}

const lines = events.map((e) => {
  const start = e.start?.dateTime || e.start?.date || "без времени";
  const t = typeof start === "string" ? start.slice(0, 16).replace("T", " ") : start;
  const summary = e.summary || "Без названия";
  return `• ${t}: ${summary}`;
});

return [{
  json: {
    text: "Вот события на сегодня:\n" + lines.join("\n"),
    rawEvents: events
  }
}];
