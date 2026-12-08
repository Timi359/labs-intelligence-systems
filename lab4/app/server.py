import json
import re
import time
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
OLLAMA_URL = "http://127.0.0.1:11434/v1/chat/completions"
MODEL = "qwen3-cards"
HOST, PORT = "127.0.0.1", 8766
MAX_LOG_CHARS = 100_000
MAX_BODY_BYTES = 400_000
MAX_INCIDENTS = 3
EXCERPT_FOR_MODEL = 2500
EXCERPT_FOR_UI = 1500
REQUEST_TIMEOUT = 60
TOTAL_BUDGET = 150
TEMPERATURE = 0.2
RETRY_TEMPERATURE = 0.4
MAX_TOKENS = 300

SYSTEM_PROMPT = (
    "Ти допомагаєш розібратися з помилками в Python-застосунках будь-якого фреймворку чи бібліотеки. "
    "Тобі дають тип помилки, місце в коді і фрагмент логу. Поясни українською: cause (причина помилки) "
    "і fix (що конкретно зробити). Кожне поле: 1-2 короткі речення.\n"
    "Спирайся лише на наданий фрагмент. Не вигадуй назв файлів, функцій і змінних, яких у ньому немає.\n"
    'Поверни лише JSON: {"cause":"...","fix":"..."}'
)
EXAMPLES = [
    (
        {"error_type": "KeyError", "message": "'owner_id'", "where": "routers/books.py, рядок 42, у get_book",
         "request": "GET /books/7 → 500", "model_text": "ERROR: Exception in ASGI application\nTraceback (most recent call last):\n  File \"/app/routers/books.py\", line 42, in get_book\n    owner = book[\"owner_id\"]\nKeyError: 'owner_id'"},
        {"cause": "Код звертається до ключа owner_id у словнику book, але такого ключа в ньому немає.",
         "fix": 'Перевірте, що book містить owner_id, або використайте book.get("owner_id") і обробіть випадок None.'},
    ),
    (
        {"error_type": "sqlalchemy.exc.OperationalError", "message": '(psycopg2.OperationalError) connection to server at "localhost" (127.0.0.1), port 5432 failed: Connection refused',
         "where": None, "request": None, "model_text": 'ERROR: sqlalchemy.exc.OperationalError: connection to server at "localhost" (127.0.0.1), port 5432 failed: Connection refused'},
        {"cause": "Застосунок не зміг підключитися до бази PostgreSQL на localhost:5432: сервер не приймає з\'єднання.",
         "fix": "Запустіть PostgreSQL і перевірте хост, порт та рядок підключення в налаштуваннях застосунку."},
    ),
]

TB_START = "Traceback (most recent call last):"
CHAIN_MARKERS = ("The above exception was the direct cause", "During handling of the above exception")
LEVEL_RE = re.compile(r"\b(WARNING|WARN|ERROR|CRITICAL|FATAL)\b", re.IGNORECASE)
LEVEL_PREFIX_RE = re.compile(r"^\s*(?:WARNING|WARN|ERROR|CRITICAL|FATAL)\b:?\s*", re.IGNORECASE)
BARE_EXC_RE = re.compile(r"^\s*[A-Za-z_][\w.]*(?:Error|Exception|Warning|Interrupt|Exit|Iteration|Group)\b")
EXC_NAME_RE = re.compile(r"\b([A-Za-z_][\w.]*(?:Error|Exception|Warning|Interrupt|Exit|Iteration|Group))\b")
FRAME_RE = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')
REQUEST_RE = re.compile(r'"(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS) (\S+) HTTP/[\d.]+" (5\d\d)')
LIBRARY_MARKERS = ("site-packages", "dist-packages", "/lib/python", "\\lib\\python", "<frozen")


def has_log_level(line):
    """Не вважає слово Error у HTTP-рядку доступу окремим рівнем логування."""
    return bool(LEVEL_RE.search(line)) and not REQUEST_RE.search(line)


def clip(text, limit):
    if len(text) <= limit:
        return text
    head = 300
    return text[:head] + "\n...\n" + text[-(limit - head - 5):]


def short_path(path):
    return "/".join(path.replace("\\", "/").split("/")[-3:])


def read_traceback(lines, i):
    j = i + 1
    while j < len(lines) and lines[j][:1] in (" ", "\t"):
        j += 1
    if j < len(lines):
        return j + 1, lines[j].strip()
    return j, ""


def make_traceback_incident(lines, start, end, exc_line):
    text = "\n".join(lines[start:end])
    if exc_line:
        name, _, rest = exc_line.partition(":")
        if re.fullmatch(r"[\w.]+", name.strip()):
            error_type, message = name.strip(), rest.strip()
        else:
            error_type, message = "Помилка", exc_line
    else:
        error_type, message = "Обрізаний traceback", "Немає рядка з винятком"
    frames = FRAME_RE.findall(text)
    user_frames = [frame for frame in frames if not any(mark in frame[0] for mark in LIBRARY_MARKERS)]
    chosen = (user_frames or frames or [None])[-1]
    where = f"{short_path(chosen[0])}, рядок {chosen[1]}, у {chosen[2]}" if chosen else None
    request = None
    for line in lines[end:end + 4]:
        match = REQUEST_RE.search(line)
        if match:
            request = f"{match.group(1)} {match.group(2)} → {match.group(3)}"
            break
    return {"pos": start, "kind": "traceback", "error_type": error_type, "message": message,
            "where": where, "request": request, "text": text}


def make_log_incident(pos, group_lines):
    text = "\n".join(group_lines)
    first = LEVEL_PREFIX_RE.sub("", group_lines[0]).strip()
    match = EXC_NAME_RE.search(first)
    if match:
        error_type = match.group(1)
        message = first[match.end():].lstrip(": ").strip() or first
    else:
        error_type, message = "Запис лог-рівня", first
    return {"pos": pos, "kind": "log", "error_type": error_type, "message": message,
            "where": None, "request": None, "text": text}


def extract_incidents(log):
    lines = log.split("\n")
    used, found = set(), []
    i = 0
    while i < len(lines):
        if not lines[i].strip().startswith(TB_START):
            i += 1
            continue
        end, exc = read_traceback(lines, i)
        while True:
            k = end
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k < len(lines) and lines[k].strip().startswith(CHAIN_MARKERS):
                k += 1
                while k < len(lines) and not lines[k].strip():
                    k += 1
                if k < len(lines) and lines[k].strip().startswith(TB_START):
                    end, exc = read_traceback(lines, k)
                    continue
            break
        start = i - 1 if i > 0 and (i - 1) not in used and has_log_level(lines[i - 1]) else i
        used.update(range(start, end))
        found.append(make_traceback_incident(lines, start, end, exc))
        i = end
    group = []
    for idx, line in enumerate(lines):
        if idx in used or not (has_log_level(line) or BARE_EXC_RE.match(line)):
            continue
        if group and idx - group[-1] > 1:
            found.append(make_log_incident(group[0], [lines[g] for g in group]))
            group = []
        group.append(idx)
    if group:
        found.append(make_log_incident(group[0], [lines[g] for g in group]))
    unique = {}
    for inc in sorted(found, key=lambda item: item["pos"]):
        key = (inc["error_type"], inc["message"], inc["where"])
        if key in unique:
            unique[key]["count"] += 1
        else:
            inc["count"] = 1
            inc["model_text"] = clip(inc["text"], EXCERPT_FOR_MODEL)
            unique[key] = inc
    return list(unique.values())


class ModelError(Exception):
    def __init__(self, status, message, fatal=True):
        super().__init__(message)
        self.status, self.message, self.fatal = status, message, fatal


def incident_prompt(inc):
    parts = [f"Тип помилки: {inc['error_type']}", f"Повідомлення: {inc['message'] or '—'}",
             f"Місце: {inc['where'] or 'не визначено'}"]
    if inc["request"]:
        parts.append(f"Запит: {inc['request']}")
    parts.append("Фрагмент логу:\n" + inc["model_text"])
    return "\n".join(parts)


def call_model(messages, temperature, timeout):
    body = {"model": MODEL, "messages": messages, "temperature": temperature,
            "max_tokens": MAX_TOKENS, "response_format": {"type": "json_object"},
            "reasoning_effort": "none", "stream": False}
    request = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            completion = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise ModelError(502, f"Ollama не знайшла модель {MODEL}. Перевірте README і створіть її з Modelfile.")
        raise ModelError(502, f"Ollama повернула помилку HTTP {error.code}.")
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise ModelError(504, "Модель відповідає надто довго. Спробуйте менший фрагмент логу.")
        raise ModelError(503, "Не вдалося під’єднатися до Ollama. Запустіть Ollama і перевірте локальний API.")
    except TimeoutError:
        raise ModelError(504, "Модель відповідає надто довго. Спробуйте менший фрагмент логу.")
    except json.JSONDecodeError:
        raise ModelError(502, "Ollama повернула неправильну відповідь.")
    try:
        choice = completion["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ModelError(502, "Модель повернула відповідь у неочікуваному форматі.", fatal=False)
    if choice.get("finish_reason") == "length":
        raise ModelError(502, "Відповідь моделі обрізано лімітом токенів.", fatal=False)
    return content


def parse_explanation(content):
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3].strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("немає JSON-об'єкта")
    data = json.loads(text[start:end + 1])
    cause, fix = data.get("cause"), data.get("fix")
    if not (isinstance(cause, str) and isinstance(fix, str) and cause.strip() and fix.strip()):
        raise ValueError("немає полів cause/fix")
    return cause.strip()[:500], fix.strip()[:500]


def explain(inc, deadline):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_inc, answer in EXAMPLES:
        messages.append({"role": "user", "content": incident_prompt(example_inc)})
        messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
    messages.append({"role": "user", "content": incident_prompt(inc)})
    for attempt in range(2):
        timeout = min(REQUEST_TIMEOUT, deadline - time.monotonic())
        if timeout < 5:
            raise ModelError(504, "Вичерпано загальний час аналізу.", fatal=False)
        try:
            return parse_explanation(call_model(messages, TEMPERATURE if attempt == 0 else RETRY_TEMPERATURE, timeout))
        except ModelError as error:
            if error.fatal:
                raise
        except ValueError:
            pass
    raise ModelError(502, "Модель не змогла сформувати коректну відповідь для цього фрагмента.", fatal=False)


def send_json(handler, status, payload):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(data)


def public_view(index, inc):
    return {"index": index, "kind": inc["kind"], "error_type": inc["error_type"],
            "message": inc["message"], "where": inc["where"], "request": inc["request"],
            "count": inc["count"], "excerpt": clip(inc["text"], EXCERPT_FOR_UI)}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(APP_DIR), **kwargs)

    def do_GET(self):
        requested_path = self.path.split("?", 1)[0]
        if requested_path in ("/", "/index.html", "/styles.css"):
            self.path = "/index.html" if requested_path == "/" else requested_path
            return super().do_GET()
        send_json(self, 404, {"error": "Сторінку не знайдено."})

    def emit(self, event):
        self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
        self.wfile.flush()

    def do_POST(self):
        if self.path != "/api/analyze":
            send_json(self, 404, {"error": "Сторінку не знайдено."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                send_json(self, 400, {"error": "Перевірте розмір запиту."})
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            log = str(payload.get("log", "")).replace("\r\n", "\n").replace("\r", "\n").strip()
        except (ValueError, TypeError, AttributeError):
            send_json(self, 400, {"error": "Некоректний запит."})
            return
        if not log:
            send_json(self, 400, {"error": "Вставте лог або traceback."})
            return
        if len(log) > MAX_LOG_CHARS:
            send_json(self, 400, {"error": f"Лог завеликий. Максимум {MAX_LOG_CHARS} символів."})
            return
        self.stream_analysis(log)

    def stream_analysis(self, log):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            incidents = extract_incidents(log)
            shown = incidents[:MAX_INCIDENTS]
            self.emit({"type": "incidents", "total": len(incidents),
                       "items": [public_view(n, inc) for n, inc in enumerate(shown)]})
            deadline = time.monotonic() + TOTAL_BUDGET
            for n, inc in enumerate(shown):
                try:
                    cause, fix = explain(inc, deadline)
                    self.emit({"type": "result", "index": n, "cause": cause, "fix": fix})
                except ModelError as error:
                    if error.fatal:
                        self.emit({"type": "error", "message": error.message})
                        return
                    self.emit({"type": "result", "index": n, "error": error.message})
            self.emit({"type": "done"})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as error:
            print(f"Непередбачена помилка: {error!r}")
            try:
                self.emit({"type": "error", "message": "Не вдалося проаналізувати лог. Повторіть спробу."})
            except Exception:
                pass

    def log_message(self, format, *args):
        print(f"[{self.log_date_time_string()}] {format % args}")


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Server start at: http://{HOST}:{PORT}")
    print("Stop: Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stop")
    finally:
        server.server_close()
