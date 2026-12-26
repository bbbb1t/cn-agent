import json
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from retrieval import KnowledgeBase, point_body_text

# ========== 只改这一行：填写你自己的 GLM API Key ==========
import os
GLM_API_KEY = os.environ.get("GLM_API_KEY", "")
# ========================================================

GLM_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
MODEL = "glm-4-flash"
ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"


def load_knowledge():
    data = json.loads((ROOT / "knowledge" / "kb.json").read_text(encoding="utf-8"))
    return data, KnowledgeBase(data)


KB_DATA, KB = load_knowledge()
CHAPTER_LIST = []
for chapter in KB.chapters:
    chapter_id = chapter.get("id") or chapter.get("key")
    CHAPTER_LIST.append(
        {
            "id": chapter_id,
            "label": chapter.get("label") or "",
            "short": chapter.get("short") or "",
            "count": sum(1 for point in KB.points if point.get("chapter") == chapter_id),
        }
    )


def api_key_configured():
    return bool(GLM_API_KEY) and "替换" not in GLM_API_KEY


def clamp_question_length(question):
    if not isinstance(question, str):
        return ""
    return question.strip()[:2000]


def point_response(point):
    chapter = KB.chapter_map.get(point.get("chapter"), {})
    return {
        "id": point.get("id") or "",
        "chapter": point.get("chapter") or "",
        "chapterLabel": chapter.get("label") or chapter.get("short") or "",
        "title": point.get("title") or "",
        "summary": point.get("summary") or "",
        "text": point_body_text(point),
        "source": point.get("source") or "",
    }


class Handler(SimpleHTTPRequestHandler):
    """提供静态页面，并提供章节、知识点检索和 AI 问答接口。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def send_json(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlsplit(self.path)
        if parsed.path == "/api/health":
            self.send_json(
                200,
                {
                    "ok": True,
                    "model": MODEL,
                    "api_key_configured": api_key_configured(),
                    "chapters": len(CHAPTER_LIST),
                    "points": len(KB.points),
                },
            )
            return

        if parsed.path == "/api/chapters":
            self.send_json(200, {"chapters": CHAPTER_LIST})
            return

        if parsed.path == "/api/points":
            self.handle_points(parse_qs(parsed.query))
            return

        if parsed.path.startswith("/api/"):
            self.send_json(404, {"error": "接口不存在"})
            return

        super().do_GET()

    def handle_points(self, query):
        chapter = (query.get("chapter") or [""])[0].strip()
        q = (query.get("q") or [""])[0].strip()

        if chapter and chapter not in KB.chapter_map:
            self.send_json(400, {"error": "chapter 参数无效：%s" % chapter})
            return

        if q:
            hits = KB.search(q, top_k=len(KB.points))
            points = []
            for hit in hits:
                if chapter and hit.get("chapter") != chapter:
                    continue
                point = KB.by_id.get(hit.get("point_id"))
                if point is not None:
                    points.append(point_response(point))
        else:
            points = [
                point_response(point)
                for point in KB.points
                if not chapter or point.get("chapter") == chapter
            ]

        self.send_json(
            200,
            {
                "chapter": chapter,
                "query": q,
                "count": len(points),
                "points": points,
            },
        )

    def do_POST(self):
        parsed = urlsplit(self.path)
        if parsed.path != "/api/chat":
            self.send_json(404, {"error": "接口不存在"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 20000:
                raise ValueError("body too large")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            question = parse_question(payload)
        except Exception:
            self.send_json(400, {"error": "请求体必须是 JSON，并包含 question 字符串"})
            return

        if not api_key_configured():
            self.send_json(500, {"error": "请先在 server.py 顶部填写 GLM_API_KEY"})
            return

        hits = KB.search(question, top_k=3)
        if not hits:
            self.send_json(
                200,
                {
                    "answer": "知识库中未检索到与该问题直接相关的知识点，请换一种问法。",
                    "sources": [],
                },
            )
            return

        system_prompt = (
            "你是《计算机网络》课程的复习助教。只能依据下面提供的课程知识点资料回答；"
            "资料不足时，应明确说明。不要编造资料之外的内容。回答应条理清楚，"
            "并标出所用资料的编号，例如 [资料1]、[资料2]。\n\n"
            + KB.context_text(hits)
        )

        request_body = json.dumps(
            {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
                "temperature": 0.3,
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        request = urllib.request.Request(
            GLM_URL,
            data=request_body,
            headers={
                "Authorization": "Bearer " + GLM_API_KEY,
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))
            answer = result["choices"][0]["message"]["content"]
            sources = [
                {
                    "id": hit.get("point_id") or "",
                    "title": hit.get("title") or "",
                    "source": hit.get("source") or "",
                }
                for hit in hits
            ]
            self.send_json(200, {"answer": answer, "sources": sources})
        except urllib.error.HTTPError as exc:
            print("[GLM] HTTP", exc.code, flush=True)
            self.send_json(502, {"error": "模型服务返回 HTTP " + str(exc.code)})
        except Exception:
            self.send_json(502, {"error": "模型服务调用失败"})


def parse_question(payload):
    if not isinstance(payload, dict):
        raise ValueError("payload must be object")
    question = clamp_question_length(payload.get("question"))
    if not question:
        raise ValueError("question is empty")
    return question


if __name__ == "__main__":
    print("starting service ...", flush=True)
    HOST = os.environ.get("HOST", "0.0.0.0")
    PORT = int(os.environ.get("PORT", "8000"))
    print("listening on", HOST, PORT, flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
