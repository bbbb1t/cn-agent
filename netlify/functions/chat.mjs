import KBData from "./_lib/kbdata.mjs";
import { createKB } from "./_lib/kb.mjs";

const KB = createKB(KBData);
const GLM_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions";
const MODEL = "glm-4-flash";

function json(data, status) {
  return Response.json(data, { status: status || 200 });
}

export default async function (req) {
  if (req.method !== "POST") return json({ error: "接口不存在" }, 404);
  let payload;
  try {
    try {
      payload = await req.json();
    } catch (e) {
      return json({ error: "请求体必须是 JSON，并包含 question 字符串" }, 400);
    }
    const question = payload && typeof payload.question === "string" ? payload.question.trim().slice(0, 2000) : "";
    if (!question) throw new Error("empty");

    const key = process.env.GLM_API_KEY || "";
    if (!key) return json({ error: "未配置 GLM_API_KEY 环境变量" }, 500);

    const hits = KB.search(question, 3);
    if (!hits.length) {
      return json({ answer: "知识库中未检索到与该问题直接相关的知识点，请换一种问法。", sources: [] });
    }
    const systemPrompt =
      "你是《计算机网络》课程的复习助教。只能依据下面提供的课程知识点资料回答；" +
      "资料不足时，应明确说明。不要编造资料之外的内容。回答应条理清楚，" +
      "并标出所用资料的编号，例如 [资料1]、[资料2]。\n\n" + KB.contextText(hits);

    let resp;
    try {
      resp = await fetch(GLM_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: "Bearer " + key },
        body: JSON.stringify({
          model: MODEL,
          messages: [
            { role: "system", content: systemPrompt },
            { role: "user", content: question },
          ],
          temperature: 0.3,
          stream: false,
        }),
        signal: AbortSignal.timeout(50000),
      });
    } catch (e) {
      return json({ error: "模型服务调用失败" }, 502);
    }
    if (!resp.ok) return json({ error: "模型服务返回 HTTP " + resp.status }, 502);
    let result;
    try { result = await resp.json(); } catch (e) { return json({ error: "模型服务调用失败" }, 502); }
    const answer = result && result.choices && result.choices[0] && result.choices[0].message
      ? result.choices[0].message.content || "" : "";
    const sources = hits.map((h) => ({ id: h.point_id || "", title: h.title || "", source: h.source || "" }));
    return json({ answer, sources });
  } catch (e) {
    return json({ error: "请求体必须是 JSON，并包含 question 字符串" }, 400);
  }
}
