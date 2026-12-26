import KBData from "./_lib/kbdata.mjs";
import { createKB, pointBodyText } from "./_lib/kb.mjs";

const KB = createKB(KBData);

function pointResponse(point) {
  const chapter = KB.chapterMap.get(point.chapter) || {};
  return {
    id: point.id || "",
    chapter: point.chapter || "",
    chapterLabel: chapter.label || chapter.short || "",
    title: point.title || "",
    summary: point.summary || "",
    text: pointBodyText(point),
    source: point.source || "",
  };
}

export default async function (req) {
  const url = new URL(req.url);
  const chapter = (url.searchParams.get("chapter") || "").trim();
  const q = (url.searchParams.get("q") || "").trim();
  if (chapter && !KB.chapterMap.has(chapter)) {
    return Response.json({ error: "chapter 参数无效：" + chapter }, { status: 400 });
  }
  let points;
  if (q) {
    const hits = KB.search(q, KB.points.length);
    points = [];
    for (const hit of hits) {
      if (chapter && hit.chapter !== chapter) continue;
      const point = KB.byId.get(hit.point_id);
      if (point) points.push(pointResponse(point));
    }
  } else {
    points = KB.points
      .filter((p) => !chapter || p.chapter === chapter)
      .map(pointResponse);
  }
  return Response.json({ chapter, query: q, count: points.length, points });
}
