// 从教师 retrieval.py 移植的 BM25F 检索（Node / Netlify Functions）
const K1 = 1.2;
const B = 0.75;
const FIELDS = [
  ["title", 3.0],
  ["aliases", 2.0],
  ["tags", 2.0],
  ["summary", 1.5],
  ["body", 1.0],
];
const TYPE_WEIGHTS = { example: 0.94, figure: 0.97 };

const CJK_RE = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]/;
const TRAILING_LATIN_PUNCT = /[.\-:/#+]+$/;
const LATIN_PUNCT = /[^0-9a-z]+/;

export function normalize(value) {
  let out = "";
  const s = value == null ? "" : String(value);
  for (let i = 0; i < s.length; i++) {
    let code = s.charCodeAt(i);
    if (code >= 0xff01 && code <= 0xff5e) code -= 0xfee0;
    let ch = String.fromCharCode(code);
    if (ch === "\u3000") ch = " ";
    out += ch.toLowerCase();
  }
  return out;
}

export function tokenize(text) {
  const value = normalize(text);
  const out = [];
  let i = 0;
  const n = value.length;
  while (i < n) {
    const ch = value[i];
    if (CJK_RE.test(ch)) {
      let j = i;
      while (j < n && CJK_RE.test(value[j])) j++;
      const run = value.slice(i, j);
      for (let pos = 0; pos < run.length; pos++) {
        out.push(run[pos]);
        if (pos + 1 < run.length) out.push(run.slice(pos, pos + 2));
      }
      i = j;
    } else if (ch.charCodeAt(0) < 128 && /[0-9a-z]/.test(ch)) {
      let j = i;
      while (j < n) {
        const c = value[j];
        if (c.charCodeAt(0) < 128 && (/[0-9a-z]/.test(c) || "._-/+:#".includes(c))) j++;
        else break;
      }
      const run = value.slice(i, j).replace(TRAILING_LATIN_PUNCT, "");
      if (run) {
        out.push(run);
        const parts = run.split(LATIN_PUNCT).filter((p) => p.length > 1 && p !== run);
        out.push(...parts);
      }
      i = j;
    } else {
      i++;
    }
  }
  return out;
}

function tableText(value) {
  const lines = [];
  const head = value.head || [];
  const rows = value.rows || [];
  if (head.length) lines.push(head.map(String).join(" | "));
  for (const row of rows) {
    if (Array.isArray(row)) lines.push(row.map(String).join(" | "));
  }
  return lines.join("\n");
}

export function sectionText(section) {
  const kind = section.k;
  const value = section.v;
  if (kind === "svg") return "";
  if (typeof value === "string") return value;
  if (kind === "bullets" && Array.isArray(value)) return value.map(String).join("\n");
  if (kind === "steps" && Array.isArray(value)) {
    return value
      .map((item, index) => {
        if (item && typeof item === "object") {
          const title = item.t || "第 " + (index + 1) + " 步";
          const detail = item.d || "";
          return ((index + 1) + ". " + title + " " + detail).trim();
        }
        return (index + 1) + ". " + item;
      })
      .join("\n");
  }
  if (kind === "flow" && Array.isArray(value)) return value.map(String).join(" → ");
  if (kind === "table" && value && typeof value === "object") return tableText(value);
  if (Array.isArray(value)) return value.map(String).join("\n");
  if (value && typeof value === "object") return tableText(value);
  return String(value == null ? "" : value);
}

export function pointBodyText(point) {
  const chunks = [];
  for (const section of point.sections || []) {
    const label = section.l;
    const text = sectionText(section);
    if (!text) continue;
    if (label) chunks.push("【" + label + "】\n" + text);
    else chunks.push(text);
  }
  return chunks.join("\n\n");
}

export function pointSearchText(point) {
  const parts = [];
  for (const section of point.sections || []) {
    if (section.l) parts.push(String(section.l));
    const text = sectionText(section);
    if (text) parts.push(text);
  }
  return parts.join("\n");
}

export function createKB(data) {
  const chapters = data.chapters || [];
  const chapterMap = new Map();
  for (const c of chapters) chapterMap.set(c.id || c.key, c);
  const points = data.points || [];
  const byId = new Map();
  for (const p of points) byId.set(p.id, p);

  const docs = [];
  const postings = new Map();
  const df = new Map();

  for (const point of points) {
    const source = {
      title: point.title || "",
      aliases: (point.aliases || []).join(" "),
      tags: (point.tags || []).join(" "),
      summary: point.summary || "",
      body: pointSearchText(point),
    };
    const wtf = new Map();
    let weightedLen = 0;
    for (const [field, weight] of FIELDS) {
      const tokens = tokenize(source[field] || "");
      weightedLen += tokens.length * weight;
      for (const token of tokens) wtf.set(token, (wtf.get(token) || 0) + weight);
    }
    docs.push({ dl: Math.max(weightedLen, 1.0), wtf, point });
  }

  docs.forEach((doc, docIndex) => {
    for (const [token, weight] of doc.wtf) {
      if (!postings.has(token)) postings.set(token, new Map());
      postings.get(token).set(docIndex, weight);
      df.set(token, (df.get(token) || 0) + 1);
    }
  });
  const avgDl = docs.length ? docs.reduce((s, d) => s + d.dl, 0) / docs.length : 1.0;

  function idf(token) {
    const d = df.get(token) || 0;
    return Math.log(1 + (docs.length - d + 0.5) / (d + 0.5));
  }

  function phraseBoost(point, query) {
    const nq = normalize(query).replace(/\s+/g, "");
    if (nq.length < 2) return 1.0;
    const contains = (haystack) => normalize(haystack).replace(/\s+/g, "").includes(nq);
    if (contains(point.title || "")) return 2.3;
    if ((point.aliases || []).some(contains)) return 1.9;
    if ((point.tags || []).some(contains)) return 1.5;
    if (contains(point.summary || "")) return 1.25;
    return 1.0;
  }

  function queryTokens(query) {
    const raw = [];
    const seen = new Set();
    for (const t of tokenize(query)) {
      if (t && !seen.has(t)) { seen.add(t); raw.push(t); }
    }
    const strong = raw.filter((t) => t.length >= 2 || /[0-9a-z]/.test(t));
    return strong.length ? strong : raw;
  }

  function search(query, topK = 5) {
    query = String(query || "").trim();
    if (!query) return [];
    const tokens = queryTokens(query);
    if (!tokens.length) return [];
    const scores = new Map();
    const hits = new Map();
    for (const token of tokens) {
      const post = postings.get(token);
      if (!post) continue;
      const w = idf(token);
      for (const [docIndex, wtf] of post) {
        const doc = docs[docIndex];
        const denom = wtf + K1 * (1 - B + (B * doc.dl) / avgDl);
        scores.set(docIndex, (scores.get(docIndex) || 0) + (w * wtf * (K1 + 1)) / denom);
        hits.set(docIndex, (hits.get(docIndex) || 0) + 1);
      }
    }
    if (!scores.size) return [];
    const ranked = [];
    for (const [docIndex, base] of scores) {
      const point = docs[docIndex].point;
      const coverage = hits.get(docIndex) / tokens.length;
      const importance = 1 + 0.13 * ((point.importance || 2) - 1);
      const typeWeight = TYPE_WEIGHTS[point.type] || 1.0;
      const score = base * (0.42 + 0.58 * coverage) * phraseBoost(point, query) * importance * typeWeight;
      ranked.push([score, point]);
    }
    ranked.sort((a, b) => b[0] - a[0] || (b[1].importance || 0) - (a[1].importance || 0));
    const k = Math.max(1, parseInt(topK, 10) || 5);
    return ranked.slice(0, k).map(([score, point], i) => {
      const chapter = chapterMap.get(point.chapter) || {};
      return {
        n: i + 1,
        point_id: point.id,
        title: point.title || "",
        score: Math.round(score * 1e6) / 1e6,
        chapter: point.chapter || "",
        chapter_short: chapter.short || chapter.label || "",
        chapter_label: chapter.label || chapter.short || "",
        source: point.source || "",
        slides: point.slides || [],
        snippet: (point.summary || "").slice(0, 160),
      };
    });
  }

  function contextText(results) {
    const blocks = [];
    for (const r of results) {
      const point = byId.get(r.point_id);
      if (!point) continue;
      blocks.push(
        [
          "【资料" + r.n + "】",
          "知识点ID：" + point.id,
          "标题：" + (point.title || ""),
          "章节：" + r.chapter_label,
          "来源：" + (point.source || ""),
          "摘要：" + (point.summary || ""),
          "正文：",
          pointBodyText(point),
        ].join("\n")
      );
    }
    return blocks.join("\n\n");
  }

  return { chapters, chapterMap, points, byId, docs, avgDl, search, contextText };
}
