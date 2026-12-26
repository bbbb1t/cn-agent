import KB from "./_lib/kbdata.mjs";

export default async function () {
  const chapters = KB.chapters || [];
  const points = KB.points || [];
  const list = chapters.map((c) => {
    const id = c.id || c.key;
    return {
      id,
      label: c.label || "",
      short: c.short || "",
      count: points.filter((p) => p.chapter === id).length,
    };
  });
  return Response.json({ chapters: list });
}
