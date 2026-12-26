import KB from "./_lib/kbdata.mjs";

export default async function () {
  const chapters = KB.chapters || [];
  const points = KB.points || [];
  return Response.json({
    ok: true,
    model: "glm-4-flash",
    api_key_configured: !!process.env.GLM_API_KEY,
    chapters: chapters.length,
    points: points.length,
  });
}
