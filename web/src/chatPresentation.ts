export type SourceLike = {
  reference: string;
  url: string;
};

export function providerLabel(
  provider?: string | null,
  model?: string | null,
): string {
  const normalized = (provider ?? "").trim().toLowerCase();
  const providerName =
    normalized === "z.ai" || normalized === "zai" || normalized === "glm"
      ? "GLM"
      : normalized === "deepseek"
        ? "DeepSeek"
        : normalized === "mock"
          ? "Mock"
          : (provider ?? "").trim();
  const modelName = (model ?? "").trim();
  if (providerName && modelName) return `${providerName} · ${modelName}`;
  return providerName || modelName;
}

export function linkSourceCitations(
  content: string,
  sources: SourceLike[],
): string {
  let rendered = content;
  for (const source of sources) {
    const url = safeMarkdownUrl(source.url);
    const reference = source.reference.trim();
    if (!url || !reference) continue;
    const escapedReference = escapeRegExp(reference);
    rendered = rendered.replace(
      new RegExp(`\\[${escapedReference}\\](?!\\()`, "g"),
      `[${reference}](${url})`,
    );
    rendered = rendered.replace(
      new RegExp(`\\[Source: ${escapedReference}\\](?!\\()`, "g"),
      `[Source: ${reference}](${url})`,
    );
  }
  return rendered;
}

function safeMarkdownUrl(value: string): string {
  try {
    const url = new URL(value);
    if (url.protocol !== "http:" && url.protocol !== "https:") return "";
    return url.toString().replaceAll(")", "%29");
  } catch {
    return "";
  }
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
