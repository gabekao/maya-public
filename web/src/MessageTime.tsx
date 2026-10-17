type Props = {
  value?: string | Date | null;
};

export function MessageTime({ value }: Props) {
  if (!value) return null;
  const parsed = value instanceof Date ? value : new Date(value);
  if (Number.isNaN(parsed.getTime())) return null;
  const iso = parsed.toISOString();
  const local = new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(parsed);
  return (
    <time className="message-time" dateTime={iso} title={iso}>
      {local}
    </time>
  );
}
