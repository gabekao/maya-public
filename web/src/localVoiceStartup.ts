export type VoiceStartupStep = {
  id: string;
  label: string;
  state: "pending" | "active" | "complete";
};

export type VoiceStartupProgress = {
  phase: string;
  label: string;
  detail: string;
  elapsedSeconds: number;
  steps: VoiceStartupStep[];
};

export const VOICE_SUPERVISOR_REPORT_TIMEOUT_MS = 30_000;
export const VOICE_INITIAL_READY_TIMEOUT_MS = 120_000;
// The WSL supervisor permits 15 minutes for Qwen, 5 for Gemma, and 1 for
// final gateway readiness. Once it is reporting structured progress, the UI
// must not time out before those backend-owned health windows do.
export const VOICE_REPORTED_READY_TIMEOUT_MS = 22 * 60_000;

export const DEFAULT_STARTUP_STEPS: VoiceStartupStep[] = [
  { id: "supervisor", label: "WSL supervisor", state: "active" },
  { id: "qwen_process", label: "Qwen process", state: "pending" },
  { id: "model_weights", label: "Model weights", state: "pending" },
  { id: "cuda_warmup", label: "CUDA warmup", state: "pending" },
  { id: "qwen_api", label: "Qwen API + Ryan", state: "pending" },
  { id: "gemma_runtime", label: "Gemma Q4_0", state: "pending" },
  { id: "listener", label: "Local listener", state: "pending" },
];

export function voiceReadyDeadlineMs(
  startedAtMs: number,
  supervisorReported: boolean,
): number {
  return (
    startedAtMs +
    (supervisorReported
      ? VOICE_REPORTED_READY_TIMEOUT_MS
      : VOICE_INITIAL_READY_TIMEOUT_MS)
  );
}

export function waitingVoiceStartupProgress(
  elapsedSeconds: number,
): VoiceStartupProgress {
  return {
    phase: "supervisor_starting",
    label: "Starting WSL voice supervisor",
    detail: "Launching the local supervisor and waiting for its first status report.",
    elapsedSeconds: normalizedElapsed(elapsedSeconds),
    steps: DEFAULT_STARTUP_STEPS,
  };
}

export function unavailableVoiceStartupProgress(
  value: unknown,
  elapsedSeconds: number,
): VoiceStartupProgress | null {
  if (!isRecord(value) || value.state !== "unavailable") return null;
  const error =
    typeof value.error === "string" && value.error.trim()
      ? value.error.trim()
      : "The WSL voice launcher exited before its first status report.";
  return {
    phase: "unavailable",
    label: "Local voice supervisor did not start",
    detail: `${error} Check the Maya voice-sidecar logs, then retry start.`,
    elapsedSeconds: normalizedElapsed(elapsedSeconds),
    steps: DEFAULT_STARTUP_STEPS,
  };
}

export function voiceStartupProgress(
  value: unknown,
): VoiceStartupProgress | null {
  if (!isRecord(value)) return null;
  const sidecar = isRecord(value.sidecar) ? value.sidecar : value;
  const startup = isRecord(sidecar.startup) ? sidecar.startup : null;
  if (!startup) return null;

  const phase =
    typeof startup.phase === "string" ? startup.phase : "supervisor_starting";
  const label =
    typeof startup.label === "string"
      ? startup.label
      : "Starting local voice";
  const detail =
    typeof startup.detail === "string"
      ? startup.detail
      : "Waiting for the next local voice startup report.";
  const elapsedSeconds =
    typeof startup.elapsedSeconds === "number" &&
    Number.isFinite(startup.elapsedSeconds)
      ? normalizedElapsed(startup.elapsedSeconds)
      : 0;
  const steps = Array.isArray(startup.steps)
    ? startup.steps.flatMap((raw): VoiceStartupStep[] => {
        if (!isRecord(raw)) return [];
        if (
          typeof raw.id !== "string" ||
          typeof raw.label !== "string" ||
          !["pending", "active", "complete"].includes(String(raw.state))
        ) {
          return [];
        }
        return [
          {
            id: raw.id,
            label: raw.label,
            state: raw.state as VoiceStartupStep["state"],
          },
        ];
      })
    : [];

  return {
    phase,
    label,
    detail,
    elapsedSeconds,
    steps: steps.length > 0 ? steps : DEFAULT_STARTUP_STEPS,
  };
}

export function formatStartupElapsed(seconds: number): string {
  const normalized = normalizedElapsed(seconds);
  if (normalized < 60) return `${normalized}s`;
  const minutes = Math.floor(normalized / 60);
  const remainder = normalized % 60;
  return `${minutes}m ${remainder.toString().padStart(2, "0")}s`;
}

function normalizedElapsed(seconds: number): number {
  return Number.isFinite(seconds) ? Math.max(0, Math.round(seconds)) : 0;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
