import {
  useCallback,
  useEffect,
  useMemo,
  useReducer,
  useRef,
  useState,
} from "react";
import {
  getSession,
  TranscriptRevisionConflictError,
  type ConversationTurn,
  type ConversationBrain,
  type LocalVoicePreset,
  type Status,
  type TemporalState,
  type TranscriptionState,
  type TurnTranscription,
  updateTurnTranscript,
} from "./api";
import {
  formatVoiceElapsed,
  gemmaInputModeDescription,
  gemmaInputModeLabel,
  initialVoicePathState,
  isRecoverableTranscriptCaptureError,
  isSpeechInterruptKind,
  normalizeGemmaInputMode,
  voicePathLanes,
  voicePathReducer,
  voiceRuntimeMetadata,
  type GemmaInputMode,
  type VoiceRuntimeMetadata,
} from "./localVoicePath";
import {
  DEFAULT_STARTUP_STEPS,
  formatStartupElapsed,
  unavailableVoiceStartupProgress,
  voiceReadyDeadlineMs,
  VOICE_SUPERVISOR_REPORT_TIMEOUT_MS,
  voiceStartupProgress,
  waitingVoiceStartupProgress,
  type VoiceStartupProgress,
} from "./localVoiceStartup";
import {
  appendLiveSignalSample,
  paddedLiveSignal,
} from "./localVoiceSignal";
import { MessageTime } from "./MessageTime";

type HistoryMessage = {
  role: "user" | "assistant" | "system";
  content: string;
  deliveryState?: "complete" | "pending" | "interrupted";
  heardThrough?: number | null;
  turnId?: string;
  authorshipCycleId?: string | null;
  voiceSegmentKind?:
    | "bridge"
    | "continuation"
    | "repair"
    | "clarification"
    | null;
  triggeringRevisionId?: string | null;
  transcription?: TurnTranscription | null;
  triggerKind?: string | null;
  createdAt?: string;
};

type DisplayMessage = HistoryMessage & {
  voiceSegmentKind:
    | "bridge"
    | "continuation"
    | "repair"
    | "clarification"
    | null;
  triggeringRevisionId: string | null;
  transcription: TurnTranscription | null;
};

type TranscriptNode = {
  id: string;
  linked: boolean;
  messages: DisplayMessage[];
};

type TranscriptConflict = {
  content: string;
  revisionId: string;
};

type TranscriptEditor = {
  turnId: string;
  draft: string;
  baseline: string;
  baseRevisionId: string;
  saving: boolean;
  error: string | null;
  conflict: TranscriptConflict | null;
};

type Props = {
  status: Status;
  sessionId: string | null;
  temporal: TemporalState | null;
  conversationBrain: ConversationBrain;
  historyMessages: HistoryMessage[];
  ensureSession: () => Promise<string>;
  closeSession: () => Promise<void>;
  onChanged: () => Promise<void>;
  onConnectionChanged: (connected: boolean) => void;
  setError: (error: string | null) => void;
};

type CapturePhase =
  | "idle"
  | "connecting"
  | "listening"
  | "hearing"
  | "finalizing"
  | "responding"
  | "speaking"
  | "error";

type CaptureResources = {
  stream: MediaStream;
  context: AudioContext;
  source: MediaStreamAudioSourceNode;
  worklet: AudioWorkletNode;
  sink: GainNode;
};

type PlaybackResources = {
  context: AudioContext;
  gain: GainNode;
};

type AudioDescriptor = {
  epoch: number;
  fragmentId: string;
  sampleRate: number;
  text: string;
  authorityRole: "non_authoritative_preamble" | "authoritative_answer";
};

type PcmRemainder = {
  epoch: number;
  fragmentId: string;
  byte: number;
};

type PlaybackSegment = {
  startAt: number;
  sampleRate: number;
  samples: number;
};

type PlaybackFragment = AudioDescriptor & {
  segments: PlaybackSegment[];
  sources: Set<AudioBufferSourceNode>;
  totalSamples: number;
  acknowledgedSamples: number;
  finalAcknowledgementSent: boolean;
  serverDone: boolean;
};

type ServerEvent = Record<string, unknown>;

type VoicePreset = {
  label: string;
  description: string;
};

const VOICE_READY_RETRY_MS = 1_250;

const INPUT_SAMPLE_RATE = 16_000;
const OUTPUT_SAMPLE_RATE = 24_000;
const INPUT_FRAME_SAMPLES = 320;
const MAX_SOCKET_BUFFER_BYTES = 512 * 1024;
const CONNECT_TIMEOUT_MS = 12_000;
const SILENCE_FRAME = new ArrayBuffer(INPUT_FRAME_SAMPLES * 2);

const DEFAULT_PRESETS: Record<LocalVoicePreset, VoicePreset> = {
  responsive: {
    label: "Responsive",
    description: "Faster turn completion for quick back-and-forth.",
  },
  balanced: {
    label: "Balanced",
    description: "Natural pauses without making the conversation feel sluggish.",
  },
  patient: {
    label: "Patient",
    description: "More room for pauses inside longer thoughts.",
  },
};

const CAPTURE_WORKLET_SOURCE = `
class MayaPcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / ${INPUT_SAMPLE_RATE};
    this.sourceSamples = [];
    this.sourcePosition = 0;
    this.outputFrame = new Int16Array(${INPUT_FRAME_SAMPLES});
    this.outputOffset = 0;
    this.levelPeak = 0;
    this.levelSamples = 0;
  }

  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input || input.length === 0) return true;

    for (let index = 0; index < input.length; index += 1) {
      const sample = input[index];
      this.sourceSamples.push(sample);
      this.levelPeak = Math.max(this.levelPeak, Math.abs(sample));
    }

    this.levelSamples += input.length;
    if (this.levelSamples >= sampleRate / 20) {
      this.port.postMessage({ type: "level", value: this.levelPeak });
      this.levelPeak = 0;
      this.levelSamples = 0;
    }

    while (this.sourcePosition + 1 < this.sourceSamples.length) {
      const lowerIndex = Math.floor(this.sourcePosition);
      const fraction = this.sourcePosition - lowerIndex;
      const lower = this.sourceSamples[lowerIndex];
      const upper = this.sourceSamples[lowerIndex + 1];
      const value = lower + (upper - lower) * fraction;
      const clamped = Math.max(-1, Math.min(1, value));
      this.outputFrame[this.outputOffset] =
        clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
      this.outputOffset += 1;
      this.sourcePosition += this.ratio;

      if (this.outputOffset === this.outputFrame.length) {
        const frame = this.outputFrame;
        this.port.postMessage(frame.buffer, [frame.buffer]);
        this.outputFrame = new Int16Array(${INPUT_FRAME_SAMPLES});
        this.outputOffset = 0;
      }
    }

    const consumed = Math.min(
      Math.floor(this.sourcePosition),
      Math.max(0, this.sourceSamples.length - 1),
    );
    if (consumed > 0) {
      this.sourceSamples.splice(0, consumed);
      this.sourcePosition -= consumed;
    }
    return true;
  }
}

registerProcessor("maya-pcm-capture", MayaPcmCaptureProcessor);
`;

export function LocalVoiceConversation(props: Props) {
  const runtime = props.status.localVoice;
  const presets = useMemo(
    () => resolvePresets(props.status),
    [props.status],
  );
  const defaultPreset = resolveDefaultPreset(props.status);
  const defaultVoiceMetadata = useMemo(
    () =>
      voiceRuntimeMetadata(props.status, {
        deepseekModel: props.status.cognition.fastPath.model,
      }),
    [props.status],
  );
  const [preset, setPreset] = useState<LocalVoicePreset>(defaultPreset);
  const [voiceMetadata, setVoiceMetadata] =
    useState<VoiceRuntimeMetadata>(defaultVoiceMetadata);
  const [gemmaInputMode, setGemmaInputMode] = useState<GemmaInputMode>(
    defaultVoiceMetadata.gemma.defaultInputMode,
  );
  const [voicePath, dispatchVoicePath] = useReducer(
    voicePathReducer,
    initialVoicePathState(
      defaultVoiceMetadata.gemma.defaultInputMode,
      defaultVoiceMetadata.gemma.preambleEnabled,
    ),
  );
  const [hasSession, setHasSession] = useState(Boolean(props.sessionId));
  const [connected, setConnected] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [closing, setClosing] = useState(false);
  const [microphoneMuted, setMicrophoneMuted] = useState(false);
  const [playbackMuted, setPlaybackMuted] = useState(false);
  const [capturePhase, setCapturePhase] = useState<CapturePhase>("idle");
  const [statusDetail, setStatusDetail] = useState(
    "Start the microphone when you are ready.",
  );
  const [assistantDraft, setAssistantDraft] = useState("");
  const [microphoneLevel, setMicrophoneLevel] = useState(0);
  const [liveSignal, setLiveSignal] = useState<number[]>([]);
  const [queuedAudio, setQueuedAudio] = useState(0);
  const [localError, setLocalError] = useState<string | null>(null);
  const [startupProgress, setStartupProgress] =
    useState<VoiceStartupProgress | null>(() =>
      voiceStartupProgress(runtime),
    );
  const [turnDetails, setTurnDetails] = useState<
    Record<string, ConversationTurn>
  >({});
  const [transcriptEditor, setTranscriptEditor] =
    useState<TranscriptEditor | null>(null);

  const mountedRef = useRef(false);
  const socketRef = useRef<WebSocket | null>(null);
  const captureRef = useRef<CaptureResources | null>(null);
  const playbackRef = useRef<PlaybackResources | null>(null);
  const playbackCursorRef = useRef(0);
  const playbackFragmentsRef = useRef(
    new Map<string, PlaybackFragment>(),
  );
  const currentAudioRef = useRef<AudioDescriptor | null>(null);
  const pcmRemainderRef = useRef<PcmRemainder | null>(null);
  const activeEpochRef = useRef<number | null>(null);
  const completedEpochsRef = useRef(new Set<number>());
  const microphoneMutedRef = useRef(false);
  const echoCancellationConfirmedRef = useRef(false);
  const automaticBargeInRef = useRef(false);
  const responseActiveRef = useRef(false);
  const playbackMutedRef = useRef(false);
  const liveSignalActiveRef = useRef(false);
  const sessionRef = useRef<string | null>(props.sessionId);
  const connectTimerRef = useRef<number | null>(null);
  const refreshTimerRef = useRef<number | null>(null);
  const transportGenerationRef = useRef(0);
  const turnDetailsGenerationRef = useRef(0);
  const startupStartedAtRef = useRef(Date.now());

  const transcript = useMemo(
    () => props.historyMessages.filter((message) => message.role !== "system"),
    [props.historyMessages],
  );
  const displayTranscript = useMemo(
    () => enrichTranscript(transcript, turnDetails),
    [transcript, turnDetails],
  );
  const transcriptNodes = useMemo(
    () => groupTranscriptNodes(displayTranscript),
    [displayTranscript],
  );
  const microphoneUnavailable = microphoneUnavailableReason();
  const configured = runtime
    ? runtime.configured !== false && runtime.enabled !== false
    : false;
  const runtimeReady =
    runtime?.state === "ready" || startupProgress?.phase === "ready";
  const gemmaPreambleEnabled = voiceMetadata.gemma.preambleEnabled;
  const selectedPreset = presets[preset];
  const presenceStatus =
    connected && props.temporal?.thinking
      ? "Presence active · Maya is considering whether to continue"
      : connected && props.temporal?.state === "active"
        ? "Presence active · silence remains conversational space"
        : null;
  const pipeline = phaseLabel(capturePhase);
  const liveDetail =
    capturePhase === "responding" || capturePhase === "speaking"
      ? assistantDraft || statusDetail
      : statusDetail;
  const liveSignalBars = useMemo(
    () => paddedLiveSignal(liveSignal),
    [liveSignal],
  );
  const pathLanes = voicePathLanes(voicePath);
  const refreshTurnDetails = useCallback(async (sessionId: string) => {
    const generation = ++turnDetailsGenerationRef.current;
    try {
      const detail = await getSession(sessionId);
      if (
        !mountedRef.current ||
        generation !== turnDetailsGenerationRef.current ||
        sessionRef.current !== sessionId
      ) {
        return;
      }
      setTurnDetails(
        Object.fromEntries(detail.turns.map((turn) => [turn.id, turn])),
      );
    } catch {
      // Transcript metadata is an enhancement over the existing voice transcript.
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      shutdownTransport(true, false);
    };
  }, []);

  useEffect(() => {
    sessionRef.current = props.sessionId;
    setHasSession(Boolean(props.sessionId));
    if (!props.sessionId) {
      turnDetailsGenerationRef.current += 1;
      setTurnDetails({});
      setTranscriptEditor(null);
    }
  }, [props.sessionId]);

  useEffect(() => {
    if (!props.sessionId) return;
    void refreshTurnDetails(props.sessionId);
  }, [props.historyMessages, props.sessionId, refreshTurnDetails]);

  useEffect(() => {
    if (!connected && !connecting) setPreset(defaultPreset);
  }, [connected, connecting, defaultPreset]);

  useEffect(() => {
    setVoiceMetadata(defaultVoiceMetadata);
    if (
      !connected &&
      !connecting &&
      !defaultVoiceMetadata.gemma.inputModes.includes(gemmaInputMode)
    ) {
      setGemmaInputMode(defaultVoiceMetadata.gemma.defaultInputMode);
      dispatchVoicePath({
        type: "input_mode",
        inputMode: defaultVoiceMetadata.gemma.defaultInputMode,
      });
    }
  }, [connected, connecting, defaultVoiceMetadata, gemmaInputMode]);

  useEffect(() => {
    dispatchVoicePath({
      type: "gemma_runtime",
      enabled: gemmaPreambleEnabled,
    });
  }, [gemmaPreambleEnabled]);

  useEffect(() => {
    const next = voiceStartupProgress(runtime);
    if (next) setStartupProgress(next);
  }, [runtime]);

  useEffect(() => {
    if (!configured || runtimeReady || connected) return;
    let disposed = false;
    let timer: number | null = null;

    async function pollStartup() {
      const elapsedSeconds = Math.max(
        0,
        Math.round((Date.now() - startupStartedAtRef.current) / 1000),
      );
      try {
        const response = await fetch("/api/voice/status", {
          cache: "no-store",
        });
        const status = (await response.json()) as unknown;
        if (!disposed && isRecord(status)) {
          setVoiceMetadata(
            voiceRuntimeMetadata(status, {
              deepseekModel: props.status.cognition.fastPath.model,
            }),
          );
        }
        const progress = voiceStartupProgress(status);
        if (!disposed && progress) {
          setStartupProgress(progress);
        } else if (
          !disposed &&
          elapsedSeconds * 1000 >= VOICE_SUPERVISOR_REPORT_TIMEOUT_MS
        ) {
          const unavailable = unavailableVoiceStartupProgress(
            status,
            elapsedSeconds,
          );
          setStartupProgress(
            unavailable ?? waitingVoiceStartupProgress(elapsedSeconds),
          );
        } else if (!disposed) {
          setStartupProgress(waitingVoiceStartupProgress(elapsedSeconds));
        }
        if (
          !disposed &&
          response.ok &&
          isRecord(status) &&
          status.state === "ready"
        ) {
          void props.onChanged().catch(() => undefined);
          return;
        }
      } catch {
        // The supervisor may not have opened the gateway port yet.
      }
      if (!disposed) {
        timer = window.setTimeout(pollStartup, VOICE_READY_RETRY_MS);
      }
    }

    void pollStartup();
    return () => {
      disposed = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [configured, connected, props.onChanged, runtimeReady]);

  useEffect(() => {
    const timer = window.setInterval(tickPlayback, 80);
    return () => window.clearInterval(timer);
  }, []);

  async function start() {
    if (connecting || connected) return;
    const generation = transportGenerationRef.current + 1;
    transportGenerationRef.current = generation;
    setConnecting(true);
    setCapturePhase("connecting");
    setStatusDetail("Opening the local voice path…");
    clearLiveSignal();
    setLocalError(null);
    props.setError(null);

    try {
      if (microphoneUnavailable) throw new Error(microphoneUnavailable);
      await waitForVoiceReady(generation);
      if (
        !mountedRef.current ||
        transportGenerationRef.current !== generation
      ) {
        return;
      }
      ensurePlaybackContext();
      const nextSessionId = await props.ensureSession();
      if (
        !mountedRef.current ||
        transportGenerationRef.current !== generation
      ) {
        return;
      }
      sessionRef.current = nextSessionId;
      setHasSession(true);
      await startCapture();
      if (
        !mountedRef.current ||
        transportGenerationRef.current !== generation
      ) {
        releaseCapture();
        return;
      }
      openSocket(nextSessionId);
    } catch (caught) {
      const message = formatMicrophoneError(caught);
      releaseCapture();
      releasePlayback();
      activeEpochRef.current = null;
      currentAudioRef.current = null;
      pcmRemainderRef.current = null;
      responseActiveRef.current = false;
      completedEpochsRef.current.clear();
      setConnecting(false);
      setCapturePhase("error");
      setStatusDetail(message);
      clearLiveSignal();
      setLocalError(message);
      props.setError(message);
    }
  }

  async function waitForVoiceReady(generation: number) {
    const startedAt = Date.now();
    let supervisorReported = false;
    while (Date.now() < voiceReadyDeadlineMs(startedAt, supervisorReported)) {
      let observedProgress = false;
      if (
        !mountedRef.current ||
        transportGenerationRef.current !== generation
      ) {
        return;
      }
      try {
        const response = await fetch("/api/voice/status", {
          cache: "no-store",
        });
        const status = (await response.json()) as {
          state?: string;
          configured?: boolean;
          enabled?: boolean;
          sidecar?: unknown;
        };
        setVoiceMetadata(
          voiceRuntimeMetadata(status, {
            deepseekModel: props.status.cognition.fastPath.model,
          }),
        );
        const progress = voiceStartupProgress(status);
        if (progress) {
          observedProgress = true;
          supervisorReported = true;
          setStartupProgress(progress);
          setStatusDetail(
            `${progress.label} · ${formatStartupElapsed(
              progress.elapsedSeconds,
            )}`,
          );
        }
        if (
          response.ok &&
          status.state === "ready" &&
          status.configured !== false &&
          status.enabled !== false
        ) {
          return;
        }
        if (status.configured === false || status.enabled === false) {
          throw new Error("Local Qwen voice is disabled.");
        }
      } catch (caught) {
        if (
          caught instanceof Error &&
          caught.message === "Local Qwen voice is disabled."
        ) {
          throw caught;
        }
      }
      if (!observedProgress) {
        setStatusDetail("Qwen/Ryan is starting · waiting for local voice…");
      }
      await new Promise((resolve) =>
        window.setTimeout(resolve, VOICE_READY_RETRY_MS),
      );
    }
    throw new Error(
      "Qwen/Ryan did not finish starting. Check the Maya voice-sidecar logs.",
    );
  }

  async function pause() {
    shutdownTransport(true, true);
    queueConversationRefresh();
  }

  async function finish() {
    if (closing) return;
    setClosing(true);
    setLocalError(null);
    props.setError(null);
    try {
      shutdownTransport(true, true);
      await props.closeSession();
      sessionRef.current = null;
      setHasSession(false);
    } catch (caught) {
      const message = String(caught);
      setLocalError(message);
      props.setError(message);
    } finally {
      setClosing(false);
    }
  }

  function openSocket(nextSessionId: string) {
    let socket: WebSocket;
    try {
      socket = new WebSocket(localVoiceSocketUrl());
    } catch (caught) {
      throw new Error(`Local voice socket could not open: ${String(caught)}`);
    }

    socket.binaryType = "arraybuffer";
    socketRef.current = socket;
    clearConnectTimer();
    connectTimerRef.current = window.setTimeout(() => {
      if (socketRef.current !== socket) return;
      const message =
        "The local voice service did not answer. Confirm Maya's voice runtime is running.";
      setLocalError(message);
      props.setError(message);
      shutdownTransport(false, true);
      setCapturePhase("error");
      setStatusDetail(message);
    }, CONNECT_TIMEOUT_MS);

    socket.onopen = () => {
      if (socketRef.current !== socket) {
        socket.close(1000, "superseded");
        return;
      }
      socket.send(
        JSON.stringify({
          type: "session.start",
          sessionId: nextSessionId,
          preset,
          gemmaInputMode,
          echoCancellationConfirmed:
            echoCancellationConfirmedRef.current,
          inputFormat: {
            encoding: "pcm_s16le",
            sampleRate: INPUT_SAMPLE_RATE,
            channels: 1,
            frameSamples: INPUT_FRAME_SAMPLES,
          },
        }),
      );
    };

    socket.onmessage = (message) => {
      if (socketRef.current !== socket) return;
      if (message.data instanceof ArrayBuffer) {
        handleAudioBytes(message.data);
        return;
      }
      if (message.data instanceof Blob) {
        void message.data.arrayBuffer().then((buffer) => {
          if (socketRef.current === socket) handleAudioBytes(buffer);
        });
        return;
      }
      if (typeof message.data !== "string") return;
      try {
        const parsed = JSON.parse(message.data) as unknown;
        if (isRecord(parsed)) handleServerEvent(flattenEvent(parsed));
      } catch {
        setLocalError("The local voice service sent an unreadable control event.");
      }
    };

    socket.onerror = () => {
      if (socketRef.current !== socket) return;
      setLocalError(
        "The local voice connection failed. Check the Maya runtime and try again.",
      );
    };

    socket.onclose = (event) => {
      if (socketRef.current !== socket) return;
      socketRef.current = null;
      clearConnectTimer();
      releaseCapture();
      releasePlayback();
      activeEpochRef.current = null;
      currentAudioRef.current = null;
      pcmRemainderRef.current = null;
      responseActiveRef.current = false;
      completedEpochsRef.current.clear();
      setConnecting(false);
      setConnected(false);
      setMicrophoneLevel(0);
      clearLiveSignal();
      props.onConnectionChanged(false);
      if (event.code === 1000) {
        setCapturePhase("idle");
        setStatusDetail("Voice paused. The conversation remains resumable.");
        return;
      }
      const reason = event.reason
        ? ` (${event.reason})`
        : "";
      const detail = `Local voice disconnected${reason}.`;
      setCapturePhase("error");
      setStatusDetail(detail);
      setLocalError(detail);
    };
  }

  async function startCapture() {
    releaseCapture();
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: false,
      },
    });
    const microphoneTrack = stream.getAudioTracks()[0];
    echoCancellationConfirmedRef.current =
      microphoneTrack?.getSettings().echoCancellation === true;
    const context = new AudioContext({ latencyHint: "interactive" });
    let source: MediaStreamAudioSourceNode | null = null;
    let worklet: AudioWorkletNode | null = null;
    let sink: GainNode | null = null;
    const moduleUrl = URL.createObjectURL(
      new Blob([CAPTURE_WORKLET_SOURCE], { type: "text/javascript" }),
    );

    try {
      await context.audioWorklet.addModule(moduleUrl);
      source = context.createMediaStreamSource(stream);
      worklet = new AudioWorkletNode(context, "maya-pcm-capture", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
      });
      sink = context.createGain();
      sink.gain.value = 0;
      source.connect(worklet);
      worklet.connect(sink);
      sink.connect(context.destination);
      worklet.port.onmessage = (message: MessageEvent<unknown>) => {
        if (message.data instanceof ArrayBuffer) {
          const socket = socketRef.current;
          if (
            socket?.readyState === WebSocket.OPEN &&
            socket.bufferedAmount < MAX_SOCKET_BUFFER_BYTES
          ) {
            const unprotectedPlaybackActive =
              !automaticBargeInRef.current &&
              responseActiveRef.current;
            socket.send(
              microphoneMutedRef.current || unprotectedPlaybackActive
                ? SILENCE_FRAME
                : message.data,
            );
          }
          return;
        }
        if (
          isRecord(message.data) &&
          message.data.type === "level" &&
          typeof message.data.value === "number" &&
          !microphoneMutedRef.current &&
          !(
            !automaticBargeInRef.current &&
            responseActiveRef.current
          ) &&
          mountedRef.current
        ) {
          const level = Math.min(1, Math.max(0, message.data.value * 3.25));
          setMicrophoneLevel(level);
          if (liveSignalActiveRef.current) {
            setLiveSignal((current) =>
              appendLiveSignalSample(current, level),
            );
          }
        }
      };
      await context.resume();
      captureRef.current = { stream, context, source, worklet, sink };
    } catch (caught) {
      captureRef.current = null;
      source?.disconnect();
      worklet?.disconnect();
      sink?.disconnect();
      stream.getTracks().forEach((track) => track.stop());
      void context.close();
      throw caught;
    } finally {
      URL.revokeObjectURL(moduleUrl);
    }
  }

  function releaseCapture() {
    const capture = captureRef.current;
    captureRef.current = null;
    echoCancellationConfirmedRef.current = false;
    automaticBargeInRef.current = false;
    if (!capture) return;
    capture.worklet.port.onmessage = null;
    capture.source.disconnect();
    capture.worklet.disconnect();
    capture.sink.disconnect();
    capture.stream.getTracks().forEach((track) => track.stop());
    void capture.context.close().catch(() => undefined);
  }

  function ensurePlaybackContext(): PlaybackResources {
    const existing = playbackRef.current;
    if (existing && existing.context.state !== "closed") {
      if (
        existing.context.state === "suspended" &&
        !playbackMutedRef.current
      ) {
        void existing.context.resume();
      }
      return existing;
    }
    const context = new AudioContext({ latencyHint: "interactive" });
    const gain = context.createGain();
    gain.gain.value = playbackMutedRef.current ? 0 : 1;
    gain.connect(context.destination);
    const playback = { context, gain };
    playbackRef.current = playback;
    playbackCursorRef.current = context.currentTime;
    if (playbackMutedRef.current) {
      void context.suspend();
    } else {
      void context.resume();
    }
    return playback;
  }

  function releasePlayback() {
    flushPlayback(undefined, true);
    const playback = playbackRef.current;
    playbackRef.current = null;
    playbackCursorRef.current = 0;
    if (!playback) return;
    playback.gain.disconnect();
    void playback.context.close().catch(() => undefined);
  }

  function handleAudioBytes(bytes: ArrayBuffer) {
    const descriptor = currentAudioRef.current;
    if (
      !descriptor ||
      descriptor.epoch !== activeEpochRef.current ||
      bytes.byteLength === 0
    ) {
      return;
    }
    const incoming = new Uint8Array(bytes);
    const remainder = pcmRemainderRef.current;
    let payload = incoming;
    if (
      remainder &&
      remainder.epoch === descriptor.epoch &&
      remainder.fragmentId === descriptor.fragmentId
    ) {
      payload = new Uint8Array(incoming.length + 1);
      payload[0] = remainder.byte;
      payload.set(incoming, 1);
    }
    const evenLength = payload.byteLength - (payload.byteLength % 2);
    pcmRemainderRef.current =
      payload.byteLength % 2 === 1
        ? {
            epoch: descriptor.epoch,
            fragmentId: descriptor.fragmentId,
            byte: payload[payload.byteLength - 1],
          }
        : null;
    if (evenLength === 0) return;
    const sampleCount = evenLength / 2;
    const view = new DataView(
      payload.buffer,
      payload.byteOffset,
      evenLength,
    );
    if (sampleCount === 0) return;

    const playback = ensurePlaybackContext();
    const audioBuffer = playback.context.createBuffer(
      1,
      sampleCount,
      descriptor.sampleRate,
    );
    const channel = audioBuffer.getChannelData(0);
    for (let index = 0; index < sampleCount; index += 1) {
      const sample = view.getInt16(index * 2, true);
      channel[index] = sample / (sample < 0 ? 32768 : 32767);
    }

    const source = playback.context.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(playback.gain);
    const startAt = Math.max(
      playback.context.currentTime + 0.025,
      playbackCursorRef.current,
    );
    playbackCursorRef.current =
      startAt + sampleCount / descriptor.sampleRate;

    const key = fragmentKey(descriptor.epoch, descriptor.fragmentId);
    let fragment = playbackFragmentsRef.current.get(key);
    if (!fragment) {
      fragment = {
        ...descriptor,
        segments: [],
        sources: new Set(),
        totalSamples: 0,
        acknowledgedSamples: 0,
        finalAcknowledgementSent: false,
        serverDone: false,
      };
      playbackFragmentsRef.current.set(key, fragment);
    }
    fragment.segments.push({
      startAt,
      sampleRate: descriptor.sampleRate,
      samples: sampleCount,
    });
    fragment.totalSamples += sampleCount;
    fragment.finalAcknowledgementSent = false;
    fragment.sources.add(source);
    source.onended = () => {
      source.disconnect();
      const current = playbackFragmentsRef.current.get(key);
      if (!current) return;
      current.sources.delete(source);
      acknowledgePlayback(current, false);
      if (
        current.serverDone &&
        current.sources.size === 0 &&
        current.acknowledgedSamples >= current.totalSamples
      ) {
        acknowledgePlayback(current, true);
        playbackFragmentsRef.current.delete(key);
      }
      syncPlaybackState();
      settleCompletedEpoch(current.epoch);
    };

    source.start(startAt);
    setCapturePhase("speaking");
    setStatusDetail(
      descriptor.text
        ? "Playing Maya's local voice"
        : "Playing local speech",
    );
    syncPlaybackState();
  }

  function tickPlayback() {
    for (const [key, fragment] of playbackFragmentsRef.current) {
      acknowledgePlayback(fragment, false);
      if (
        fragment.serverDone &&
        fragment.sources.size === 0 &&
        fragment.acknowledgedSamples >= fragment.totalSamples
      ) {
        acknowledgePlayback(fragment, true);
        playbackFragmentsRef.current.delete(key);
      }
    }
    syncPlaybackState();
    const epoch = activeEpochRef.current;
    if (epoch !== null) settleCompletedEpoch(epoch);
  }

  function acknowledgePlayback(
    fragment: PlaybackFragment,
    force: boolean,
  ) {
    const playedSamples = playedSamplesForFragment(fragment);
    if (
      playedSamples <= fragment.acknowledgedSamples &&
      !(force && !fragment.finalAcknowledgementSent)
    ) {
      return;
    }
    sendJson({
      type: "playback.ack",
      epoch: fragment.epoch,
      fragmentId: fragment.fragmentId,
      playedSamples,
    });
    fragment.acknowledgedSamples = Math.max(
      fragment.acknowledgedSamples,
      playedSamples,
    );
    if (force) fragment.finalAcknowledgementSent = true;
  }

  function playedSamplesForFragment(fragment: PlaybackFragment) {
    const playback = playbackRef.current;
    const now = playback ? audibleContextTime(playback.context) : 0;
    return fragment.segments.reduce((total, segment) => {
      const elapsed = Math.max(0, now - segment.startAt);
      const played = Math.min(
        segment.samples,
        Math.floor(elapsed * segment.sampleRate),
      );
      return total + played;
    }, 0);
  }

  function dropPreamblePlayback(
    fragmentId: string | undefined,
    onlyUnstarted: boolean,
  ) {
    let droppedAny = false;
    for (const [key, fragment] of playbackFragmentsRef.current) {
      if (
        fragment.authorityRole !== "non_authoritative_preamble" ||
        (fragmentId && fragment.fragmentId !== fragmentId)
      ) {
        continue;
      }
      const playedSamples = playedSamplesForFragment(fragment);
      if (onlyUnstarted && playedSamples > 0) continue;
      sendJson({
        type: "playback.ack",
        epoch: fragment.epoch,
        fragmentId: fragment.fragmentId,
        playedSamples,
        dropped: true,
      });
      for (const source of fragment.sources) {
        source.onended = null;
        try {
          source.stop();
        } catch {
          // The source already stopped between the sample-clock check and here.
        }
        source.disconnect();
      }
      playbackFragmentsRef.current.delete(key);
      droppedAny = true;
    }
    const current = currentAudioRef.current;
    if (
      current?.authorityRole === "non_authoritative_preamble" &&
      (!fragmentId || current.fragmentId === fragmentId)
    ) {
      currentAudioRef.current = null;
      pcmRemainderRef.current = null;
    }
    if (droppedAny) {
      const playback = playbackRef.current;
      playbackCursorRef.current = playback?.context.currentTime ?? 0;
      syncPlaybackState();
    }
  }

  function flushPlayback(epoch?: number, acknowledge = true) {
    for (const [key, fragment] of playbackFragmentsRef.current) {
      if (epoch !== undefined && fragment.epoch !== epoch) continue;
      if (acknowledge) acknowledgePlayback(fragment, true);
      for (const source of fragment.sources) {
        source.onended = null;
        try {
          source.stop();
        } catch {
          // The source already stopped between the sample-clock check and here.
        }
        source.disconnect();
      }
      playbackFragmentsRef.current.delete(key);
    }
    if (
      currentAudioRef.current &&
      (epoch === undefined || currentAudioRef.current.epoch === epoch)
    ) {
      currentAudioRef.current = null;
    }
    if (
      pcmRemainderRef.current &&
      (epoch === undefined || pcmRemainderRef.current.epoch === epoch)
    ) {
      pcmRemainderRef.current = null;
    }
    const playback = playbackRef.current;
    playbackCursorRef.current = playback?.context.currentTime ?? 0;
    syncPlaybackState();
  }

  function syncPlaybackState() {
    if (!mountedRef.current) return;
    let sources = 0;
    for (const fragment of playbackFragmentsRef.current.values()) {
      sources += fragment.sources.size;
    }
    setQueuedAudio(sources);
  }

  function settleCompletedEpoch(epoch: number) {
    if (!completedEpochsRef.current.has(epoch)) return;
    const pending = [...playbackFragmentsRef.current.values()].some(
      (fragment) => fragment.epoch === epoch,
    );
    if (pending) return;
    completedEpochsRef.current.delete(epoch);
    responseActiveRef.current = false;
    if (!mountedRef.current) return;
    setCapturePhase("listening");
    setStatusDetail("Microphone open · waiting for speech");
    setAssistantDraft("");
    clearLiveSignal();
  }

  function handleServerEvent(event: ServerEvent) {
    const kind = eventKind(event);
    if (!kind) return;
    dispatchVoicePath({ type: "server_event", event });
    if (hasVoiceRuntimeMetadata(event)) {
      setVoiceMetadata((current) =>
        voiceRuntimeMetadata(event, {
          gemmaModel: current.gemma.model,
          deepseekModel: current.authoritativeAuthor.model,
        }),
      );
    }

    if (kindIs(kind, "session.ready", "ready", "session.open")) {
      const acceptedMode = normalizeGemmaInputMode(
        stringField(event, "gemmaInputMode", "gemma_input_mode"),
        gemmaInputMode,
      );
      if (acceptedMode !== gemmaInputMode) {
        setGemmaInputMode(acceptedMode);
        dispatchVoicePath({ type: "input_mode", inputMode: acceptedMode });
      }
      clearConnectTimer();
      setConnecting(false);
      setConnected(true);
      setCapturePhase("listening");
      clearLiveSignal();
      const automaticBargeIn = event.automaticBargeIn !== false;
      automaticBargeInRef.current = automaticBargeIn;
      setStatusDetail(
        eventText(event) ||
          (automaticBargeIn
            ? "Microphone open · waiting for speech"
            : "Microphone open · use Stop before speaking over playback"),
      );
      props.onConnectionChanged(true);
      return;
    }

    if (kindIs(kind, "input.capabilities", "session.capabilities")) {
      const automaticBargeIn = event.automaticBargeIn === true;
      automaticBargeInRef.current = automaticBargeIn;
      if (!automaticBargeIn && !responseActiveRef.current) {
        setStatusDetail(
          "Microphone open · use Stop before speaking over playback",
        );
      }
      return;
    }

    if (kindIs(kind, "session.status", "status", "voice.status")) {
      const detail =
        eventText(event) ||
        stringField(event, "status", "state", "phase");
      if (detail) {
        setStatusDetail(detail);
        const nextPhase = phaseFromStatus(detail);
        if (nextPhase) {
          setCapturePhase(nextPhase);
          if (nextPhase !== "hearing") clearLiveSignal();
        }
      }
      return;
    }

    if (
      kindIs(
        kind,
        "speech.start",
        "speech.started",
        "input.speech.start",
        "input.speech.started",
        "user.speech.start",
      )
    ) {
      beginLiveSignal();
      setCapturePhase("hearing");
      setStatusDetail("Speech detected");
      return;
    }

    if (isSpeechInterruptKind(kind)) {
      interruptForBargeIn();
      return;
    }

    if (kindIs(kind, "assistant.preamble.handoff")) {
      dropPreamblePlayback(undefined, false);
      setStatusDetail("DeepSeek answer ready · taking over");
      return;
    }

    if (kindIs(kind, "assistant.preamble.abort.fragment")) {
      dropPreamblePlayback(
        stringField(event, "fragmentId", "fragment_id"),
        false,
      );
      return;
    }

    if (
      kindIs(
        kind,
        "transcript.reset",
        "user.transcript.reset",
        "input.transcript.reset",
      )
    ) {
      setCapturePhase("hearing");
      return;
    }

    if (
      kindIs(
        kind,
        "speech.end",
        "speech.ended",
        "input.speech.end",
        "input.speech.ended",
        "user.speech.end",
      )
    ) {
      clearLiveSignal();
      setCapturePhase("finalizing");
      setStatusDetail("Finalizing your turn…");
      return;
    }

    if (kindIs(kind, "assistant.bridge.requested")) {
      const operationId = stringField(event, "operationId");
      const basisWords = numberField(event, "basisWords");
      setStatusDetail(
        `Stable prefix sent while you are still speaking${
          basisWords ? ` · ${basisWords} words` : ""
        }${
          operationId ? ` · ${operationId.slice(-8)}` : ""
        }`,
      );
      return;
    }

    if (kindIs(kind, "assistant.bridge.prepared")) {
      setStatusDetail("Gemma opening accepted · preparing local audio");
      return;
    }

    if (kindIs(kind, "assistant.bridge.audio_ready")) {
      setStatusDetail("Gemma opening audio buffered · waiting for endpoint");
      return;
    }

    if (kindIs(kind, "assistant.bridge.committed")) {
      setStatusDetail("Validated Gemma opening committed to playback");
      return;
    }

    if (kindIs(kind, "assistant.bridge.discarded", "assistant.bridge.dropped")) {
      const reason =
        stringField(event, "reason", "code") || "unspecified rejection";
      const operationId = stringField(event, "operationId");
      setStatusDetail(
        `Opening rejected · ${bridgeReasonLabel(reason)}${
          operationId ? ` · ${operationId.slice(-8)}` : ""
        }`,
      );
      return;
    }

    if (
      kindIs(
        kind,
        "transcript.stable",
        "user.transcript.stable",
        "input.transcript.stable",
      )
    ) {
      setCapturePhase("hearing");
      return;
    }

    if (
      kindIs(
        kind,
        "transcript.delta",
        "user.transcript.delta",
        "input.transcript.delta",
      )
    ) {
      setCapturePhase("hearing");
      return;
    }

    if (
      kindIs(
        kind,
        "transcript.no.speech",
        "input.transcript.no.speech",
        "user.transcript.no.speech",
      )
    ) {
      responseActiveRef.current = false;
      clearLiveSignal();
      setCapturePhase("listening");
      setStatusDetail("No speech detected · microphone still open");
      setLocalError(null);
      props.setError(null);
      return;
    }

    if (
      kindIs(
        kind,
        "transcript.final",
        "user.transcript.final",
        "input.transcript.final",
        "transcript.completed",
      )
    ) {
      responseActiveRef.current = true;
      clearLiveSignal();
      setCapturePhase("finalizing");
      setStatusDetail(
        automaticBargeInRef.current
          ? "Turn accepted · preparing Maya's response"
          : "Turn accepted · use Stop before speaking over Maya",
      );
      queueConversationRefresh();
      return;
    }

    if (
      kind.startsWith("transcript.") ||
      kind.startsWith("user.transcript.")
    ) {
      queueConversationRefresh();
      const sessionId = sessionRef.current;
      if (sessionId) void refreshTurnDetails(sessionId);
      return;
    }

    if (
      kindIs(
        kind,
        "assistant.answer.requested",
        "assistant.answer.started",
        "deepseek.requested",
        "deepseek.started",
        "assistant.response.start",
        "response.start",
        "response.started",
      )
    ) {
      responseActiveRef.current = true;
      const epoch = numberField(
        event,
        "epoch",
        "responseEpoch",
        "response_epoch",
      );
      const activeEpoch = activeEpochRef.current;
      if (epoch !== undefined) {
        if (activeEpoch !== null && epoch < activeEpoch) return;
        if (activeEpoch !== null && epoch !== activeEpoch) {
          flushPlayback(activeEpoch, true);
          completedEpochsRef.current.delete(activeEpoch);
        }
        activeEpochRef.current = epoch;
      }
      setAssistantDraft("");
      clearLiveSignal();
      setCapturePhase("responding");
      setStatusDetail(
        automaticBargeInRef.current
          ? "Maya is responding…"
          : "Maya is responding · use Stop before speaking",
      );
      return;
    }

    if (
      kindIs(
        kind,
        "assistant.answer.first.text",
        "assistant.answer.first.token",
        "assistant.answer.clause.ready",
        "deepseek.first.text",
        "deepseek.first.token",
        "deepseek.clause.ready",
        "assistant.text.delta",
        "assistant.delta",
        "response.text.delta",
        "response.delta",
      )
    ) {
      responseActiveRef.current = true;
      const delta = eventText(event);
      if (delta) setAssistantDraft((current) => mergeText(current, delta));
      setCapturePhase("responding");
      setStatusDetail(
        automaticBargeInRef.current
          ? "Maya is responding…"
          : "Maya is responding · use Stop before speaking",
      );
      return;
    }

    if (
      kindIs(
        kind,
        "assistant.text.final",
        "assistant.final",
        "response.text.final",
      )
    ) {
      responseActiveRef.current = true;
      const finalText = eventText(event);
      if (finalText) setAssistantDraft(finalText);
      setCapturePhase("responding");
      setStatusDetail(
        automaticBargeInRef.current
          ? "Response ready · preparing local speech"
          : "Response ready · use Stop before speaking",
      );
      queueConversationRefresh();
      return;
    }

    if (
      kindIs(
        kind,
        "audio.start",
        "audio.started",
        "response.audio.start",
        "response.audio.started",
      )
    ) {
      beginAudioFragment(event);
      return;
    }

    if (
      kindIs(
        kind,
        "audio.done",
        "audio.end",
        "audio.ended",
        "response.audio.done",
      )
    ) {
      finishAudioFragment(event);
      return;
    }

    if (
      kindIs(
        kind,
        "response.cancelled",
        "response.canceled",
        "response.superseded",
      )
    ) {
      responseActiveRef.current = false;
      const epoch = numberField(event, "epoch") ?? activeEpochRef.current;
      if (epoch !== null) {
        flushPlayback(epoch, true);
        completedEpochsRef.current.delete(epoch);
      }
      const nextEpoch = numberField(event, "nextEpoch", "next_epoch");
      if (
        nextEpoch !== undefined &&
        (activeEpochRef.current === null ||
          nextEpoch > activeEpochRef.current)
      ) {
        activeEpochRef.current = nextEpoch;
      }
      setCapturePhase("listening");
      setStatusDetail("Response stopped · listening");
      setAssistantDraft("");
      clearLiveSignal();
      queueConversationRefresh();
      return;
    }

    if (
      kindIs(
        kind,
        "response.completed",
        "response.complete",
        "assistant.completed",
      )
    ) {
      const epoch = numberField(event, "epoch") ?? activeEpochRef.current;
      if (epoch !== null) {
        completedEpochsRef.current.add(epoch);
        if (currentAudioRef.current?.epoch === epoch) {
          currentAudioRef.current = null;
        }
        if (pcmRemainderRef.current?.epoch === epoch) {
          pcmRemainderRef.current = null;
        }
        for (const fragment of playbackFragmentsRef.current.values()) {
          if (fragment.epoch === epoch) fragment.serverDone = true;
        }
        settleCompletedEpoch(epoch);
      } else {
        responseActiveRef.current = false;
        setCapturePhase("listening");
      }
      clearLiveSignal();
      queueConversationRefresh();
      return;
    }

    if (
      kindIs(
        kind,
        "error",
        "session.error",
        "response.error",
        "assistant.answer.failed",
        "assistant.answer.audio.failed",
        "assistant.answer.qwen.failed",
      )
    ) {
      const code = stringField(event, "code");
      const message =
        eventText(event) ||
        stringField(event, "error", "reason", "code") ||
        "The local voice runtime reported an error.";
      if (isRecoverableTranscriptCaptureError(code)) {
        responseActiveRef.current = false;
        setCapturePhase("listening");
        setStatusDetail(
          code === "input.empty_transcript"
            ? "No speech captured · microphone still open"
            : `${message} · microphone still open`,
        );
        clearLiveSignal();
        setLocalError(null);
        props.setError(null);
        return;
      }
      const failedEpoch =
        numberField(event, "epoch", "responseEpoch", "response_epoch") ??
        activeEpochRef.current;
      if (failedEpoch !== null) {
        flushPlayback(failedEpoch, true);
        completedEpochsRef.current.delete(failedEpoch);
      }
      responseActiveRef.current = false;
      setCapturePhase("error");
      setStatusDetail(message);
      clearLiveSignal();
      setLocalError(message);
      props.setError(message);
    }
  }

  function beginAudioFragment(event: ServerEvent) {
    responseActiveRef.current = true;
    const epoch =
      numberField(event, "epoch", "responseEpoch", "response_epoch") ??
      activeEpochRef.current ??
      0;
    const activeEpoch = activeEpochRef.current;
    if (activeEpoch !== null && epoch < activeEpoch) {
      currentAudioRef.current = {
        epoch,
        fragmentId:
          stringField(event, "fragmentId", "fragment_id", "id") ||
          `stale-${epoch}`,
        sampleRate: eventSampleRate(event),
        text: eventText(event),
        authorityRole: eventAuthorityRole(event),
      };
      pcmRemainderRef.current = null;
      return;
    }
    if (activeEpoch !== null && epoch !== activeEpoch) {
      flushPlayback(activeEpoch, true);
      completedEpochsRef.current.delete(activeEpoch);
    }
    activeEpochRef.current = epoch;
    const descriptor: AudioDescriptor = {
      epoch,
      fragmentId:
        stringField(event, "fragmentId", "fragment_id", "id") ||
        `fragment-${epoch}-${Date.now()}`,
      sampleRate: eventSampleRate(event),
      text: eventText(event),
      authorityRole: eventAuthorityRole(event),
    };
    currentAudioRef.current = descriptor;
    pcmRemainderRef.current = null;
    clearLiveSignal();
    setCapturePhase("speaking");
    setStatusDetail(
      automaticBargeInRef.current
        ? "Receiving local speech…"
        : "Maya is speaking · use Stop before speaking",
    );
  }

  function finishAudioFragment(event: ServerEvent) {
    const current = currentAudioRef.current;
    const epoch =
      numberField(event, "epoch", "responseEpoch", "response_epoch") ??
      current?.epoch ??
      activeEpochRef.current;
    const fragmentId =
      stringField(event, "fragmentId", "fragment_id", "id") ||
      current?.fragmentId;
    if (epoch === null || !fragmentId) return;
    const fragment = playbackFragmentsRef.current.get(
      fragmentKey(epoch, fragmentId),
    );
    if (fragment) {
      fragment.serverDone = true;
      acknowledgePlayback(fragment, false);
      if (
        fragment.sources.size === 0 &&
        fragment.acknowledgedSamples >= fragment.totalSamples
      ) {
        acknowledgePlayback(fragment, true);
        playbackFragmentsRef.current.delete(
          fragmentKey(epoch, fragmentId),
        );
      }
    }
    if (
      current &&
      current.epoch === epoch &&
      current.fragmentId === fragmentId
    ) {
      currentAudioRef.current = null;
    }
    if (
      pcmRemainderRef.current?.epoch === epoch &&
      pcmRemainderRef.current.fragmentId === fragmentId
    ) {
      pcmRemainderRef.current = null;
    }
    syncPlaybackState();
    settleCompletedEpoch(epoch);
  }

  function interruptForBargeIn() {
    const epoch = activeEpochRef.current;
    if (epoch === null) return;
    const hasPlayback = [...playbackFragmentsRef.current.values()].some(
      (fragment) => fragment.epoch === epoch,
    );
    if (!hasPlayback && currentAudioRef.current?.epoch !== epoch) return;
    flushPlayback(epoch, true);
    completedEpochsRef.current.delete(epoch);
    setAssistantDraft("");
  }

  function beginLiveSignal() {
    liveSignalActiveRef.current = true;
    if (mountedRef.current) setLiveSignal([]);
  }

  function clearLiveSignal(updateState = true) {
    liveSignalActiveRef.current = false;
    if (updateState && mountedRef.current) setLiveSignal([]);
  }

  function cancelActiveResponse() {
    const epoch = activeEpochRef.current;
    sendJson(
      epoch === null
        ? { type: "response.cancel" }
        : { type: "response.cancel", epoch },
    );
    flushPlayback(epoch ?? undefined, true);
    responseActiveRef.current = false;
    setCapturePhase("listening");
    setStatusDetail("Response stopped · listening");
    setAssistantDraft("");
    clearLiveSignal();
  }

  function toggleMicrophone() {
    const next = !microphoneMutedRef.current;
    microphoneMutedRef.current = next;
    setMicrophoneMuted(next);
    if (next) {
      setMicrophoneLevel(0);
      clearLiveSignal();
    }
    setStatusDetail(
      next ? "Microphone muted" : "Microphone open · waiting for speech",
    );
  }

  function togglePlayback() {
    const next = !playbackMutedRef.current;
    playbackMutedRef.current = next;
    setPlaybackMuted(next);
    const playback = playbackRef.current;
    if (playback) {
      playback.gain.gain.setValueAtTime(
        next ? 0 : 1,
        playback.context.currentTime,
      );
      if (next) {
        void playback.context.suspend().catch(() => undefined);
      } else {
        void playback.context.resume().catch(() => undefined);
      }
    }
  }

  function sendJson(payload: Record<string, unknown>) {
    const socket = socketRef.current;
    if (socket?.readyState !== WebSocket.OPEN) return;
    socket.send(JSON.stringify(payload));
  }

  function shutdownTransport(sendStop: boolean, updateState: boolean) {
    transportGenerationRef.current += 1;
    clearConnectTimer();
    if (refreshTimerRef.current !== null) {
      window.clearTimeout(refreshTimerRef.current);
      refreshTimerRef.current = null;
    }
    flushPlayback(undefined, true);
    if (sendStop) sendJson({ type: "session.stop" });
    const socket = socketRef.current;
    socketRef.current = null;
    if (socket && socket.readyState < WebSocket.CLOSING) {
      socket.close(1000, "voice paused");
    }
    releaseCapture();
    releasePlayback();
    activeEpochRef.current = null;
    currentAudioRef.current = null;
    pcmRemainderRef.current = null;
    responseActiveRef.current = false;
    completedEpochsRef.current.clear();
    clearLiveSignal(updateState);
    props.onConnectionChanged(false);
    if (!updateState || !mountedRef.current) return;
    setConnected(false);
    setConnecting(false);
    setCapturePhase("idle");
    setStatusDetail("Voice paused. The conversation remains resumable.");
    setAssistantDraft("");
    setMicrophoneLevel(0);
    setQueuedAudio(0);
  }

  function clearConnectTimer() {
    if (connectTimerRef.current === null) return;
    window.clearTimeout(connectTimerRef.current);
    connectTimerRef.current = null;
  }

  function queueConversationRefresh() {
    if (refreshTimerRef.current !== null) return;
    refreshTimerRef.current = window.setTimeout(() => {
      refreshTimerRef.current = null;
      void props.onChanged().catch((caught) => {
        if (!mountedRef.current) return;
        const message = String(caught);
        setLocalError(message);
        props.setError(message);
      });
    }, 120);
  }

  function beginTranscriptEdit(message: DisplayMessage) {
    const revisionId = message.transcription?.activeRevisionId;
    if (
      message.role !== "user" ||
      !message.turnId ||
      !message.transcription?.editable ||
      !revisionId
    ) {
      return;
    }
    setTranscriptEditor({
      turnId: message.turnId,
      draft: message.content,
      baseline: message.content,
      baseRevisionId: revisionId,
      saving: false,
      error: null,
      conflict: null,
    });
  }

  async function saveTranscriptEdit() {
    const editor = transcriptEditor;
    const sessionId = sessionRef.current;
    if (!editor || !sessionId || editor.saving || editor.conflict) return;
    const content = editor.draft.trim();
    if (!content) {
      setTranscriptEditor({
        ...editor,
        error: "A transcript cannot be empty.",
      });
      return;
    }
    if (content === editor.baseline.trim()) {
      setTranscriptEditor(null);
      return;
    }
    setTranscriptEditor({ ...editor, saving: true, error: null });
    try {
      const turn = await updateTurnTranscript(
        sessionId,
        editor.turnId,
        content,
        editor.baseRevisionId,
      );
      if (!mountedRef.current || sessionRef.current !== sessionId) return;
      setTurnDetails((current) => ({ ...current, [turn.id]: turn }));
      setTranscriptEditor(null);
      void props.onChanged().catch((caught) => {
        if (!mountedRef.current || sessionRef.current !== sessionId) return;
        const message = String(caught);
        setLocalError(message);
        props.setError(message);
      });
      await refreshTurnDetails(sessionId);
    } catch (caught) {
      if (!mountedRef.current || sessionRef.current !== sessionId) return;
      if (caught instanceof TranscriptRevisionConflictError) {
        let currentTurn = caught.currentTurn;
        if (!currentTurn) {
          try {
            const detail = await getSession(sessionId);
            currentTurn =
              detail.turns.find((turn) => turn.id === editor.turnId) ?? null;
            const refreshedTurn = currentTurn;
            if (refreshedTurn) {
              setTurnDetails((current) => ({
                ...current,
                [refreshedTurn.id]: refreshedTurn,
              }));
            }
          } catch {
            // The inline error below preserves the draft if refresh also failed.
          }
        }
        const revisionId = currentTurn?.transcription?.activeRevisionId;
        const conflictingTurn = currentTurn;
        if (conflictingTurn && revisionId) {
          setTranscriptEditor((current) =>
            current?.turnId === editor.turnId
              ? {
                  ...current,
                  saving: false,
                  error: null,
                  conflict: {
                    content: conflictingTurn.content,
                    revisionId,
                  },
                }
              : current,
          );
        } else {
          setTranscriptEditor((current) =>
            current?.turnId === editor.turnId
              ? {
                  ...current,
                  saving: false,
                  error:
                    "The transcript changed. Your draft is still here; refresh before saving again.",
                }
              : current,
          );
        }
        return;
      }
      setTranscriptEditor((current) =>
        current?.turnId === editor.turnId
          ? {
              ...current,
              saving: false,
              error:
                caught instanceof Error
                  ? caught.message
                  : "The transcript could not be updated.",
            }
          : current,
      );
    }
  }

  function resolveTranscriptConflict(useDraft: boolean) {
    setTranscriptEditor((current) => {
      if (!current?.conflict) return current;
      const latest = current.conflict;
      return {
        ...current,
        draft: useDraft ? current.draft : latest.content,
        baseline: latest.content,
        baseRevisionId: latest.revisionId,
        error: null,
        conflict: null,
      };
    });
  }

  function renderTranscriptMessage(
    message: DisplayMessage,
    index: number,
    linked: boolean,
  ) {
    const user = message.role === "user";
    const editing =
      user &&
      Boolean(message.turnId) &&
      transcriptEditor?.turnId === message.turnId;
    const editLocked = Boolean(transcriptEditor && !editing);
    const segmentKind = user ? null : message.voiceSegmentKind;
    const classes = [
      "message",
      user ? "user" : "assistant",
      segmentKind ? `voice-segment-${segmentKind}` : "",
      linked ? "voice-segment-linked" : "",
    ]
      .filter(Boolean)
      .join(" ");

    return (
      <article
        className={classes}
        key={message.turnId ?? `${message.role}-${index}`}
      >
        <span>
          {user ? "user" : "Maya"}
          {segmentKind && (
            <em className="voice-segment-kind">
              {segmentKind === "bridge" ? "opening" : "continuation"}
            </em>
          )}
          <MessageTime value={message.createdAt} />
        </span>
        {editing && transcriptEditor ? (
          <form
            className="transcript-editor"
            onSubmit={(event) => {
              event.preventDefault();
              void saveTranscriptEdit();
            }}
          >
            <textarea
              aria-label="Edit transcript"
              autoFocus
              disabled={transcriptEditor.saving}
              value={transcriptEditor.draft}
              onChange={(event) =>
                setTranscriptEditor((current) =>
                  current
                    ? {
                        ...current,
                        draft: event.target.value,
                        error: null,
                      }
                    : current,
                )
              }
            />
            {transcriptEditor.conflict && (
              <div className="transcript-conflict" role="alert">
                <strong>Transcript updated while you were editing.</strong>
                <p>
                  Your draft is preserved. The latest saved text is:
                  <q>{transcriptEditor.conflict.content}</q>
                </p>
                <div>
                  <button
                    type="button"
                    onClick={() => resolveTranscriptConflict(true)}
                  >
                    Keep my edit
                  </button>
                  <button
                    type="button"
                    onClick={() => resolveTranscriptConflict(false)}
                  >
                    Use latest
                  </button>
                </div>
              </div>
            )}
            {transcriptEditor.error && (
              <small className="transcript-edit-error" role="alert">
                {transcriptEditor.error}
              </small>
            )}
            <div className="transcript-editor-actions">
              <button
                type="button"
                disabled={transcriptEditor.saving}
                onClick={() => setTranscriptEditor(null)}
              >
                Cancel
              </button>
              <button
                className="primary"
                disabled={
                  transcriptEditor.saving ||
                  Boolean(transcriptEditor.conflict) ||
                  !transcriptEditor.draft.trim() ||
                  transcriptEditor.draft.trim() ===
                    transcriptEditor.baseline.trim()
                }
              >
                {transcriptEditor.saving ? "Saving…" : "Save transcript"}
              </button>
            </div>
          </form>
        ) : (
          <p>{message.content}</p>
        )}
        {user && message.transcription && !editing && (
          <div className="transcription-meta">
            <span
              className={`transcription-state ${message.transcription.state}`}
            >
              {transcriptionStateLabel(
                message.transcription.state,
              )}
            </span>
            {message.transcription.editable &&
              message.transcription.activeRevisionId && (
                <button
                  type="button"
                  disabled={editLocked}
                  title={
                    editLocked
                      ? "Finish the open transcript edit first."
                      : "Correct this transcript for future conversation context."
                  }
                  onClick={() => beginTranscriptEdit(message)}
                >
                  {message.transcription.state === "needs_confirmation"
                    ? "Review"
                    : "Edit"}
                </button>
              )}
          </div>
        )}
        {message.deliveryState === "interrupted" && (
          <small className="message-provenance">
            Voice playback stopped
            {message.heardThrough
              ? ` after about ${message.heardThrough} characters`
              : " before completion"}
            {" · "}full generated text shown
          </small>
        )}
      </article>
    );
  }

  return (
    <section className="conversation evi-conversation">
      <div className="evi-toolbar">
        <div>
          <span className="eyebrow">Local voice · WebSocket</span>
          <strong>{pipeline}</strong>
          {presenceStatus && <small>{presenceStatus}</small>}
        </div>
        <div className="evi-controls">
          <select
            value={preset}
            disabled={connected || connecting}
            onChange={(event) =>
              setPreset(event.target.value as LocalVoicePreset)
            }
            title={selectedPreset.description}
            aria-label="Voice turn-taking preset"
          >
            {(Object.keys(presets) as LocalVoicePreset[]).map((name) => (
              <option key={name} value={name}>
                {presets[name].label}
              </option>
            ))}
          </select>
          {gemmaPreambleEnabled && (
            <select
              value={gemmaInputMode}
              disabled={connected || connecting}
              onChange={(event) => {
                const nextMode = normalizeGemmaInputMode(event.target.value);
                setGemmaInputMode(nextMode);
                dispatchVoicePath({ type: "input_mode", inputMode: nextMode });
              }}
              title={gemmaInputModeDescription(gemmaInputMode)}
              aria-label="Gemma audio input mode"
            >
              {voiceMetadata.gemma.inputModes.map((mode) => (
                <option key={mode} value={mode}>
                  Gemma 4 12B · {gemmaInputModeLabel(mode)}
                </option>
              ))}
            </select>
          )}
          {connected ? (
            <>
              <button className="ghost" onClick={toggleMicrophone}>
                {microphoneMuted ? "Unmute mic" : "Mute mic"}
              </button>
              <button
                className="ghost"
                onClick={cancelActiveResponse}
                title="Interrupt Maya's current response and keep the voice session open."
              >
                Stop response
              </button>
              <button className="ghost" onClick={togglePlayback}>
                {playbackMuted ? "Hear Maya" : "Mute Maya"}
              </button>
              <button className="ghost" onClick={() => void pause()}>
                Pause voice
              </button>
              <button
                className="primary"
                disabled={closing}
                onClick={() => void finish()}
              >
                {closing ? "Closing conversation…" : "Finish conversation"}
              </button>
            </>
          ) : (
            <>
              {hasSession && (
                <button
                  className="ghost"
                  disabled={connecting || closing}
                  onClick={() => void finish()}
                >
                  {closing ? "Closing conversation…" : "Finish conversation"}
                </button>
              )}
              <button
                className="primary"
                disabled={
                  !configured || connecting || Boolean(microphoneUnavailable)
                }
                onClick={() => void start()}
                title={microphoneUnavailable ?? undefined}
              >
                {connecting
                  ? "Connecting…"
                  : hasSession
                    ? "Resume microphone"
                    : "Start microphone"}
              </button>
            </>
          )}
        </div>
      </div>

      {!configured && (
        <div className="evi-setup feature-card">
          <span className="eyebrow">Local voice unavailable</span>
          <h3>The Qwen voice runtime is disabled.</h3>
          <p>
            {(runtime?.missing ?? []).length > 0
              ? `Missing: ${runtime?.missing?.join(", ")}.`
              : "Enable the local speech service, then restart Maya."}
          </p>
        </div>
      )}

      {configured && !runtimeReady && (
        <div
          className="evi-setup evi-boot feature-card"
          role="status"
          aria-live="polite"
        >
          <div className="evi-boot-heading">
            <div>
              <span className="eyebrow">Local voice bootup</span>
              <h3>
                {startupProgress?.label ?? "Starting WSL voice supervisor"}
              </h3>
            </div>
            <strong className="evi-boot-elapsed">
              {formatStartupElapsed(startupProgress?.elapsedSeconds ?? 0)}
            </strong>
          </div>
          <ol className="evi-boot-steps">
            {(startupProgress?.steps ?? DEFAULT_STARTUP_STEPS).map((step) => (
              <li
                className={`evi-boot-step ${step.state}`}
                key={step.id}
              >
                <i aria-hidden="true" />
                <span>{step.label}</span>
              </li>
            ))}
          </ol>
          <p>
            {startupProgress?.detail ??
              "Launching the local supervisor and waiting for its first status report."}
          </p>
        </div>
      )}

      {configured && microphoneUnavailable && (
        <div className="evi-setup evi-mic-warning feature-card" role="status">
          <span className="eyebrow">Microphone unavailable</span>
          <h3>Local voice needs a secure, capable browser.</h3>
          <p>{microphoneUnavailable}</p>
        </div>
      )}

      <div className="evi-activity">
        <div className="evi-meter-block">
          <span className="eyebrow">Microphone</span>
          <div
            className={`evi-meter ${capturePhase === "hearing" ? "active" : ""}`}
            aria-label={`Microphone level ${Math.round(microphoneLevel * 100)}%`}
          >
            <i
              style={{
                width: `${Math.max(2, microphoneLevel * 100)}%`,
              }}
            />
          </div>
          <small>
            {microphoneMuted
              ? "Muted"
              : capturePhase === "hearing"
                ? "Speech detected"
                : connected
                  ? "16 kHz PCM input open"
                  : "Input closed"}
          </small>
        </div>
        <div className="evi-live-turn">
          <span className="eyebrow">Live turn</span>
          <strong aria-atomic="true" aria-live="polite">
            {pipeline}
          </strong>
          <div
            className={`evi-input-envelope ${
              capturePhase === "hearing" ? "active" : ""
            }`}
            aria-hidden="true"
          >
            {liveSignalBars.map((level, index) => (
              <i
                key={index}
                style={{ transform: `scaleY(${Math.max(0.08, level)})` }}
              />
            ))}
          </div>
          <p>{liveDetail}</p>
        </div>
        <div className="evi-pipeline">
          <span className="eyebrow">Path</span>
          <div className="voice-path-lanes" aria-label="Current turn pipeline">
            {pathLanes.map((lane) => (
              <div className="voice-path-lane" key={lane.id}>
                <span className="voice-path-label">{lane.label}</span>
                <div className="evi-stage-list">
                  {lane.stages.map((stage, index) => (
                    <span
                      key={stage.id}
                      className={`evi-stage ${stage.state}`}
                      title={stage.detail ?? undefined}
                    >
                      {index > 0 && <i aria-hidden="true">→</i>}
                      <b>
                        <span>{stage.label}</span>
                        {stage.elapsedMs !== null && (
                          <em>{formatVoiceElapsed(stage.elapsedMs)}</em>
                        )}
                      </b>
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
          <small>
            {voicePath.detail}
            {gemmaPreambleEnabled && (
              <>
                {" · "}
                Audio model: {voiceMetadata.gemma.model}
              </>
            )}
            {" · "}
            Final answer: {voiceMetadata.authoritativeAuthor.model}
            {" · "}
            Speech: Qwen/Ryan
            {queuedAudio > 0
              ? ` · ${queuedAudio} audio buffer${queuedAudio === 1 ? "" : "s"} queued`
              : ""}
          </small>
        </div>
      </div>

      <div className="message-list">
        {displayTranscript.length === 0 ? (
          <div className="empty-state">
            <span className="glow-orb" />
            <h3>Local full-duplex Maya.</h3>
            <p>
              Maya now handles listening, turn detection, interruption, and
              speech playback through the local Qwen voice runtime.
            </p>
            <p className="muted">
              The live activity signal is temporary. Final server-authored
              turns remain the canonical transcript and preserve their delivery
              state.
            </p>
          </div>
        ) : (
          transcriptNodes.map((node, nodeIndex) => (
            <div
              className={`transcript-node${node.linked ? " voice-turn-chain" : ""}`}
              key={node.id}
            >
              {node.messages.map((message, messageIndex) =>
                renderTranscriptMessage(
                  message,
                  nodeIndex + messageIndex,
                  node.linked,
                ),
              )}
            </div>
          ))
        )}
      </div>

      {localError && <div className="error-banner">{localError}</div>}
    </section>
  );
}

function enrichTranscript(
  messages: HistoryMessage[],
  turnDetails: Record<string, ConversationTurn>,
): DisplayMessage[] {
  return messages.map((message) => {
    const detail = message.turnId ? turnDetails[message.turnId] : undefined;
    return {
      ...message,
      content: detail?.content ?? message.content,
      authorshipCycleId:
        detail?.authorshipCycleId ?? message.authorshipCycleId ?? null,
      voiceSegmentKind:
        detail?.voiceSegmentKind ?? message.voiceSegmentKind ?? null,
      triggeringRevisionId:
        detail?.triggeringRevisionId ?? message.triggeringRevisionId ?? null,
      transcription:
        detail?.transcription ?? message.transcription ?? null,
    };
  });
}

function groupTranscriptNodes(messages: DisplayMessage[]): TranscriptNode[] {
  const nodes: TranscriptNode[] = [];
  let index = 0;
  while (index < messages.length) {
    const message = messages[index];
    const cycleId = message.authorshipCycleId;
    if (
      message.role === "assistant" &&
      message.voiceSegmentKind === "bridge" &&
      cycleId
    ) {
      const linkedMessages = [message];
      let nextIndex = index + 1;
      while (nextIndex < messages.length) {
        const candidate = messages[nextIndex];
        if (
          candidate.role !== "assistant" ||
          candidate.voiceSegmentKind !== "continuation" ||
          candidate.authorshipCycleId !== cycleId
        ) {
          break;
        }
        linkedMessages.push(candidate);
        nextIndex += 1;
      }
      if (linkedMessages.length > 1) {
        nodes.push({
          id: `voice-cycle-${cycleId}-${message.turnId ?? index}`,
          linked: true,
          messages: linkedMessages,
        });
        index = nextIndex;
        continue;
      }
    }
    nodes.push({
      id: `turn-${message.turnId ?? index}`,
      linked: false,
      messages: [message],
    });
    index += 1;
  }
  return nodes;
}

function transcriptionStateLabel(state: TranscriptionState): string {
  switch (state) {
    case "committed_fast":
      return "Initial transcript";
    case "refining":
      return "Refining transcript…";
    case "refined":
      return "Refined";
    case "needs_confirmation":
      return "Needs confirmation";
    case "user_corrected":
      return "User corrected";
    case "failed":
      return "Refinement unavailable";
  }
}

function resolveDefaultPreset(status: Status): LocalVoicePreset {
  return status.localVoice?.defaultPreset ?? "balanced";
}

function resolvePresets(
  status: Status,
): Record<LocalVoicePreset, VoicePreset> {
  const configured = status.localVoice?.presets;
  return {
    responsive: {
      ...DEFAULT_PRESETS.responsive,
      ...configured?.responsive,
    },
    balanced: {
      ...DEFAULT_PRESETS.balanced,
      ...configured?.balanced,
    },
    patient: {
      ...DEFAULT_PRESETS.patient,
      ...configured?.patient,
    },
  };
}

function localVoiceSocketUrl(): string {
  const url = new URL("/api/voice/local", window.location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.toString();
}

function microphoneUnavailableReason(): string | null {
  if (!window.isSecureContext) {
    return (
      `The browser blocks microphone capture at ${window.location.origin}. ` +
      "Use trusted HTTPS on a phone, or localhost on this PC."
    );
  }
  if (typeof navigator.mediaDevices?.getUserMedia !== "function") {
    return "This browser does not expose microphone capture.";
  }
  if (
    typeof AudioContext !== "function" ||
    typeof AudioWorkletNode !== "function"
  ) {
    return "This browser does not support the AudioWorklet capture path.";
  }
  return null;
}

function formatMicrophoneError(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error);
  if (
    message.includes("Permission denied") ||
    message.includes("NotAllowedError")
  ) {
    return "Microphone access was denied. Allow it for this Maya address, then try again.";
  }
  if (
    message.includes("Requested device not found") ||
    message.includes("NotFoundError")
  ) {
    return "No microphone is available to this browser.";
  }
  return message;
}

function fragmentKey(epoch: number, fragmentId: string): string {
  return `${epoch}:${fragmentId}`;
}

function audibleContextTime(context: AudioContext): number {
  if (typeof context.getOutputTimestamp === "function") {
    const timestamp = context.getOutputTimestamp();
    if (
      typeof timestamp.contextTime === "number" &&
      Number.isFinite(timestamp.contextTime)
    ) {
      return timestamp.contextTime;
    }
  }
  return Math.max(0, context.currentTime - (context.outputLatency ?? 0));
}

function flattenEvent(event: ServerEvent): ServerEvent {
  const payload = isRecord(event.payload) ? event.payload : {};
  const data = isRecord(event.data) ? event.data : {};
  return { ...payload, ...data, ...event };
}

function eventKind(event: ServerEvent): string {
  const raw =
    stringField(event, "type", "eventType", "event_type", "event", "kind") ??
    "";
  return raw
    .trim()
    .toLocaleLowerCase()
    .replace(/[\s_:/-]+/g, ".")
    .replace(/\.+/g, ".");
}

function kindIs(kind: string, ...aliases: string[]): boolean {
  return aliases.includes(kind);
}

function eventText(event: ServerEvent): string {
  const direct = stringField(
    event,
    "delta",
    "text",
    "transcript",
    "content",
    "detail",
    "message",
  );
  if (direct) return direct;
  if (isRecord(event.message)) {
    return stringField(event.message, "content", "text", "delta") ?? "";
  }
  return "";
}

function stringField(
  event: ServerEvent,
  ...names: string[]
): string | undefined {
  for (const name of names) {
    const value = event[name];
    if (typeof value === "string" && value.trim()) return value;
  }
  return undefined;
}

function numberField(
  event: ServerEvent,
  ...names: string[]
): number | undefined {
  for (const name of names) {
    const value = event[name];
    if (typeof value === "number" && Number.isFinite(value)) return value;
    if (typeof value === "string" && value.trim()) {
      const parsed = Number(value);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  return undefined;
}

function eventSampleRate(event: ServerEvent): number {
  const sampleRate = numberField(event, "sampleRate", "sample_rate");
  if (
    sampleRate !== undefined &&
    sampleRate >= 8_000 &&
    sampleRate <= 96_000
  ) {
    return sampleRate;
  }
  return OUTPUT_SAMPLE_RATE;
}

function eventAuthorityRole(
  event: ServerEvent,
): "non_authoritative_preamble" | "authoritative_answer" {
  return stringField(event, "authorityRole", "authority_role") ===
    "non_authoritative_preamble"
    ? "non_authoritative_preamble"
    : "authoritative_answer";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function hasVoiceRuntimeMetadata(event: ServerEvent): boolean {
  return (
    isRecord(event.gemma) ||
    isRecord(event.authoritativeAuthor) ||
    isRecord(event.authoritative_author) ||
    isRecord(event.localVoice)
  );
}

function mergeText(current: string, next: string): string {
  if (!current) return next;
  if (next.startsWith(current)) return next;
  if (current.endsWith(next)) return current;
  return `${current}${next}`;
}

function phaseFromStatus(status: string): CapturePhase | null {
  const normalized = status.toLocaleLowerCase();
  if (normalized.includes("error") || normalized.includes("fail")) {
    return "error";
  }
  if (normalized.includes("speak") || normalized.includes("play")) {
    return "speaking";
  }
  if (
    normalized.includes("respond") ||
    normalized.includes("think") ||
    normalized.includes("generat") ||
    normalized.includes("synth")
  ) {
    return "responding";
  }
  if (normalized.includes("transcrib") || normalized.includes("finaliz")) {
    return "finalizing";
  }
  if (normalized.includes("speech") || normalized.includes("hear")) {
    return "hearing";
  }
  if (normalized.includes("listen") || normalized.includes("ready")) {
    return "listening";
  }
  return null;
}

function phaseLabel(phase: CapturePhase): string {
  const labels: Record<CapturePhase, string> = {
    idle: "Local voice paused",
    connecting: "Connecting local voice…",
    listening: "Listening",
    hearing: "Hearing you…",
    finalizing: "Finalizing your turn…",
    responding: "Maya is responding…",
    speaking: "Maya is speaking",
    error: "Local voice needs attention",
  };
  return labels[phase];
}

function bridgeReasonLabel(reason: string): string {
  const labels: Record<string, string> = {
    author_chose_none: "author chose no safe opening",
    invalid_json: "invalid structured author output",
    invalid_kind: "invalid bridge kind",
    unsafe_bridge: "opening failed safety validation",
    author_not_ready_at_endpoint: "author was not ready by endpoint",
    audio_not_ready_at_endpoint: "Qwen audio was not ready by endpoint",
    audio_preparation_failed: "Qwen produced no usable audio",
    basis_diverged: "final transcript diverged from the live basis",
    late_pivot: "a late correction or pivot invalidated the opening",
    asr_reset: "live transcription reset",
    stable_basis_diverged: "a later committed phrase changed the bridge basis",
    transcript_reset: "the committed transcript reset",
  };
  return labels[reason] ?? reason.replaceAll("_", " ");
}
