import {
  FormEvent,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  cancelChat,
  closeSession,
  createMemoryGraphEdgeCandidate,
  decideMeditationReviewItem,
  deleteSession,
  exportDataset,
  getDeepSeekBalance,
  getMeditation,
  getMemoryGraph,
  getMemoryGraphMappingRun,
  getMemoryGraphMappingRuns,
  getMemoryGraphNeighborhood,
  getSession,
  getSessions,
  getHistory,
  getMainPrompt,
  getMemories,
  getRevisions,
  getStatus,
  historyAction,
  importHistory,
  MEDITATION_RESTART_REQUIRED_MESSAGE,
  mapMemoryGraph,
  memoryAction,
  purgeMemory,
  purgeMemoryTrash,
  queueMeditationFocus,
  reviewMemory,
  reviewMemoryGraphEdge,
  resumeChat,
  runMeditation,
  startSession,
  streamChat,
  synthesizeTurn,
  updateConversationBrain,
  updateTemporalPresence,
  updateMainPrompt,
  type HistoricalSource,
  type ConversationDetail,
  type ConversationBrain,
  type ConversationSummary,
  type ContextUsage,
  type ConversationTurn,
  type Memory,
  type MemoryGraphEdge,
  type MemoryGraphMappingRun,
  type MemoryGraphNode,
  type MemoryGraphSnapshot,
  type MainPrompt,
  type Revision,
  type SessionCloseReceipt,
  type SpendAggregate,
  type SpendSummary,
  type DeepSeekBalance,
  type DeepSeekBalanceEntry,
  type Status,
  type TemporalState,
  type ChatEvent,
  type ActionReceipt,
  type BackgroundRun,
  type MeditationProviderStatus,
  type MeditationRecentChange,
  type MeditationReviewDecision,
  type MeditationReviewItem,
  type MaintenanceSpendSummary,
  type MeditationState,
  type WebSource,
} from "./api";
import { linkSourceCitations, providerLabel } from "./chatPresentation";
import {
  readLastConversationBrain,
  writeLastConversationBrain,
} from "./conversationPreferences";
import { LocalVoiceConversation } from "./LocalVoiceConversation";
import "./graph.css";
import { MessageTime } from "./MessageTime";
import {
  readLastPage,
  writeLastPage,
  type PageId,
} from "./navigationState";
import {
  filterConversations,
  type ConversationStatusFilter,
} from "./conversationFilter";
import { shouldFollowLatestAfterScroll } from "./scrollState";

type Tab = PageId;
type Message = {
  role: "user" | "assistant" | "system";
  content: string;
  turnId?: string;
  ordinal?: number;
  deliveryState?: "complete" | "pending" | "interrupted";
  heardThrough?: number | null;
  authorProvider?: string | null;
  authorModel?: string | null;
  reasoning?: string;
  sources?: WebSource[];
  actionReceipts?: ActionReceipt[];
  authorshipCycleId?: string | null;
  triggerKind?: string | null;
  triggerRef?: string | null;
  initiatedAt?: string | null;
  createdAt?: string;
};
type CloseReviewScope = {
  turns: number;
  excludedTurns: number;
  words: number;
  characters: number;
  model: string;
};

const tabs: Array<{ id: Tab; label: string }> = [
  { id: "conversation", label: "Conversation" },
  { id: "behavior", label: "Behavior" },
  { id: "memory", label: "Memory" },
  { id: "background", label: "Meditation" },
  { id: "history", label: "History" },
  { id: "revisions", label: "Revisions" },
  { id: "dataset", label: "Dataset" },
];

export default function App() {
  const [tab, setTab] = useState<Tab>(readLastPage);
  const [status, setStatus] = useState<Status | null>(null);
  const [deepSeekBalance, setDeepSeekBalance] =
    useState<DeepSeekBalance | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [selectedConversation, setSelectedConversation] =
    useState<ConversationDetail | null>(null);
  const [conversationViewKey, setConversationViewKey] = useState("initial");
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [generationPhase, setGenerationPhase] = useState<string | null>(null);
  const [temporal, setTemporal] = useState<TemporalState | null>(null);
  const [pageVisible, setPageVisible] = useState(
    () => document.visibilityState === "visible",
  );
  const [openingTemporal, setOpeningTemporal] = useState(false);
  const [contextUsage, setContextUsage] = useState<ContextUsage | null>(null);
  const [closingSession, setClosingSession] = useState(false);
  const [closeReceipt, setCloseReceipt] =
    useState<SessionCloseReceipt | null>(null);
  const [closeStartedAt, setCloseStartedAt] = useState<number | null>(null);
  const [closeReviewScope, setCloseReviewScope] =
    useState<CloseReviewScope | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [memories, setMemories] = useState<Memory[]>([]);
  const [meditation, setMeditation] = useState<MeditationState | null>(null);
  const [mainPrompt, setMainPrompt] = useState<MainPrompt | null>(null);
  const [history, setHistory] = useState<HistoricalSource[]>([]);
  const [revisions, setRevisions] = useState<Revision[]>([]);
  const [voiceEnabled, setVoiceEnabled] = useState(false);
  const [conversationMode, setConversationMode] = useState<"text" | "voice">(
    "text",
  );
  const [conversationBrain, setConversationBrain] =
    useState<ConversationBrain>(readLastConversationBrain);
  const [switchingBrain, setSwitchingBrain] = useState(false);
  const [localVoiceConnected, setLocalVoiceConnected] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const speechAbortRef = useRef<AbortController | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const latestOrdinalRef = useRef(-1);
  const streamingRef = useRef(false);
  const brainSwitchRequestRef = useRef(0);

  const refresh = useCallback(async () => {
    const [
      nextStatus,
      nextPrompt,
      nextMemories,
      nextMeditation,
      nextHistory,
      nextRevisions,
      nextConversations,
    ] =
      await Promise.all([
        getStatus(),
        getMainPrompt(),
        getMemories(),
        getMeditation(),
        getHistory(),
        getRevisions(),
        getSessions(),
      ]);
    setStatus(nextStatus);
    setMainPrompt(nextPrompt);
    setMemories(nextMemories);
    setMeditation(nextMeditation);
    setHistory(nextHistory);
    setRevisions(nextRevisions);
    setConversations(nextConversations);
  }, []);

  const refreshDeepSeekBalance = useCallback(async () => {
    try {
      setDeepSeekBalance(await getDeepSeekBalance());
    } catch {
      setDeepSeekBalance((current: DeepSeekBalance | null) =>
        current
          ? { ...current, status: "unavailable", error: "Balance refresh failed." }
          : current,
      );
    }
  }, []);

  const refreshConversationState = useCallback(async () => {
    await Promise.all([refresh(), refreshDeepSeekBalance()]);
    const activeConversationId = selectedConversation?.id ?? sessionId;
    if (!activeConversationId) return;
    const detail = await getSession(activeConversationId);
    setSelectedConversation(detail);
    setContextUsage(detail.contextUsage);
    setTemporal(detail.temporal);
    latestOrdinalRef.current = latestOrdinal(detail.turns);
    setMessages(detail.contextTurns.map(messageFromTurn));
  }, [refresh, refreshDeepSeekBalance, selectedConversation?.id, sessionId]);

  useEffect(() => {
    refresh().catch((caught) => setError(String(caught)));
  }, [refresh]);

  useEffect(() => {
    if (tab !== "conversation") return;
    const interval = window.setInterval(() => {
      if (document.visibilityState === "visible") void refreshDeepSeekBalance();
    }, 60_000);
    return () => window.clearInterval(interval);
  }, [refreshDeepSeekBalance, tab]);

  useEffect(() => {
    if (tab === "conversation" && !streaming) void refreshDeepSeekBalance();
  }, [refreshDeepSeekBalance, streaming, tab]);

  useEffect(() => {
    writeLastPage(tab);
  }, [tab]);

  useEffect(() => {
    streamingRef.current = streaming;
  }, [streaming]);

  useEffect(() => {
    const updateVisibility = () =>
      setPageVisible(document.visibilityState === "visible");
    document.addEventListener("visibilitychange", updateVisibility);
    return () =>
      document.removeEventListener("visibilitychange", updateVisibility);
  }, []);

  useEffect(() => {
    if (
      !sessionId ||
      closingSession ||
      tab !== "conversation" ||
      !(
        conversationMode === "text" ||
        (conversationMode === "voice" && localVoiceConnected)
      ) ||
      !pageVisible ||
      !status?.temporalSessions?.enabled
    ) {
      return;
    }
    let disposed = false;
    let heartbeatRunning = false;
    const heartbeat = async () => {
      if (disposed || heartbeatRunning) return;
      heartbeatRunning = true;
      try {
        const result = await updateTemporalPresence(
          sessionId,
          true,
          latestOrdinalRef.current,
        );
        if (disposed) return;
        setTemporal(result.temporal);
        latestOrdinalRef.current = Math.max(
          latestOrdinalRef.current,
          result.latestOrdinal,
        );
        if (!streamingRef.current && result.turns.length) {
          setMessages((current) =>
            mergeTemporalTurns(current, result.turns),
          );
          void Promise.all([getSession(sessionId), getSessions()]).then(
            ([detail, summaries]) => {
              setSelectedConversation(detail);
              setContextUsage(detail.contextUsage);
              setConversations(summaries);
            },
          );
        }
      } catch (caught) {
        if (disposed) return;
        try {
          const detail = await getSession(sessionId);
          if (disposed) return;
          if (detail.status === "closed") {
            setSessionId(null);
            setSelectedConversation(detail);
            setContextUsage(detail.contextUsage);
            setTemporal(detail.temporal);
            latestOrdinalRef.current = latestOrdinal(detail.turns);
            setMessages(detail.contextTurns.map(messageFromTurn));
            void getSessions().then(setConversations);
            return;
          }
        } catch {
          // Preserve the original presence error when the session cannot be
          // reconciled as a normally closed conversation.
        }
        setError(String(caught));
      } finally {
        heartbeatRunning = false;
      }
    };
    void heartbeat();
    const interval = window.setInterval(() => void heartbeat(), 8_000);
    return () => {
      disposed = true;
      window.clearInterval(interval);
      void updateTemporalPresence(
        sessionId,
        false,
        latestOrdinalRef.current,
      ).catch(() => undefined);
    };
  }, [
    closingSession,
    conversationMode,
    localVoiceConnected,
    pageVisible,
    sessionId,
    status?.temporalSessions?.enabled,
    tab,
  ]);

  const activeVoice = useMemo(() => {
    if (
      status?.localVoice?.state !== "ready" ||
      status.localVoice.configured === false ||
      status.localVoice.enabled === false
    ) {
      return null;
    }
    return (
      status.localVoice?.speaker ??
      status.synthesis.activeVoiceName ??
      "Ryan · local Qwen"
    );
  }, [status]);

  async function ensureSession(): Promise<string> {
    if (sessionId) return sessionId;
    const continuedFrom =
      selectedConversation?.status === "closed"
        ? selectedConversation.id
        : undefined;
    const session = await startSession(continuedFrom, conversationBrain);
    const nextSessionId = String(session.id);
    const detail = await getSession(nextSessionId);
    setSessionId(nextSessionId);
    setSelectedConversation(detail);
    setContextUsage(detail.contextUsage);
    setTemporal(detail.temporal);
    latestOrdinalRef.current = latestOrdinal(detail.turns);
    if (session.activatedRevisions?.length) await refresh();
    return nextSessionId;
  }

  const stopSpeech = useCallback(() => {
    speechAbortRef.current?.abort();
    speechAbortRef.current = null;
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.src = "";
      audioRef.current = null;
    }
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
    setSpeaking(false);
  }, []);

  const applyChatEvent = useCallback((streamEvent: ChatEvent) => {
    if (streamEvent.type === "job_started") {
      setActiveJobId(String(streamEvent.data.jobId ?? ""));
    }
    if (streamEvent.type === "job_status") {
      setGenerationPhase(String(streamEvent.data.phase ?? "queued"));
      const authorProvider = String(streamEvent.data.authorProvider ?? "");
      const authorModel = String(streamEvent.data.authorModel ?? "");
      if (authorProvider || authorModel) {
        setMessages((current) => {
          const next = [...current];
          const last = next[next.length - 1];
          if (!last || last.role !== "assistant") return current;
          next[next.length - 1] = {
            ...last,
            authorProvider: authorProvider || last.authorProvider,
            authorModel: authorModel || last.authorModel,
          };
          return next;
        });
      }
    }
    if (streamEvent.type === "reasoning_delta") {
      const delta = String(streamEvent.data.text ?? "");
      setMessages((current) => {
        const next = [...current];
        const last = next[next.length - 1];
        if (!last || last.role !== "assistant") return current;
        next[next.length - 1] = {
          ...last,
          reasoning: (last.reasoning ?? "") + delta,
        };
        return next;
      });
    }
    if (streamEvent.type === "text_delta") {
      const delta = String(streamEvent.data.text ?? "");
      setMessages((current) => {
        const next = [...current];
        const last = next[next.length - 1];
        if (!last || last.role !== "assistant") return current;
        next[next.length - 1] = {
          ...last,
          content: last.content + delta,
        };
        return next;
      });
    }
    if (streamEvent.type === "web_sources") {
      const sources = Array.isArray(streamEvent.data.sources)
        ? (streamEvent.data.sources as WebSource[])
        : [];
      setMessages((current) => {
        const next = [...current];
        const last = next[next.length - 1];
        if (!last || last.role !== "assistant") return current;
        next[next.length - 1] = { ...last, sources };
        return next;
      });
    }
    if (streamEvent.type === "action_receipts") {
      const actionReceipts = Array.isArray(streamEvent.data.receipts)
        ? (streamEvent.data.receipts as ActionReceipt[])
        : [];
      setMessages((current) => {
        const next = [...current];
        const last = next[next.length - 1];
        if (!last || last.role !== "assistant") return current;
        next[next.length - 1] = { ...last, actionReceipts };
        return next;
      });
    }
    if (streamEvent.type === "assistant_turn") {
      const turnId = String(streamEvent.data.turnId ?? "");
      const authorProvider = String(streamEvent.data.authorProvider ?? "");
      const authorModel = String(streamEvent.data.authorModel ?? "");
      const createdAt = String(streamEvent.data.createdAt ?? "");
      const sources = Array.isArray(streamEvent.data.sources)
        ? (streamEvent.data.sources as WebSource[])
        : undefined;
      const actionReceipts = Array.isArray(streamEvent.data.actionReceipts)
        ? (streamEvent.data.actionReceipts as ActionReceipt[])
        : undefined;
      setMessages((current) => {
        const next = [...current];
        const last = next[next.length - 1];
        if (!last || last.role !== "assistant") return current;
        next[next.length - 1] = {
          ...last,
          turnId: turnId || undefined,
          authorProvider: authorProvider || last.authorProvider,
          authorModel: authorModel || last.authorModel,
          sources: sources ?? last.sources,
          actionReceipts: actionReceipts ?? last.actionReceipts,
          createdAt: createdAt || last.createdAt,
        };
        return next;
      });
    }
    if (streamEvent.type === "error") {
      setError(String(streamEvent.data.message ?? "Provider error"));
    }
    if (streamEvent.type === "complete") {
      setActiveJobId(null);
      setGenerationPhase(null);
    }
  }, []);

  const openConversation = useCallback(
    async (conversation: ConversationSummary) => {
      brainSwitchRequestRef.current += 1;
      setSwitchingBrain(false);
      abortRef.current?.abort();
      stopSpeech();
      const detail = await getSession(conversation.id);
      setConversationViewKey(conversation.id);
      setCloseReceipt(null);
      setCloseStartedAt(null);
      setCloseReviewScope(null);
      setSelectedConversation(detail);
      setContextUsage(detail.contextUsage);
      setTemporal(detail.temporal);
      setSessionId(detail.status === "active" ? detail.id : null);
      setConversationMode(conversation.transport);
      setConversationBrain(detail.conversationBrain);
      latestOrdinalRef.current = latestOrdinal(detail.turns);
      const restoredMessages: Message[] =
        detail.contextTurns.map(messageFromTurn);
      if (detail.activeGeneration) {
        restoredMessages.push({
          role: "assistant",
          content: "",
          reasoning: "",
          authorProvider: detail.activeGeneration.authorProvider,
          authorModel: detail.activeGeneration.authorModel,
          sources: detail.activeGeneration.sources,
          actionReceipts: detail.activeGeneration.actionReceipts,
          createdAt: detail.activeGeneration.createdAt,
        });
      }
      setMessages(restoredMessages);
      setActiveJobId(detail.activeGeneration?.id ?? null);
      setGenerationPhase(detail.activeGeneration?.phase ?? null);
      setStreaming(Boolean(detail.activeGeneration));
      if (detail.activeGeneration) {
        const controller = new AbortController();
        abortRef.current = controller;
        void resumeChat(
          detail.activeGeneration.id,
          applyChatEvent,
          controller.signal,
        )
          .catch((caught) => {
            if ((caught as Error).name !== "AbortError") setError(String(caught));
          })
          .finally(() => {
            if (abortRef.current === controller) {
              abortRef.current = null;
              setStreaming(false);
              void getSessions().then(setConversations);
            }
          });
      }
    },
    [applyChatEvent, stopSpeech],
  );

  const historyHydratedRef = useRef(false);
  useEffect(() => {
    if (historyHydratedRef.current || conversations.length === 0) return;
    historyHydratedRef.current = true;
    const initial =
      conversations.find((conversation) => conversation.status === "active") ??
      conversations[0];
    void openConversation(initial).catch((caught) => setError(String(caught)));
  }, [conversations, openConversation]);

  const speakTurn = useCallback(
    async (activeSessionId: string, turnId: string) => {
      stopSpeech();
      const controller = new AbortController();
      speechAbortRef.current = controller;
      setSpeaking(true);
      try {
        const blob = await synthesizeTurn(
          activeSessionId,
          turnId,
          controller.signal,
        );
        if (controller.signal.aborted) return;
        void Promise.all([getSession(activeSessionId), getSessions()]).then(
          ([detail, summaries]) => {
            setSelectedConversation(detail);
            setConversations(summaries);
          },
        );
        const url = URL.createObjectURL(blob);
        audioUrlRef.current = url;
        const audio = new Audio(url);
        audioRef.current = audio;
        const cleanup = () => {
          if (audioUrlRef.current === url) {
            URL.revokeObjectURL(url);
            audioUrlRef.current = null;
          }
          if (audioRef.current === audio) audioRef.current = null;
          if (speechAbortRef.current === controller) {
            speechAbortRef.current = null;
          }
          setSpeaking(false);
        };
        audio.addEventListener("ended", cleanup, { once: true });
        audio.addEventListener("error", cleanup, { once: true });
        try {
          await audio.play();
        } catch (error) {
          cleanup();
          throw error;
        }
      } catch (caught) {
        if ((caught as Error).name !== "AbortError") {
          setError(String(caught));
        }
        setSpeaking(false);
      }
    },
    [stopSpeech],
  );

  async function submit(event: FormEvent) {
    event.preventDefault();
    const message = input.trim();
    if (!message || streaming || switchingBrain) return;
    stopSpeech();
    setInput("");
    setError(null);
    setMessages((current) => [
      ...current,
      { role: "user", content: message, createdAt: new Date().toISOString() },
    ]);
    setStreaming(true);
    setGenerationPhase("queued");
    const controller = new AbortController();
    abortRef.current = controller;
    let completedTurnId: string | null = null;
    let activeSession: string | null = null;
    try {
      activeSession = await ensureSession();
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          content: "",
          reasoning: "",
          createdAt: new Date().toISOString(),
        },
      ]);
      await streamChat(
        activeSession,
        message,
        (streamEvent) => {
          applyChatEvent(streamEvent);
          if (streamEvent.type === "assistant_turn") {
            completedTurnId = String(streamEvent.data.turnId ?? "");
          }
        },
        controller.signal,
      );
    } catch (caught) {
      if ((caught as Error).name !== "AbortError") setError(String(caught));
    } finally {
      if (abortRef.current === controller) {
        setStreaming(false);
        abortRef.current = null;
        void getSessions().then(setConversations);
        if (activeSession) {
          void getSession(activeSession).then((detail) => {
            setSelectedConversation(detail);
            setContextUsage(detail.contextUsage);
            setTemporal(detail.temporal);
            latestOrdinalRef.current = latestOrdinal(detail.turns);
            setMessages(detail.contextTurns.map(messageFromTurn));
          });
        }
      }
    }
    if (voiceEnabled && activeSession && completedTurnId) {
      void speakTurn(activeSession, completedTurnId);
    }
  }

  async function changeConversationBrain(next: ConversationBrain) {
    if (streaming || next === conversationBrain) return;
    setError(null);
    if (!sessionId || selectedConversation?.status !== "active") {
      writeLastConversationBrain(next);
      setConversationBrain(next);
      return;
    }
    const previous = conversationBrain;
    const requestNumber = ++brainSwitchRequestRef.current;
    setConversationBrain(next);
    setSwitchingBrain(true);
    try {
      const updated = await updateConversationBrain(sessionId, next);
      if (requestNumber !== brainSwitchRequestRef.current) return;
      writeLastConversationBrain(updated.conversationBrain);
      setConversationBrain(updated.conversationBrain);
      setSelectedConversation((current) =>
        current
          ? { ...current, conversationBrain: updated.conversationBrain }
          : current,
      );
      setConversations((current) =>
        current.map((conversation) =>
          conversation.id === sessionId
            ? { ...conversation, conversationBrain: updated.conversationBrain }
            : conversation,
        ),
      );
    } catch (caught) {
      if (requestNumber !== brainSwitchRequestRef.current) return;
      setConversationBrain(previous);
      setError(String(caught));
    } finally {
      if (requestNumber === brainSwitchRequestRef.current) {
        setSwitchingBrain(false);
      }
    }
  }

  async function beginTemporalSession() {
    if (openingTemporal || closingSession) return;
    setOpeningTemporal(true);
    setError(null);
    try {
      const activeSession = await ensureSession();
      const presence = await updateTemporalPresence(
        activeSession,
        true,
        latestOrdinalRef.current,
      );
      setTemporal(presence.temporal);
      latestOrdinalRef.current = Math.max(
        latestOrdinalRef.current,
        presence.latestOrdinal,
      );
      if (presence.turns.length) {
        setMessages((current) =>
          mergeTemporalTurns(current, presence.turns),
        );
      }
      setConversations(await getSessions());
    } catch (caught) {
      setError(String(caught));
    } finally {
      setOpeningTemporal(false);
    }
  }

  async function endSession() {
    if (!sessionId || streaming || closingSession) return;
    stopSpeech();
    setClosingSession(true);
    setCloseReceipt(null);
    setCloseStartedAt(Date.now());
    setCloseReviewScope(null);
    try {
      const reviewDetail = await getSession(sessionId);
      const reviewTurns = reviewDetail.turns
        .map((turn) => ({
          id: turn.id,
          ordinal: turn.ordinal,
          role: turn.role,
          content:
            turn.role === "assistant" && turn.heardThrough !== null
              ? turn.content.slice(0, turn.heardThrough)
              : turn.content,
          deliveryState: turn.deliveryState,
          createdAt: turn.createdAt,
        }))
        .filter((turn) => turn.content.trim());
      const reviewText = reviewTurns.map((turn) => turn.content).join("\n");
      setCloseReviewScope({
        turns: reviewTurns.length,
        excludedTurns: reviewDetail.turns.length - reviewTurns.length,
        words: wordCount(reviewText),
        characters: JSON.stringify(reviewTurns).length,
        model:
          meditation?.provider?.model ??
          meditation?.maintenanceProvider?.model ??
          meditation?.reviewProvider?.model ??
          "DeepSeek",
      });
      const result = await closeSession(sessionId);
      const closedId = sessionId;
      setSessionId(null);
      const detail = await getSession(closedId);
      setSelectedConversation(detail);
      setContextUsage(detail.contextUsage);
      setTemporal(detail.temporal);
      latestOrdinalRef.current = latestOrdinal(detail.turns);
      setCloseReceipt(result);
      if (result.memoryIntake?.status === "error") {
        setError(
          `Session and transcript were saved, but close review failed: ${
            result.memoryIntake.error ?? "unknown error"
          }`,
        );
      }
      await refresh();
    } catch (caught) {
      setError(String(caught));
    } finally {
      setClosingSession(false);
      setCloseStartedAt(null);
    }
  }

  async function stopGeneration() {
    if (activeJobId) {
      try {
        await cancelChat(activeJobId);
      } catch (caught) {
        setError(String(caught));
      }
      return;
    }
    abortRef.current?.abort();
  }

  return (
    <div className="app-shell">
      <aside className="rail">
        <div className="brand">
          <div className="brand-mark">M</div>
          <div>
            <h1>Maya</h1>
            <p>public demo · synthetic data</p>
          </div>
        </div>

        <nav>
          {tabs.map((item) => (
            <button
              className={tab === item.id ? "nav-item active" : "nav-item"}
              key={item.id}
              onClick={() => setTab(item.id)}
            >
              <span>{item.label}</span>
              {item.id === "memory" && <b>{status?.counts.memories ?? "—"}</b>}
              {item.id === "background" && (
                <b>
                  {meditation?.reviewItems?.filter(
                    (reviewItem) =>
                      !["approved", "rejected", "rolled_back"].includes(
                        reviewItem.state ?? "",
                      ),
                  ).length ??
                    meditation?.intake?.retryPending ??
                    meditation?.reviewBacklog ??
                    "—"}
                </b>
              )}
              {item.id === "history" && <b>{status?.counts.sources ?? "—"}</b>}
            </button>
          ))}
        </nav>

        <div className="runtime-card">
          <span className="eyebrow">Current release</span>
          <strong>{status?.identity.version ?? "Loading…"}</strong>
          <small className="hash">{status?.identity.hash.slice(0, 12)}</small>
          <div className="status-row">
            <i className={status?.brain.configured ? "dot online" : "dot"} />
            <span>
              {status?.brain.model ?? "GLM"}{" "}
              {status?.brain.configured ? "ready" : "needs key"}
            </span>
          </div>
          <div className="status-row">
            <i className={activeVoice ? "dot online" : "dot"} />
            <span>{activeVoice ?? "voice synthesis pending"}</span>
          </div>
          <div className="status-row">
            <i className="dot warning" />
            <span title={status?.security.warning}>verify disk encryption</span>
          </div>
          <div className="status-row">
            <i
              className={
                status?.network.tailnetAccessible ||
                status?.network.lanAccessible
                  ? "dot online"
                  : "dot"
              }
            />
            <span title={status?.network.tailscaleServeUrl ?? undefined}>
              {status?.network.tailnetAccessible
                ? "Tailscale HTTPS enabled"
                : status?.network.lanAccessible
                  ? "direct LAN HTTP enabled"
                  : "localhost only"}
            </span>
          </div>
          {status?.capture?.enabled && (
            <div className="status-row">
              <i className="dot warning" />
              <span title={status.capture.root ?? undefined}>
                raw provider capture on
              </span>
            </div>
          )}
        </div>
      </aside>

      <main
        className={[
          `tab-${tab}`,
          tab === "conversation" ? "conversation-main" : "",
        ]
          .filter(Boolean)
          .join(" ")}
      >
        <header className="topbar">
          <div>
            <span className="eyebrow">Local control plane</span>
            <h2>{tabs.find((item) => item.id === tab)?.label}</h2>
          </div>
          <div className="top-actions">
            <button
              className="ghost refresh-action"
              onClick={() => {
                void refresh();
                if (tab === "conversation") void refreshDeepSeekBalance();
              }}
            >
              Refresh
            </button>
            {tab === "conversation" && selectedConversation?.spend && (
              <SpendDetails
                spend={selectedConversation.spend}
                deepSeekBalance={deepSeekBalance}
              />
            )}
            {tab === "conversation" &&
              conversationMode === "text" &&
              sessionId && (
                <button
                  className="ghost finish-session"
                  disabled={streaming || closingSession}
                  title="Close the conversation, freeze its memory boundary, and drain queued intake."
                  onClick={endSession}
                >
                  {closingSession
                    ? "Closing & draining memory…"
                    : "Finish conversation"}
                </button>
              )}
            {tab === "conversation" &&
              selectedConversation?.status === "closed" &&
              !sessionId && <span className="session-closed-label">Closed</span>}
          </div>
        </header>

        {error && (
          <div className="error-banner">
            <span>{error}</span>
            <button onClick={() => setError(null)}>Dismiss</button>
          </div>
        )}

        {tab === "conversation" && (
          <div className="conversation-workspace">
            <ConversationLibrary
              conversations={conversations}
              selectedId={selectedConversation?.id ?? null}
              deepSeekBalance={deepSeekBalance}
              open={async (conversation) => {
                try {
                  await openConversation(conversation);
                } catch (caught) {
                  setError(String(caught));
                }
              }}
              startNew={() => {
                brainSwitchRequestRef.current += 1;
                setSwitchingBrain(false);
                abortRef.current?.abort();
                stopSpeech();
                setConversationViewKey(`new-${Date.now()}`);
                setSessionId(null);
                setSelectedConversation(null);
                setMessages([]);
                setTemporal(null);
                latestOrdinalRef.current = -1;
                setContextUsage(null);
                setCloseReceipt(null);
                setCloseReviewScope(null);
                setConversationMode("text");
                setConversationBrain(readLastConversationBrain());
              }}
              remove={async (conversation) => {
                const confirmed = window.confirm(
                  `${
                    conversation.status === "active"
                      ? "End this open conversation and permanently delete"
                      : "Permanently delete"
                  } its chat transcript and voice/tool event payloads? ` +
                    "Content-free provenance tombstones will remain.",
                );
                if (!confirmed) return;
                try {
                  await deleteSession(conversation.id);
                  if (selectedConversation?.id === conversation.id) {
                    brainSwitchRequestRef.current += 1;
                    setSwitchingBrain(false);
                    setConversationViewKey(`new-${Date.now()}`);
                    setSelectedConversation(null);
                    setSessionId(null);
                    setMessages([]);
                    setTemporal(null);
                    latestOrdinalRef.current = -1;
                    setContextUsage(null);
                    setCloseReceipt(null);
                    setCloseReviewScope(null);
                    setConversationBrain(readLastConversationBrain());
                  }
                  setConversations(await getSessions());
                } catch (caught) {
                  setError(String(caught));
                }
              }}
            />
            <div className="conversation-room">
              <div className="conversation-mode">
              <div>
                <span className="eyebrow">Conversation transport</span>
                <small>
                  Text + TTS is the stable fallback. Local voice adds live
                  listening, interruption, and turn-taking through Maya.
                </small>
              </div>
              <div className="conversation-controls">
                <label className="brain-picker">
                  <span>Model</span>
                  <select
                    aria-label="Conversation model"
                    value={conversationBrain}
                    disabled={
                      streaming ||
                      switchingBrain ||
                      (conversationMode === "voice" && localVoiceConnected)
                    }
                    title={
                      conversationMode === "voice" && localVoiceConnected
                        ? "Pause voice before changing the conversation model."
                        : undefined
                    }
                    onChange={(event) =>
                      void changeConversationBrain(
                        event.target.value as ConversationBrain,
                      )
                    }
                  >
                    {(status?.brain.conversationChoices ?? []).map((choice) => (
                      <option
                        key={choice.id}
                        value={choice.id}
                        disabled={!choice.configured}
                      >
                        {choice.label} · {choice.model}
                        {choice.configured ? "" : " · needs key"}
                      </option>
                    ))}
                  </select>
                </label>
                <div className="transport-picker">
                  <span>Mode</span>
                  <div className="segmented">
                    <button
                      className={conversationMode === "text" ? "active" : ""}
                      disabled={streaming}
                      onClick={() => setConversationMode("text")}
                    >
                      <span className="desktop-control-label">Text + TTS</span>
                      <span className="mobile-control-label">Text</span>
                    </button>
                    <button
                      className={conversationMode === "voice" ? "active" : ""}
                      disabled={streaming}
                      onClick={() => setConversationMode("voice")}
                    >
                      <span className="desktop-control-label">Local voice</span>
                      <span className="mobile-control-label">Voice</span>
                    </button>
                  </div>
                </div>
                {conversationMode === "text" && sessionId && (
                  <button
                    className="ghost mobile-finish-session"
                    disabled={streaming || closingSession}
                    title="Close the conversation and drain its memory boundary."
                    onClick={endSession}
                  >
                    {closingSession ? "Closing…" : "Finish conversation"}
                  </button>
                )}
              </div>
            </div>
            {(closingSession ||
              closeReceipt ||
              selectedConversation?.status === "closed") && (
              <SessionCloseNotice
                closing={closingSession}
                receipt={closeReceipt}
                turnCount={selectedConversation?.turns.length ?? 0}
                startedAt={closeStartedAt}
                reviewScope={closeReviewScope}
              />
            )}
            {conversationMode === "text" ? (
              <Conversation
                key={conversationViewKey}
                messages={messages}
                input={input}
                setInput={setInput}
                submit={submit}
                streaming={streaming}
                generationPhase={generationPhase}
                temporal={temporal}
                beginTemporalSession={() => void beginTemporalSession()}
                openingTemporal={openingTemporal}
                contextUsage={contextUsage}
                stop={() => void stopGeneration()}
                brainConfigured={
                  (status?.brain.conversationChoices ?? []).find(
                    (choice) => choice.id === conversationBrain,
                  )?.configured ??
                  ((conversationBrain === "deepseek" || conversationBrain === "glm")
                    ? (status?.brain.configured ?? false)
                    : false)
                }
                brainChoice={
                  (status?.brain.conversationChoices ?? []).find(
                    (choice) => choice.id === conversationBrain,
                  ) ?? null
                }
                switchingBrain={switchingBrain}
                voiceConfigured={Boolean(activeVoice)}
                voiceEnabled={voiceEnabled}
                speaking={speaking}
                toggleVoice={() => {
                  if (voiceEnabled) stopSpeech();
                  setVoiceEnabled((current) => !current);
                }}
                stopSpeech={stopSpeech}
              />
            ) : status ? (
              <LocalVoiceConversation
                key={conversationViewKey}
                status={status}
                sessionId={sessionId}
                historyMessages={messages}
                temporal={temporal}
                conversationBrain={conversationBrain}
                ensureSession={ensureSession}
                closeSession={endSession}
                onChanged={refreshConversationState}
                onConnectionChanged={setLocalVoiceConnected}
                setError={setError}
              />
            ) : null}
            </div>
          </div>
        )}

        {tab === "memory" && (
          <MemoryPanel
            memories={memories}
            meditationReviewItems={meditation?.reviewItems ?? []}
            openMeditation={() => setTab("background")}
            act={async (id, action) => {
              await memoryAction(id, action);
              await refresh();
            }}
            review={async (id, reviewState, rationale) => {
              const memoryVersionId = memories.find(
                (memory) => memory.id === id,
              )?.currentVersionId;
              if (!memoryVersionId) {
                throw new Error("The memory changed; refresh before reviewing it.");
              }
              await reviewMemory(id, reviewState, rationale, memoryVersionId);
              await refresh();
            }}
            purge={async (id) => {
              await purgeMemory(id);
              await refresh();
            }}
            purgeAll={async () => {
              await purgeMemoryTrash();
              await refresh();
            }}
          />
        )}

        {tab === "background" && meditation && (
          <MeditationPanel
            state={meditation}
            refresh={refresh}
            run={async () => {
              await runMeditation();
              await refresh();
            }}
            queueFocus={async (question, rationale, priority) => {
              await queueMeditationFocus(question, rationale, priority);
              await refresh();
            }}
            decideReviewItem={async (id, decision, rationale) => {
              await decideMeditationReviewItem(id, decision, rationale);
              await refresh();
            }}
          />
        )}

        {tab === "behavior" && status && mainPrompt && (
          <BehaviorPanel
            prompt={mainPrompt}
            status={status}
            save={async (content, rationale) => {
              await updateMainPrompt(content, rationale);
              await refresh();
            }}
          />
        )}

        {tab === "history" && (
          <HistoryPanel
            sources={history}
            upload={async (file) => {
              await importHistory(file);
              await refresh();
            }}
            act={async (id, action) => {
              await historyAction(id, action);
              await refresh();
            }}
          />
        )}

        {tab === "revisions" && <RevisionPanel revisions={revisions} />}

        {tab === "dataset" && (
          <DatasetPanel
            exampleCount={status?.counts.examples ?? 0}
            exportRelease={exportDataset}
          />
        )}
      </main>
    </div>
  );
}

function ConversationLibrary({
  conversations,
  selectedId,
  deepSeekBalance,
  open,
  startNew,
  remove,
}: {
  conversations: ConversationSummary[];
  selectedId: string | null;
  deepSeekBalance: DeepSeekBalance | null;
  open: (conversation: ConversationSummary) => Promise<void>;
  startNew: () => void;
  remove: (conversation: ConversationSummary) => Promise<void>;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] =
    useState<ConversationStatusFilter>("all");
  const selected = conversations.find(
    (conversation) => conversation.id === selectedId,
  );
  const filteredConversations = filterConversations(
    conversations,
    query,
    statusFilter,
  );
  const filtersActive = query.trim().length > 0 || statusFilter !== "all";

  return (
    <aside
      className={`conversation-library ${mobileOpen ? "mobile-open" : ""}`}
    >
      <header>
        <div className="conversation-library-heading">
          <span className="eyebrow">Conversation history</span>
          <strong>
            {filtersActive
              ? `${filteredConversations.length} of ${conversations.length} conversations`
              : `${conversations.length} conversations`}
          </strong>
        </div>
        <button
          className="conversation-library-toggle"
          aria-expanded={mobileOpen}
          onClick={() => setMobileOpen((current) => !current)}
        >
          <span>Chats</span>
          <strong>{selected?.title ?? "New conversation"}</strong>
          <i>{mobileOpen ? "⌃" : "⌄"}</i>
        </button>
        {selected?.spend && (
          <div className="mobile-conversation-spend">
            <SpendDetails
              spend={selected.spend}
              deepSeekBalance={deepSeekBalance}
              compact
            />
          </div>
        )}
        <button
          className="primary"
          onClick={() => {
            setMobileOpen(false);
            startNew();
          }}
        >
          New
        </button>
      </header>
      <div className="conversation-library-filters">
        <input
          aria-label="Search conversations"
          type="search"
          placeholder="Search conversations"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
        <select
          aria-label="Filter conversations by status"
          value={statusFilter}
          onChange={(event) =>
            setStatusFilter(event.target.value as ConversationStatusFilter)
          }
        >
          <option value="all">All</option>
          <option value="resumable">Resumable</option>
          <option value="closed">Closed</option>
        </select>
      </div>
      <div className="conversation-library-list">
        {conversations.length === 0 && (
          <p className="muted">Your conversations will appear here.</p>
        )}
        {conversations.length > 0 && filteredConversations.length === 0 && (
          <p className="muted">No conversations match these filters.</p>
        )}
        {filteredConversations.map((conversation) => (
          <article
            className={`conversation-history-row ${
              selectedId === conversation.id ? "active" : ""
            }`}
            key={conversation.id}
          >
            <button
              className="conversation-history-item"
              onClick={() => {
                setMobileOpen(false);
                void open(conversation);
              }}
            >
              <span className="conversation-history-heading">
                <b>{conversation.title}</b>
                <i
                  className={`dot ${
                    conversation.status === "active" ? "online" : ""
                  }`}
                />
              </span>
              <small>{conversation.preview || "No replies yet"}</small>
            </button>
            <footer className="conversation-history-footer">
              <span className="conversation-history-meta">
                <time>{formatConversationDate(conversation.lastActivityAt)}</time>
                <em>
                  {conversation.transport === "voice" ? "Local voice" : "Text"}
                </em>
                <em className="conversation-spend">
                  {formatSpend(conversation.spend.direct)}
                </em>
                <em>
                  {conversation.status === "active" ? "resumable" : "closed"}
                </em>
              </span>
              <button
                className="conversation-history-delete"
                title={
                  conversation.status === "active"
                    ? "End and permanently delete open conversation"
                    : "Permanently delete chat transcript"
                }
                onClick={() => void remove(conversation)}
              >
                Delete
              </button>
            </footer>
          </article>
        ))}
      </div>
    </aside>
  );
}

function SpendDetails({
  spend,
  deepSeekBalance,
  compact = false,
}: {
  spend: SpendSummary;
  deepSeekBalance?: DeepSeekBalance | null;
  compact?: boolean;
}) {
  const aggregate =
    spend.lineage.sessionIds.length > 1 ? spend.lineage : spend.direct;
  const summaryLabel = `${
    spend.lineage.sessionIds.length > 1 ? "Lineage" : "Task"
  } ${formatSpend(aggregate)}`;
  const balanceLabel = formatDeepSeekBalance(deepSeekBalance);
  const displayedSummary = balanceLabel
    ? `${compact ? formatSpend(aggregate) : summaryLabel} · ${
        compact ? "DS" : "DeepSeek"
      } ${balanceLabel}`
    : compact
      ? formatSpend(aggregate)
      : summaryLabel;
  return (
    <details className="spend-details">
      <summary title={displayedSummary}>{displayedSummary}</summary>
      <div className="spend-popover">
        <strong>Usage impact</strong>
        <small>
          Direct task: {formatSpend(spend.direct)}
          {spend.lineage.sessionIds.length > 1 &&
            ` · lineage: ${formatSpend(spend.lineage)}`}
        </small>
        {aggregate.providers.length === 0 ? (
          <p>No metered provider usage recorded yet.</p>
        ) : (
          aggregate.providers.map((provider) => (
            <div className="provider-spend" key={provider.provider}>
              <span>
                <b>{spendProviderLabel(provider.provider)}</b>
                <small>{provider.models.join(", ")}</small>
              </span>
              <span>
                <b>{formatUsd(provider.costUsd)}</b>
                <small>
                  {formatProviderUnits(provider)}
                  {provider.hasUnpricedUsage ? " · unpriced usage" : ""}
                </small>
              </span>
            </div>
          ))
        )}
        {(aggregate.purposes ?? []).length > 0 && (
          <section className="purpose-spend-list" aria-label="Usage by purpose">
            <strong>Purpose breakdown</strong>
            {aggregate.purposes.map((purpose) => (
              <div className="purpose-spend" key={purpose.purpose}>
                <span>
                  <b>{spendPurposeLabel(purpose.purpose)}</b>
                  <small>{formatPurposeUnits(purpose)}</small>
                </span>
                <span>
                  <b>Cost {formatUsd(purpose.costUsd)}</b>
                  {purpose.hasUnpricedUsage && <small>Includes unpriced usage</small>}
                </span>
              </div>
            ))}
          </section>
        )}
        {spend.humePlan === null &&
          aggregate.providers.some((item) => item.provider === "hume") && (
            <p>
              Historical Hume units are tracked, but dollars need
              MAYA_HUME_BILLING_PLAN.
            </p>
          )}
        <p className="usage-explainer">
          Current context is the estimated prompt snapshot for the next conversation
          turn. The processing above is cumulative across every provider call, so
          repeated context is counted again; cached and uncached input are separated.
        </p>
        {deepSeekBalance?.configured && (
          <DeepSeekBalanceDetails balance={deepSeekBalance} />
        )}
        <p>Recorded list-rate usage value; not an invoice allocation.</p>
      </div>
    </details>
  );
}

function DeepSeekBalanceDetails({ balance }: { balance: DeepSeekBalance }) {
  if (balance.status !== "available") {
    return (
      <section className="deepseek-balance-details">
        <strong>DeepSeek credit</strong>
        <small>{balance.error ?? "Balance is temporarily unavailable."}</small>
      </section>
    );
  }
  return (
    <section className="deepseek-balance-details">
      <strong>DeepSeek credit remaining</strong>
      {balance.balances.map((entry: DeepSeekBalanceEntry) => (
        <div key={entry.currency}>
          <b>{formatCurrency(entry.totalBalance, entry.currency)}</b>
          <small>
            {formatCurrency(entry.grantedBalance, entry.currency)} granted · {" "}
            {formatCurrency(entry.toppedUpBalance, entry.currency)} topped up
          </small>
        </div>
      ))}
      {balance.isAvailable === false && <small>Insufficient for API calls.</small>}
    </section>
  );
}

function formatDeepSeekBalance(
  balance: DeepSeekBalance | null | undefined,
): string | null {
  if (!balance?.configured) return null;
  if (balance.status !== "available") return "balance unavailable";
  const entry =
    balance.balances.find((item: DeepSeekBalanceEntry) => item.currency === "USD") ??
    balance.balances[0];
  if (!entry) return "balance unavailable";
  return `${formatCurrency(entry.totalBalance, entry.currency)} left`;
}

function formatCurrency(value: string, currency: string): string {
  const amount = Number(value);
  if (!Number.isFinite(amount)) return `${currency} —`;
  try {
    return new Intl.NumberFormat(undefined, {
      style: "currency",
      currency,
      minimumFractionDigits: 2,
      maximumFractionDigits: 4,
    }).format(amount);
  } catch {
    return `${currency} ${amount.toFixed(2)}`;
  }
}

function MaintenanceSpendDetails({
  spend,
}: {
  spend: MaintenanceSpendSummary;
}) {
  const current = spend.currentRun;
  const lifetime = spend.lifetime;
  return (
    <details className="meditation-spend-details">
      <summary>
        <span>Provider expenditure</span>
        <strong>
          Run {formatUsd(current.costUsd)}
          {current.hasUnpricedUsage ? "+" : ""} · lifetime{" "}
          {formatUsd(lifetime.costUsd)}
          {lifetime.hasUnpricedUsage ? "+" : ""}
        </strong>
      </summary>
      <div className="meditation-spend-popover">
        <div className="meditation-spend-totals">
          <span>
            <b>{current.eventCount}</b> calls this run
          </span>
          <span>
            <b>{compactNumber(current.inputTokens)}</b> uncached input
          </span>
          <span>
            <b>{compactNumber(current.cachedInputTokens)}</b> cached input
          </span>
          <span>
            <b>{compactNumber(current.outputTokens)}</b> output
          </span>
        </div>
        {current.purposes.length > 0 ? (
          <div className="meditation-spend-purposes">
            {current.purposes.map((purpose) => (
              <div key={purpose.purpose}>
                <span>
                  <b>{spendPurposeLabel(purpose.purpose)}</b>
                  <small>{purpose.callCount} calls</small>
                </span>
                <span>
                  <b>{formatUsd(purpose.costUsd)}</b>
                  <small>
                    {compactNumber(
                      purpose.inputTokens + purpose.cachedInputTokens,
                    )}{" "}
                    input · {compactNumber(purpose.outputTokens)} output
                  </small>
                </span>
              </div>
            ))}
          </div>
        ) : (
          <p>No completed metered provider calls have posted for this run yet.</p>
        )}
        <small>
          Recorded list-rate usage value, updated after each provider response.
          This is not an invoice allocation.
        </small>
      </div>
    </details>
  );
}

function formatSpend(spend: SpendAggregate): string {
  const cost = formatUsd(spend.costUsd);
  return spend.hasUnpricedUsage ? `${cost}+` : cost;
}

function formatUsd(value: string): string {
  const amount = Number(value);
  if (!Number.isFinite(amount)) return "$—";
  if (amount === 0) return "$0.00";
  if (amount < 0.01) {
    return `$${amount.toFixed(6).replace(/0+$/, "").replace(/\.$/, "")}`;
  }
  return `$${amount.toFixed(4).replace(/0+$/, "").replace(/\.$/, "")}`;
}

function spendProviderLabel(provider: string): string {
  if (provider === "z.ai") return "GLM";
  if (provider === "deepseek") return "DeepSeek";
  if (provider === "hume") return "Hume";
  return provider;
}

function spendPurposeLabel(purpose: string): string {
  const labels: Record<string, string> = {
    conversation: "Conversation",
    fast_path_answer_or_defer: "Routing",
    consolidation: "Close consolidation",
    speech_synthesis: "Speech synthesis",
    evi_audio_transcript_and_prosody: "Legacy EVI transcript and prosody",
    evi_conversation: "Legacy EVI conversation",
    background_memory_review: "Meditation memory review",
    background_corpus_hygiene: "Meditation corpus maintenance",
    memory_graph_mapping: "Memory graph mapping",
    maya_meditation_claim_extraction: "Claim extraction",
    maya_meditation_global_linkage: "Global linkage",
    maya_meditation_evidence_adjudication: "Evidence adjudication",
    maya_meditation_evidence_repair: "Evidence repair sweep",
    maya_background_graph_adjudication: "Graph adjudication",
  };
  if (labels[purpose]) return labels[purpose];
  const readable = purpose.replaceAll("_", " ");
  return readable.charAt(0).toUpperCase() + readable.slice(1);
}

function formatProviderUnits(provider: {
  eventCount: number;
  inputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
  characters: number;
  durationSeconds: number;
}): string {
  const units: string[] = [
    `${provider.eventCount.toLocaleString()} ${
      provider.eventCount === 1 ? "call" : "calls"
    }`,
  ];
  if (provider.inputTokens || provider.cachedInputTokens || provider.outputTokens) {
    units.push(
      `uncached input ${provider.inputTokens.toLocaleString()}`,
      `cached input ${provider.cachedInputTokens.toLocaleString()}`,
      `output ${provider.outputTokens.toLocaleString()}`,
    );
  }
  if (provider.characters) {
    units.push(`${provider.characters.toLocaleString()} chars`);
  }
  if (provider.durationSeconds) {
    units.push(`${(provider.durationSeconds / 60).toFixed(2)} min`);
  }
  return units.join(" · ") || "usage recorded";
}

function formatPurposeUnits(purpose: {
  callCount: number;
  inputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
  characters: number;
  durationSeconds: number;
}): string {
  const units = [
    `Calls ${purpose.callCount.toLocaleString()}`,
    `Uncached input ${purpose.inputTokens.toLocaleString()}`,
    `Cached input ${purpose.cachedInputTokens.toLocaleString()}`,
    `Output ${purpose.outputTokens.toLocaleString()}`,
  ];
  if (purpose.characters) {
    units.push(`Characters ${purpose.characters.toLocaleString()}`);
  }
  if (purpose.durationSeconds) {
    units.push(`Duration ${(purpose.durationSeconds / 60).toFixed(2)} min`);
  }
  return units.join(" · ");
}

function SessionCloseNotice({
  closing,
  receipt,
  turnCount,
  startedAt,
  reviewScope,
}: {
  closing: boolean;
  receipt: SessionCloseReceipt | null;
  turnCount: number;
  startedAt: number | null;
  reviewScope: CloseReviewScope | null;
}) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!closing) return;
    setNow(Date.now());
    const interval = window.setInterval(() => setNow(Date.now()), 1_000);
    return () => window.clearInterval(interval);
  }, [closing]);
  const elapsedSeconds = startedAt
    ? Math.max(0, Math.floor((now - startedAt) / 1_000))
    : 0;

  if (closing) {
    return (
      <section className="session-close-notice working" role="status">
        <span className="session-close-icon">
          <i />
          <i />
          <i />
        </span>
        <div className="session-close-copy">
          <strong>Finishing conversation · {elapsedSeconds}s</strong>
          <ol className="session-close-steps">
            <li className="complete">
              <b>Transcript stored</b>
              <small>
                Turns were persisted continuously; closing is not saving them from
                scratch.
              </small>
            </li>
            <li className="active">
              <b>
                {reviewScope
                  ? `${reviewScope.model} is draining the frozen memory boundary`
                  : "Freezing the exact memory boundary"}
              </b>
              <small>
                {reviewScope
                  ? `${reviewScope.turns} audible turns · ${reviewScope.words.toLocaleString()} words. ${reviewScope.excludedTurns ? `${reviewScope.excludedTurns} completely unheard draft${reviewScope.excludedTurns === 1 ? " was" : "s were"} excluded. ` : ""}The final hybrid memory checkpoint is being completed against exact transcript revisions; raw reasoning and acoustic observations stay outside memory.`
                  : "Reading the active transcript revisions before closing the intake boundary."}
              </small>
            </li>
            <li>
              <b>Next: durable handoff and receipt</b>
              <small>
                The conversation can close even if provider work needs a durable
                retry; the receipt will distinguish applied, held, and pending work.
              </small>
            </li>
          </ol>
        </div>
      </section>
    );
  }

  if (!receipt) {
    return (
      <section className="session-close-notice">
        <span className="session-close-icon complete">✓</span>
        <div>
          <strong>Session closed · {turnCount} turns stored</strong>
          <p>
            Send another message here to continue this thread with its inherited
            context, or choose New to start clean.
          </p>
        </div>
      </section>
    );
  }

  const intake = receipt.memoryIntake;
  const handoff = receipt.handoff;
  const visualStatus = intake
    ? ["error", "failed"].includes(intake.status ?? "")
      ? "error"
      : "complete"
    : "complete";
  const pendingActivation = receipt.pendingActivation?.total ?? 0;

  return (
    <section className={`session-close-notice ${visualStatus}`}>
      <span className="session-close-icon complete">
        {visualStatus === "error" ? "!" : "✓"}
      </span>
      <div className="session-close-copy">
        <strong>
          Session closed · {receipt.transcript.turnsPreserved} turns stored
        </strong>
        {intake ? (
          <p>
            Memory intake {intake.status ?? "completed"}:{" "}
            {intake.frozenRevisionCount !== undefined
              ? `${intake.frozenRevisionCount} transcript revisions frozen · `
              : intake.frozen
                ? "boundary frozen · "
                : ""}
            {intake.completed ?? 0} completed · {intake.applied ?? 0} applied ·{" "}
            {intake.held ?? 0} held · {intake.retryPending ?? 0} retry pending.
            {intake.boundaryId ? ` Boundary ${intake.boundaryId}.` : ""}
          </p>
        ) : (
          <p>The transcript and memory boundary were stored.</p>
        )}
        {handoff && (
          <small className={handoff.error ? "danger" : ""}>
            Handoff {handoff.status ?? "recorded"}
            {handoff.error ? ` · ${handoff.error}` : ""}
          </small>
        )}
        {pendingActivation > 0 && (
          <small>
            Legacy staging: {pendingActivation} change
            {pendingActivation === 1 ? "" : "s"} will activate when the next
            session starts.
          </small>
        )}
        <small>
          Send here to continue this thread, or choose New for clean conversation
          context.
        </small>
      </div>
    </section>
  );
}

function Conversation({
  messages,
  input,
  setInput,
  submit,
  streaming,
  generationPhase,
  temporal,
  beginTemporalSession,
  openingTemporal,
  contextUsage,
  stop,
  brainConfigured,
  brainChoice,
  switchingBrain,
  voiceConfigured,
  voiceEnabled,
  speaking,
  toggleVoice,
  stopSpeech,
}: {
  messages: Message[];
  input: string;
  setInput: (value: string) => void;
  submit: (event: FormEvent) => void;
  streaming: boolean;
  generationPhase: string | null;
  temporal: TemporalState | null;
  beginTemporalSession: () => void;
  openingTemporal: boolean;
  contextUsage: ContextUsage | null;
  stop: () => void;
  brainConfigured: boolean;
  brainChoice: Status["brain"]["conversationChoices"][number] | null;
  switchingBrain: boolean;
  voiceConfigured: boolean;
  voiceEnabled: boolean;
  speaking: boolean;
  toggleVoice: () => void;
  stopSpeech: () => void;
}) {
  const messageListRef = useRef<HTMLDivElement | null>(null);
  const followLatestRef = useRef(true);
  const previousScrollTopRef = useRef(0);
  const liveUsage = useMemo(
    () => calculateLiveContextUsage(messages, input, contextUsage),
    [messages, input, contextUsage],
  );
  const presenceLabel =
    temporal?.state === "active"
      ? temporal.thinking
        ? "Maya is thinking"
        : "Maya is present"
      : "Maya is dormant";
  const presenceDescription =
    temporal?.state === "active"
      ? temporal.nextWakeAt
        ? `May return to the conversation ${relativeWakeLabel(
            temporal.nextWakeAt,
          )}.`
        : "Either of you may speak next."
      : "Open the temporal session to make this conversation live.";
  useLayoutEffect(() => {
    const list = messageListRef.current;
    if (!list || !followLatestRef.current) return;
    list.scrollTop = list.scrollHeight;
    previousScrollTopRef.current = list.scrollTop;
  }, [messages, streaming]);

  return (
    <section className="conversation">
      <div
        className="message-list"
        ref={messageListRef}
        onScroll={(event) => {
          const list = event.currentTarget;
          followLatestRef.current = shouldFollowLatestAfterScroll(
            list,
            previousScrollTopRef.current,
          );
          previousScrollTopRef.current = list.scrollTop;
        }}
      >
        {messages.length === 0 ? (
          <div className="empty-state">
            <span className="glow-orb" />
            <h3>The room is ready.</h3>
            <p>
              Maya’s complete active identity and eligible memory context are compiled
              locally before each turn.
            </p>
            {!brainConfigured && (
              <p className="muted">
                Add{" "}
                <code>
                  {brainChoice?.id === "deepseek"
                    ? "MAYA_PUBLIC_DEEPSEEK_API_KEY"
                    : "MAYA_PUBLIC_ZAI_API_KEY"}
                </code>{" "}
                to use {brainChoice?.label ?? "the selected model"}.
              </p>
            )}
          </div>
        ) : (
          messages.map((message, index) => (
            <article
              className={`message ${message.role}`}
              key={message.turnId ?? `${message.role}-${index}`}
            >
              <span>
                {message.role === "assistant" ? "Maya" : message.role}
                <MessageTime value={message.createdAt} />
              </span>
              {message.role === "assistant" && message.reasoning && (
                <details className="message-reasoning">
                  <summary>
                    Reasoning
                    {streaming && index === messages.length - 1
                      ? " · streaming"
                      : ""}
                  </summary>
                  <p>{message.reasoning}</p>
                </details>
              )}
              <div className="message-content">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {linkSourceCitations(
                    message.content || (streaming ? "…" : ""),
                    message.sources ?? [],
                  )}
                </ReactMarkdown>
              </div>
              {message.role === "assistant" &&
                message.sources &&
                message.sources.length > 0 && (
                  <section className="message-sources" aria-label="Web sources">
                    <h4>Sources</h4>
                    <ol>
                      {message.sources.map((source) => (
                        <li key={source.id}>
                          {source.url ? (
                            <a
                              href={source.url}
                              target="_blank"
                              rel="noreferrer"
                            >
                              {source.title || source.url}
                            </a>
                          ) : (
                            <span>{source.title || source.reference}</span>
                          )}
                          <small>
                            {[source.reference, source.media, source.publishDate]
                              .filter(Boolean)
                              .join(" · ")}
                          </small>
                        </li>
                      ))}
                    </ol>
                  </section>
                )}
              {message.role === "assistant" &&
                message.actionReceipts &&
                message.actionReceipts.length > 0 && (
                  <section
                    className="message-receipts"
                    aria-label="Action receipts"
                  >
                    <h4>Recorded actions</h4>
                    <ul>
                      {message.actionReceipts.map((receipt) => (
                        <li key={receipt.id}>
                          <i
                            className={
                              receipt.status === "failed" ||
                              receipt.status === "rejected"
                                ? "receipt-dot failed"
                                : "receipt-dot"
                            }
                          />
                          <span>{receipt.summary}</span>
                          <small>{receipt.status}</small>
                        </li>
                      ))}
                    </ul>
                  </section>
                )}
              {message.role === "assistant" &&
                (message.deliveryState === "interrupted" ||
                  message.authorProvider ||
                  message.authorModel ||
                  message.triggerKind) && (
                <small className="message-provenance">
                  {message.deliveryState === "interrupted"
                    ? message.heardThrough
                      ? `Interrupted after about ${message.heardThrough} characters`
                      : "Interrupted before playback"
                    : ""}
                  {message.deliveryState === "interrupted" &&
                  providerLabel(message.authorProvider, message.authorModel)
                    ? " · "
                    : ""}
                  {providerLabel(message.authorProvider, message.authorModel)}
                  {providerLabel(message.authorProvider, message.authorModel) &&
                  message.triggerKind
                    ? " · "
                    : ""}
                  {temporalTurnLabel(message.triggerKind)}
                </small>
              )}
            </article>
          ))
        )}
        {streaming && (
          <div className="generation-indicator" role="status" aria-live="polite">
            <i>
              <b />
              <b />
              <b />
            </i>
            <span>{generationPhaseLabel(generationPhase)}</span>
          </div>
        )}
        {!streaming && temporal?.thinking && (
          <div className="generation-indicator temporal" role="status">
            <i>
              <b />
              <b />
              <b />
            </i>
            <span>Maya is considering whether to add something…</span>
          </div>
        )}
      </div>
      <form
        className="composer"
        onSubmit={(event) => {
          if (input.trim() && !streaming) followLatestRef.current = true;
          submit(event);
        }}
      >
        <div className="composer-input">
          {temporal?.state === "active" ? (
            <span
              className={`composer-presence active ${
                temporal.thinking ? "thinking" : ""
              }`}
              role="status"
              aria-label={presenceLabel}
              title={`${presenceLabel}. ${presenceDescription}`}
            >
              <i />
            </span>
          ) : (
            <button
              className="composer-presence dormant"
              type="button"
              disabled={!brainConfigured || openingTemporal}
              aria-label={
                openingTemporal ? "Opening temporal session" : "Open temporal session"
              }
              title={`${presenceLabel}. ${presenceDescription}`}
              onClick={beginTemporalSession}
            >
              <i />
            </button>
          )}
          <textarea
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
            placeholder="Talk to Maya…"
            rows={1}
          />
        </div>
        <div className="composer-actions">
          <div className="composer-meta">
            <button
              className={`voice-button ${voiceConfigured ? "enabled" : ""} ${
                voiceEnabled ? "active" : ""
              }`}
              type="button"
              disabled={!voiceConfigured}
              aria-label={
                !voiceConfigured
                  ? "Voice playback needs the local Qwen service"
                  : voiceEnabled
                    ? "Turn voice playback off"
                    : "Turn voice playback on"
              }
              title={
                voiceConfigured
                  ? "Qwen3-TTS uses Maya's local Ryan voice preset."
                  : "Start Maya's local Qwen voice service to enable playback."
              }
              onClick={toggleVoice}
            >
              <span className="desktop-control-label">
                {!voiceConfigured
                  ? "Local voice offline"
                  : voiceEnabled
                    ? "Local voice on · Ryan"
                    : "Local voice off"}
              </span>
              <span className="mobile-control-label" aria-hidden="true">
                Voice
              </span>
            </button>
            <span
              className={`context-meter ${liveUsage.state}`}
              title={
                "Estimated prompt snapshot for the next turn, not cumulative provider " +
                "processing. It includes Maya’s identity, behavioral prompt, eligible " +
                "memories, and this conversation. Continue keeps inherited history; New " +
                "starts with clean conversation context."
              }
            >
              {liveUsage.words.toLocaleString()} words
              {liveUsage.budget ? (
                <>
                  <i>·</i>~{compactNumber(liveUsage.tokens)} tokens
                  <i>·</i>{Math.round(liveUsage.percent)}%
                </>
              ) : (
                <>
                  <i>·</i>context calculated on first send
                </>
              )}
              {liveUsage.state === "history_dropped"
                ? " · history trimming"
                : liveUsage.state === "start_new"
                  ? " · start a new chat soon"
                  : liveUsage.state === "consider_new"
                    ? " · context is filling"
                    : ""}
            </span>
          </div>
          {streaming || speaking ? (
            <button
              type="button"
              className="primary"
              onClick={() => {
                stop();
                stopSpeech();
              }}
            >
              Stop
            </button>
          ) : (
            <button
              className="primary"
              disabled={!input.trim() || switchingBrain}
            >
              {switchingBrain ? "Switching…" : "Send"}
            </button>
          )}
        </div>
      </form>
    </section>
  );
}

function messageFromTurn(turn: ConversationTurn): Message {
  return {
    role: turn.role,
    content: turn.content,
    turnId: turn.id,
    ordinal: turn.ordinal,
    deliveryState: turn.deliveryState,
    heardThrough: turn.heardThrough,
    authorProvider: turn.authorProvider,
    authorModel: turn.authorModel,
    reasoning: turn.reasoningContent ?? undefined,
    sources: turn.sources,
    actionReceipts: turn.actionReceipts,
    authorshipCycleId: turn.authorshipCycleId,
    triggerKind: turn.triggerKind,
    triggerRef: turn.triggerRef,
    initiatedAt: turn.initiatedAt,
    createdAt: turn.createdAt,
  };
}

function latestOrdinal(turns: ConversationTurn[]): number {
  return turns.reduce(
    (latest, turn) => Math.max(latest, Number(turn.ordinal)),
    -1,
  );
}

function mergeTemporalTurns(
  current: Message[],
  incoming: ConversationTurn[],
): Message[] {
  const existing = new Set(
    current.map((message) => message.turnId).filter(Boolean),
  );
  const additions = incoming
    .filter((turn) => !existing.has(turn.id))
    .sort((left, right) => left.ordinal - right.ordinal)
    .map(messageFromTurn);
  return additions.length ? [...current, ...additions] : current;
}

function temporalTurnLabel(triggerKind?: string | null): string {
  if (!triggerKind || triggerKind === "user_turn") return "";
  if (triggerKind === "presence_open") return "self-initiated on presence";
  if (triggerKind === "assistant_completed") return "self-initiated continuation";
  if (triggerKind === "timer") return "self-initiated after reflection";
  if (triggerKind === "reflection") return "self-initiated from working note";
  if (triggerKind === "runtime_recovery") return "runtime recovery";
  return triggerKind.replaceAll("_", " ");
}

function relativeWakeLabel(value: string): string {
  const milliseconds = new Date(value).getTime() - Date.now();
  if (!Number.isFinite(milliseconds) || milliseconds <= 1_000) return "now";
  const seconds = Math.ceil(milliseconds / 1_000);
  if (seconds < 60) return `in about ${seconds}s`;
  const minutes = Math.ceil(seconds / 60);
  return `in about ${minutes}m`;
}

function calculateLiveContextUsage(
  messages: Message[],
  input: string,
  baseline: ContextUsage | null,
): {
  words: number;
  tokens: number;
  budget: number;
  percent: number;
  state: ContextUsage["state"];
} {
  const conversationMessages = messages.filter(
    (message) => message.role === "user" || message.role === "assistant",
  );
  const words =
    conversationMessages.reduce(
      (total, message) => total + wordCount(contextContent(message)),
      0,
    ) + wordCount(input);
  const conversationTokens = conversationMessages.reduce(
    (total, message) => total + 4 + estimateTokens(contextContent(message)),
    0,
  );
  const fixedTokens = baseline
    ? Math.max(
        0,
        baseline.estimatedTotalInputTokens -
          baseline.includedConversationTokensEstimate,
      )
    : 0;
  const draftTokens = input.trim()
    ? Math.max(0, estimateTokens(input) - 1)
    : 0;
  const tokens = fixedTokens + conversationTokens + draftTokens;
  const budget = baseline?.inputBudgetTokens ?? 0;
  const percent = budget ? (tokens / budget) * 100 : 0;
  const state =
    (baseline?.historyTurnsDropped ?? 0) > 0
      ? "history_dropped"
      : percent >= 80
        ? "start_new"
        : percent >= 60
          ? "consider_new"
          : "comfortable";
  return { words, tokens, budget, percent, state };
}

function contextContent(message: Message): string {
  if (
    message.role === "assistant" &&
    message.heardThrough !== null &&
    message.heardThrough !== undefined
  ) {
    return message.content.slice(0, message.heardThrough);
  }
  return message.content;
}

function estimateTokens(text: string): number {
  return Math.max(1, Math.ceil(new TextEncoder().encode(text).length / 4));
}

function wordCount(text: string): number {
  const trimmed = text.trim();
  return trimmed ? trimmed.split(/\s+/u).length : 0;
}

function compactNumber(value: number): string {
  if (value < 1_000) return value.toLocaleString();
  if (value < 1_000_000) {
    return `${(value / 1_000).toFixed(value >= 10_000 ? 0 : 1)}k`;
  }
  return `${(value / 1_000_000).toFixed(1)}m`;
}

function generationPhaseLabel(phase: string | null): string {
  switch (phase) {
    case "context":
      return "Maya is reading the conversation…";
    case "routing":
      return "Maya is deciding how to answer…";
    case "brain":
      return "Maya is thinking…";
    case "retrieval":
      return "Maya is searching the web…";
    case "reasoning":
      return "Maya is reasoning…";
    case "tool":
      return "Maya is working with memory or settings…";
    case "streaming":
      return "Maya is writing…";
    case "cancelling":
      return "Stopping Maya’s response…";
    default:
      return "Maya received your message…";
  }
}

function formatConversationDate(value: string): string {
  const date = new Date(value);
  const today = new Date();
  const sameDay = date.toDateString() === today.toDateString();
  return sameDay
    ? date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
    : date.toLocaleDateString([], { month: "short", day: "numeric" });
}

function formatTimestamp(value: string): string {
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(value));
}

function backgroundRunStatusLabel(run: BackgroundRun): string {
  if (backgroundGraphMappingFailed(run)) {
    return "error · mapping failed";
  }
  if (backgroundGraphAdjudicationFailed(run)) {
    return "error · adjudication failed";
  }
  if (run.status !== "completed") return run.status;
  if (run.result?.outcome === "invalid_note_skipped") {
    return "completed · note skipped";
  }
  return run.status;
}

function backgroundRunVisualStatus(run: BackgroundRun): string {
  return backgroundGraphMappingFailed(run) ||
    backgroundGraphAdjudicationFailed(run)
    ? "error"
    : run.status;
}

function backgroundGraphMappingFailed(run: BackgroundRun): boolean {
  const graphMapping = run.result?.graphMapping;
  return Boolean(
    graphMapping &&
      typeof graphMapping === "object" &&
      "status" in graphMapping &&
      graphMapping.status === "failed",
  );
}

function backgroundGraphAdjudicationFailed(run: BackgroundRun): boolean {
  const graphAdjudication = run.result?.graphAdjudication;
  return Boolean(
    graphAdjudication &&
      typeof graphAdjudication === "object" &&
      "outcome" in graphAdjudication &&
      graphAdjudication.outcome === "failed",
  );
}

type MeditationLiveProgress = {
  title: string;
  buttonLabel: string;
  detail: string;
  next: string;
  checkpoint: string | null;
  completed: number;
  total: number;
  analyzedMemories: number;
  selectedMemories: number;
  failed: number;
  elapsedMs: number;
};

function meditationRecord(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function meditationLiveProgress(
  activeRun: BackgroundRun | undefined,
  reports: Array<Record<string, unknown>>,
): MeditationLiveProgress | null {
  if (!activeRun) return null;
  const elapsedMs = Math.max(
    0,
    Date.now() -
      Date.parse(activeRun.startedAt ?? activeRun.createdAt ?? new Date().toISOString()),
  );
  const selectedMemories = Array.isArray(activeRun.input.acceptedMemories)
    ? activeRun.input.acceptedMemories.length
    : 0;
  const activeReport =
    reports.find((report) =>
      ["draft", "applying"].includes(String(report.status ?? "")),
    ) ?? null;
  const digest = meditationRecord(activeReport?.changeDigest);
  const batches = Array.isArray(digest?.batches)
    ? digest.batches
        .map(meditationRecord)
        .filter((item): item is Record<string, unknown> => item !== null)
    : [];
  const extraction = batches.filter(
    (item) => item.phase === "claim_extraction",
  );
  const completedExtractions = extraction.filter(
    (item) => item.status === "complete",
  );
  const extractionTotal = extraction.reduce(
    (maximum, item) => Math.max(maximum, Number(item.batchCount ?? 0)),
    0,
  );
  const analyzedMemories = completedExtractions.reduce(
    (total, item) => total + Number(item.memoryCount ?? 0),
    0,
  );
  const failedExtractions = extraction.filter(
    (item) => item.status === "failed",
  ).length;
  const lastReceipt = batches.at(-1) ?? null;
  const checkpoint =
    typeof lastReceipt?.summary === "string" && lastReceipt.summary.trim()
      ? lastReceipt.summary.trim()
      : null;
  const outerPhase = String(activeRun.result?.phase ?? "");

  if (
    outerPhase === "meditation" &&
    extractionTotal > 0 &&
    extraction.length < extractionTotal
  ) {
    const inFlight = Math.min(extraction.length + 1, extractionTotal);
    return {
      title: `Extracting atomic claims · batch ${inFlight} in flight`,
      buttonLabel: `Extracting claims · ${extraction.length}/${extractionTotal}`,
      detail: `${analyzedMemories} memory versions checkpointed · ${failedExtractions} failed`,
      next: "Next: global cross-memory linkage, then evidence adjudication and reversible application.",
      checkpoint,
      completed: extraction.length,
      total: extractionTotal,
      analyzedMemories,
      selectedMemories,
      failed: failedExtractions,
      elapsedMs,
    };
  }

  const linkage = batches.find((item) => item.phase === "global_linkage");
  if (outerPhase === "meditation" && extractionTotal > 0 && !linkage) {
    return {
      title: "Linking claims across the complete memory corpus",
      buttonLabel: "Linking extracted claims…",
      detail: `${analyzedMemories} memory versions extracted across ${extractionTotal} batches · ${failedExtractions} failed`,
      next: "Next: evidence groups will be adjudicated and valid reversible changes applied.",
      checkpoint,
      completed: extractionTotal,
      total: extractionTotal,
      analyzedMemories,
      selectedMemories,
      failed: failedExtractions,
      elapsedMs,
    };
  }

  if (outerPhase === "meditation" && linkage) {
    const evidence = batches.filter(
      (item) => item.phase === "evidence_adjudication",
    );
    const evidenceTotal = Math.max(
      Number(linkage.actionGroupCount ?? 0),
      ...evidence.map((item) => Number(item.groupCount ?? 0)),
    );
    const evidenceComplete = evidence.filter((item) =>
      ["complete", "partial", "failed", "repair_pending", "unresolved"].includes(
        String(item.status ?? ""),
      ),
    ).length;
    const repair = batches.find((item) => item.phase === "evidence_repair");
    if (repair && String(repair.status ?? "") === "running") {
      const repairGroups = Number(repair.groupCount ?? 0);
      return {
        title: `Repairing ${repairGroups} invalid evidence proposal${
          repairGroups === 1 ? "" : "s"
        }`,
        buttonLabel: "Repairing evidence proposals…",
        detail: `${analyzedMemories} memories extracted · ${evidenceTotal} evidence groups adjudicated · ${repairGroups} queued for one correction sweep`,
        next: "Each corrected group will be revalidated and applied independently.",
        checkpoint,
        completed: evidenceTotal,
        total: evidenceTotal || 1,
        analyzedMemories,
        selectedMemories,
        failed: failedExtractions,
        elapsedMs,
      };
    }
    const inFlight =
      evidenceTotal > 0 ? Math.min(evidenceComplete + 1, evidenceTotal) : 0;
    return {
      title:
        evidenceTotal > 0
          ? `Adjudicating evidence · group ${inFlight} of ${evidenceTotal}`
          : "Applying corpus maintenance receipts",
      buttonLabel:
        evidenceTotal > 0
          ? `Adjudicating evidence · ${evidenceComplete}/${evidenceTotal}`
          : "Applying Meditation changes…",
      detail: `${analyzedMemories} memories extracted · ${Number(
        linkage.clusterCount ?? 0,
      )} evidence clusters · ${evidenceComplete} groups checkpointed`,
      next: "Each group is applied atomically; failed groups remain auditable and do not receive tread.",
      checkpoint,
      completed: evidenceComplete,
      total: evidenceTotal || 1,
      analyzedMemories,
      selectedMemories,
      failed:
        failedExtractions +
        evidence.filter((item) =>
          ["failed", "unresolved"].includes(String(item.status ?? "")),
        ).length,
      elapsedMs,
    };
  }

  return {
    title:
      outerPhase === "graph_mapping"
        ? "Mapping accepted memory relationships"
        : outerPhase === "graph_adjudication"
          ? "Adjudicating mapped relationships"
          : "Preparing the Meditation corpus",
    buttonLabel:
      outerPhase === "graph_mapping"
        ? "Mapping relationships…"
        : outerPhase === "graph_adjudication"
          ? "Adjudicating relationships…"
          : "Preparing Meditation…",
    detail: "Waiting for the next durable phase checkpoint.",
    next: "Progress appears here after each complete provider response.",
    checkpoint: null,
    completed: 0,
    total: 1,
    analyzedMemories: 0,
    selectedMemories,
    failed: 0,
    elapsedMs,
  };
}

function MeditationPanel({
  state,
  run,
  refresh,
  queueFocus,
  decideReviewItem,
}: {
  state: MeditationState;
  run: () => Promise<void>;
  refresh: () => Promise<void>;
  queueFocus: (
    question: string,
    rationale: string,
    priority: number,
  ) => Promise<void>;
  decideReviewItem: (
    id: string,
    decision: MeditationReviewDecision,
    rationale: string,
  ) => Promise<void>;
}) {
  const [running, setRunning] = useState(false);
  const [queuing, setQueuing] = useState(false);
  const [decidingId, setDecidingId] = useState<string | null>(null);
  const [reviewRationales, setReviewRationales] = useState<
    Record<string, string>
  >({});
  const [question, setQuestion] = useState("");
  const [rationale, setRationale] = useState("");
  const [priority, setPriority] = useState(0);
  const [localError, setLocalError] = useState<string | null>(null);
  const recentRuns = state.recentRuns ?? [];
  const queue = state.queue ?? [];
  const notes = state.notes ?? [];
  const actionReceipts = state.recentActionReceipts ?? [];
  const reports = state.reports ?? [];
  const recentChanges = state.recentChanges ?? [];
  const reviewItems = [...(state.reviewItems ?? [])].sort(
    (left, right) => Number(Boolean(right.urgent)) - Number(Boolean(left.urgent)),
  );
  const provider: MeditationProviderStatus =
    state.provider ?? state.maintenanceProvider ?? {};
  const restartRequired = state.compatibility?.restartRequired === true;
  const mutationsAllowed = state.compatibility?.mutationsAllowed !== false;
  const compatibilityMessage =
    state.compatibility?.message ?? MEDITATION_RESTART_REQUIRED_MESSAGE;
  const activeRun = recentRuns.find((item) => item.status === "running");
  const runActive = running || Boolean(activeRun);
  const liveProgress = meditationLiveProgress(activeRun, reports);
  const intake = {
    queued: state.intake?.queued ?? state.reviewBacklog ?? 0,
    running: state.intake?.running ?? (activeRun ? 1 : 0),
    retryPending: state.intake?.retryPending ?? 0,
    applied: state.intake?.applied ?? 0,
    held: state.intake?.held ?? 0,
    superseded: state.intake?.superseded ?? 0,
  };

  useEffect(() => {
    if (!runActive) return;
    const poll = window.setInterval(() => {
      void refresh();
    }, 2_000);
    return () => window.clearInterval(poll);
  }, [refresh, runActive]);

  const runningLabel = (() => {
    if (!mutationsAllowed) return "Backend restart required";
    if (!runActive) return "Meditate now";
    if (!activeRun) return "Starting Meditation…";
    if (liveProgress) return liveProgress.buttonLabel;
    const phase = String(activeRun.result?.phase ?? "");
    if (phase === "graph_adjudication") {
      const processed = Number(
        activeRun.result?.processedCandidateCount ?? 0,
      );
      const generated = Number(
        activeRun.result?.generatedCandidateCount ?? 0,
      );
      return `Adjudicating relationships · ${processed}/${generated}`;
    }
    if (phase === "corpus_hygiene") {
      return activeRun.result?.operation === "awaiting_correction"
        ? "Repairing Meditation report…"
        : "Reflecting across memory and self…";
    }
    if (phase === "graph_mapping") {
      return "Mapping accepted memory relationships…";
    }
    if (activeRun.kind === "reflection") {
      return "Maintaining memory and self…";
    }
    const reviewed = Number(activeRun.result?.reviewedCount ?? 0);
    const boundary =
      activeRun.result?.intakeBoundary &&
      typeof activeRun.result.intakeBoundary === "object"
        ? Number(
            (
              activeRun.result.intakeBoundary as Record<string, unknown>
            ).memoryCount ?? 0,
          )
        : 0;
    return boundary
      ? `Reviewing memories · ${reviewed}/${boundary}`
      : "Draining memory intake…";
  })();

  async function runFullCycle() {
    if (!mutationsAllowed) return;
    setRunning(true);
    setLocalError(null);
    try {
      await run();
    } catch (caught) {
      setLocalError(String(caught));
    } finally {
      setRunning(false);
    }
  }

  async function decide(
    item: MeditationReviewItem,
    decision: MeditationReviewDecision,
  ) {
    if (!mutationsAllowed) return;
    setDecidingId(item.id);
    setLocalError(null);
    try {
      await decideReviewItem(
        item.id,
        decision,
        reviewRationales[item.id]?.trim() ?? "",
      );
    } catch (caught) {
      setLocalError(String(caught));
    } finally {
      setDecidingId(null);
    }
  }

  async function decideRecentChange(
    change: MeditationRecentChange,
    decision: "rollback" | "reconsider",
  ) {
    if (!mutationsAllowed) return;
    setDecidingId(change.id);
    setLocalError(null);
    try {
      await decideReviewItem(change.id, decision, "");
    } catch (caught) {
      setLocalError(String(caught));
    } finally {
      setDecidingId(null);
    }
  }

  async function submitFocus(event: FormEvent) {
    event.preventDefault();
    if (!mutationsAllowed) return;
    const normalizedQuestion = question.trim();
    if (!normalizedQuestion) return;
    setQueuing(true);
    setLocalError(null);
    try {
      await queueFocus(normalizedQuestion, rationale.trim(), priority);
      setQuestion("");
      setRationale("");
      setPriority(0);
    } catch (caught) {
      setLocalError(String(caught));
    } finally {
      setQueuing(false);
    }
  }

  return (
    <section className="background-workspace">
      <header className="background-overview">
        <div>
          <span className="eyebrow">Maya Meditation</span>
          <h3>Memory and self-maintenance between conversations</h3>
          <p>
            Rolling intake keeps durable details from being lost inside a larger
            conversation. During a full Meditation, Maya can inspect evidence,
            reorganize memory, maintain the graph and configuration, and apply
            reversible changes. Important or uncertain choices rise here for
            review.
          </p>
          <small className="meditation-provider">
            Maintenance provider:{" "}
            {restartRequired
              ? "unavailable until backend restart"
              : provider.model ?? provider.provider ?? "DeepSeek"}
            {provider.configured === false ? " · not configured" : ""}
            {provider.status ? ` · ${provider.status}` : ""}
          </small>
          {provider.error && (
            <small className="meditation-provider danger">{provider.error}</small>
          )}
          {state.maintenanceSpend && (
            <MaintenanceSpendDetails spend={state.maintenanceSpend} />
          )}
        </div>
        <button
          className="primary background-run-button"
          disabled={
            !mutationsAllowed ||
            runActive ||
            Boolean(state.interactiveWorkActive)
          }
          onClick={() => void runFullCycle()}
          title={
            restartRequired
              ? compatibilityMessage
              : state.interactiveWorkActive
              ? "Wait for foreground conversation work to finish."
              : "Run a full DeepSeek Meditation cycle."
          }
        >
          {runningLabel}
        </button>
      </header>

      {runActive && liveProgress && (
        <section className="meditation-live-progress" aria-live="polite">
          <header>
            <div>
              <span className="eyebrow">Live Meditation status</span>
              <strong>{liveProgress.title}</strong>
            </div>
            <b>{formatMappingElapsed(liveProgress.elapsedMs)} elapsed</b>
          </header>
          <div
            className="meditation-progress-track"
            role="progressbar"
            aria-label={liveProgress.title}
            aria-valuemin={0}
            aria-valuemax={liveProgress.total}
            aria-valuenow={liveProgress.completed}
          >
            <i
              style={{
                width: `${Math.min(
                  100,
                  Math.max(
                    3,
                    (liveProgress.completed / liveProgress.total) * 100,
                  ),
                )}%`,
              }}
            />
          </div>
          <div className="meditation-progress-copy">
            <p>{liveProgress.detail}</p>
            <small>{liveProgress.next}</small>
          </div>
          {liveProgress.checkpoint && (
            <details>
              <summary>Latest durable checkpoint</summary>
              <p>{liveProgress.checkpoint}</p>
            </details>
          )}
        </section>
      )}

      {restartRequired && (
        <div
          className="error-banner meditation-restart-required"
          role="alert"
        >
          <span>{compatibilityMessage}</span>
        </div>
      )}
      {localError && <div className="error-banner">{localError}</div>}

      <div className="background-stats">
        <div>
          <strong>{intake.queued + intake.running}</strong>
          <span>Intake queued or running</span>
          <small>
            {intake.queued} queued · {intake.running} running
          </small>
        </div>
        <div>
          <strong>{intake.retryPending}</strong>
          <span>Durable retries pending</span>
        </div>
        <div>
          <strong>{intake.applied}</strong>
          <span>Intake changes applied</span>
          <small>{intake.superseded} superseded</small>
        </div>
        <div>
          <strong>{intake.held}</strong>
          <span>Intake changes held</span>
          <small>{reviewItems.filter((item) => item.urgent).length} urgent</small>
        </div>
      </div>

      <div className="background-grid">
        <section className="background-card background-runs">
          <div className="background-card-heading">
            <div>
              <span className="eyebrow">Activity log</span>
              <h3>Recent Meditation work</h3>
            </div>
            {state.currentSlotKey && (
              <small>Current slot {formatTimestamp(state.currentSlotKey)}</small>
            )}
          </div>
          {recentRuns.length === 0 ? (
            <p className="muted">No Meditation run has been recorded yet.</p>
          ) : (
            <div className="background-run-list">
              {recentRuns.map((item) => (
                <details className="background-run" key={item.id}>
                  <summary>
                    <i
                      className={`run-status ${backgroundRunVisualStatus(item)}`}
                    />
                    <span>
                      <strong>
                        {item.kind === "memory_review"
                          ? "Memory review"
                          : "Full Meditation"}
                      </strong>
                      <small>
                        {formatTimestamp(item.createdAt)} · attempt{" "}
                        {item.attemptNo}
                      </small>
                    </span>
                    <b>{backgroundRunStatusLabel(item)}</b>
                  </summary>
                  <div className="background-run-body">
                    {item.error && (
                      <p className="background-run-error">{item.error}</p>
                    )}
                    {item.result?.outcome === "invalid_note_skipped" && (
                      <p className="background-run-error">
                        The provider could not produce a valid evidence-bound
                        report after one correction. No report was retained;
                        embedding and relationship maintenance continued.
                      </p>
                    )}
                    {backgroundGraphMappingFailed(item) && (
                      <p className="background-run-error">
                        Phase 2 failed because relationship mapping did not
                        finish. The Meditation and embedding receipts were
                        retained, and the run remains retryable. Expand Output
                        for the mapping run ID and provider error.
                      </p>
                    )}
                    {backgroundGraphAdjudicationFailed(item) && (
                      <p className="background-run-error">
                        Phase 2 failed during fresh critical adjudication. The
                        mapping receipt and generated candidates were retained;
                        candidates remain pending and auditable, and no
                        relationship was accepted without review.
                      </p>
                    )}
                    <label>
                      Output
                      <pre>
                        {JSON.stringify(
                          item.result ?? {
                            status: item.status,
                            error: item.error,
                          },
                          null,
                          2,
                        )}
                      </pre>
                    </label>
                    <details>
                      <summary>Input snapshot and provenance</summary>
                      <pre>{JSON.stringify(item.input, null, 2)}</pre>
                    </details>
                    <small className="hash">
                      snapshot {item.inputSnapshotHash || "not captured"}
                    </small>
                  </div>
                </details>
              ))}
            </div>
          )}
        </section>

        <aside className="background-side">
          <form className="background-card focus-form" onSubmit={submitFocus}>
            <span className="eyebrow">Optional focus</span>
            <h3>Give Maya something to sit with</h3>
            <p>
              A focus guides the next Meditation’s attention but is not itself
              treated as evidence.
            </p>
            <label>
              Question
              <textarea
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder="What tension or pattern should Maya examine?"
                rows={4}
                maxLength={2000}
                disabled={!mutationsAllowed}
              />
            </label>
            <label>
              Why now
              <textarea
                value={rationale}
                onChange={(event) => setRationale(event.target.value)}
                placeholder="Optional context for prioritization"
                rows={3}
                maxLength={2000}
                disabled={!mutationsAllowed}
              />
            </label>
            <label>
              Priority
              <input
                type="number"
                min={-10}
                max={10}
                value={priority}
                onChange={(event) => setPriority(Number(event.target.value))}
                disabled={!mutationsAllowed}
              />
            </label>
            <button
              className="primary"
              disabled={
                !mutationsAllowed || queuing || question.trim().length < 3
              }
            >
              {queuing ? "Queuing…" : "Queue focus"}
            </button>
          </form>

          <section className="background-card">
            <span className="eyebrow">Focus queue</span>
            <h3>{queue.length} recorded questions</h3>
            <div className="focus-queue">
              {queue.length === 0 ? (
                <p className="muted">No focus question is queued.</p>
              ) : (
                queue.map((item) => (
                  <article key={item.id}>
                    <div>
                      <b>{item.status}</b>
                      <small>priority {item.priority}</small>
                    </div>
                    <p>{item.question}</p>
                    {item.rationale && <small>{item.rationale}</small>}
                  </article>
                ))
              )}
            </div>
          </section>
        </aside>
      </div>

      <section className="background-card meditation-review">
        <div className="background-card-heading">
          <div>
            <span className="eyebrow">User review</span>
            <h3>Important Meditation decisions</h3>
          </div>
          <small>
            {reviewItems.filter((item) => item.urgent).length} urgent ·{" "}
            {reviewItems.length} visible
          </small>
        </div>
        {reviewItems.length === 0 ? (
          <p className="muted">
            Nothing currently needs your attention. Routine reversible changes
            remain visible in the activity log.
          </p>
        ) : (
          <div className="meditation-review-list">
            {reviewItems.map((item) => (
              <article className={item.urgent ? "urgent" : ""} key={item.id}>
                <header>
                  <div>
                    <span className="eyebrow">
                      {item.domain ?? "maintenance"}
                    </span>
                    <h4>{item.summary ?? "Meditation change"}</h4>
                  </div>
                  <div className="meditation-review-badges">
                    {item.urgent && <b>urgent</b>}
                    <span>{item.state ?? item.disposition ?? "review"}</span>
                  </div>
                </header>
                {item.rationale && <p>{item.rationale}</p>}
                {item.action !== undefined && (
                  <details>
                    <summary>Proposed action</summary>
                    <pre>
                      {typeof item.action === "string"
                        ? item.action
                        : JSON.stringify(item.action, null, 2)}
                    </pre>
                  </details>
                )}
                <label>
                  Review note
                  <textarea
                    rows={2}
                    value={reviewRationales[item.id] ?? ""}
                    onChange={(event) =>
                      setReviewRationales((current) => ({
                        ...current,
                        [item.id]: event.target.value,
                      }))
                    }
                    placeholder="Optional rationale for Maya’s audit trail"
                    disabled={!mutationsAllowed}
                  />
                </label>
                <footer>
                  {item.createdAt && <small>{formatTimestamp(item.createdAt)}</small>}
                  <div>
                    {(
                      [
                        ["approve", "Approve"],
                        ["reject", "Reject"],
                        ["rollback", "Rollback"],
                        ["reconsider", "Reconsider"],
                      ] as Array<[MeditationReviewDecision, string]>
                    ).map(([decision, label]) => (
                      <button
                        className={
                          decision === "approve"
                            ? "primary"
                            : decision === "rollback"
                              ? "danger-button"
                              : "ghost"
                        }
                        disabled={!mutationsAllowed || decidingId !== null}
                        key={decision}
                        onClick={() => void decide(item, decision)}
                      >
                        {decidingId === item.id ? "Recording…" : label}
                      </button>
                    ))}
                  </div>
                </footer>
              </article>
            ))}
          </div>
        )}
      </section>

      <section className="background-card meditation-review">
        <div className="background-card-heading">
          <div>
            <span className="eyebrow">Reversible history</span>
            <h3>Recent autonomous changes</h3>
          </div>
          <small>{recentChanges.length} retained receipts</small>
        </div>
        {recentChanges.length === 0 ? (
          <p className="muted">No autonomous memory change has applied yet.</p>
        ) : (
          <div className="meditation-review-list">
            {recentChanges.map((change) => (
              <article key={`${change.kind}:${change.id}`}>
                <header>
                  <div>
                    <span className="eyebrow">{change.kind}</span>
                    <h4>{change.summary ?? "Autonomous maintenance change"}</h4>
                  </div>
                  <div className="meditation-review-badges">
                    <span>{change.state}</span>
                  </div>
                </header>
                {change.rationale && <p>{change.rationale}</p>}
                {change.action !== undefined && (
                  <details>
                    <summary>Applied action</summary>
                    <pre>{JSON.stringify(change.action, null, 2)}</pre>
                  </details>
                )}
                <footer>
                  <small>
                    {formatTimestamp(
                      change.appliedAt ?? change.createdAt ?? "",
                    )}
                  </small>
                  {change.canRollback && (
                    <div>
                      <button
                        className="danger-button"
                        disabled={!mutationsAllowed || decidingId !== null}
                        onClick={() =>
                          void decideRecentChange(change, "rollback")
                        }
                      >
                        {decidingId === change.id ? "Recording…" : "Rollback"}
                      </button>
                      <button
                        className="ghost"
                        disabled={!mutationsAllowed || decidingId !== null}
                        onClick={() =>
                          void decideRecentChange(change, "reconsider")
                        }
                      >
                        Reconsider
                      </button>
                    </div>
                  )}
                </footer>
              </article>
            ))}
          </div>
        )}
      </section>

      <section className="background-card hygiene-reports">
        <div className="background-card-heading">
          <div>
            <span className="eyebrow">Maya’s reflection</span>
            <h3>Durable Meditation reports</h3>
          </div>
          <small>Reflection plus structured change digest</small>
        </div>
        {reports.length === 0 && notes.length === 0 ? (
          <p className="muted">
            No full Meditation has produced a report yet. No-op work remains
            visible in the activity log.
          </p>
        ) : reports.length > 0 ? (
          <div className="meditation-report-list">
            {reports.map((report) => (
              <article key={report.id}>
                <header>
                  <div>
                    <span className="eyebrow">Reflection</span>
                    {report.createdAt && (
                      <small>{formatTimestamp(report.createdAt)}</small>
                    )}
                  </div>
                  {report.changeSetId && (
                    <b className="hash">change set {report.changeSetId}</b>
                  )}
                </header>
                {report.reflection ? (
                  <div className="meditation-reflection markdown">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {report.reflection}
                    </ReactMarkdown>
                  </div>
                ) : (
                  <p className="muted">No narrative reflection was recorded.</p>
                )}
                {report.summary && (
                  <details>
                    <summary>Structured change digest</summary>
                    <div className="meditation-digest markdown">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {report.summary}
                      </ReactMarkdown>
                    </div>
                  </details>
                )}
              </article>
            ))}
          </div>
        ) : (
          <>
            <p className="muted">
              Legacy hygiene notes from before Meditation remain visible below.
            </p>
          <div className="hygiene-note-grid">
            {notes.map((note) => (
              <article className={note.expired ? "expired" : ""} key={note.id}>
                <header>
                  <div>
                    <h4>{note.topic}</h4>
                    <small>{formatTimestamp(note.createdAt)}</small>
                  </div>
                  <b>{Math.round(note.confidence * 100)}% confidence</b>
                </header>
                <p>{note.content}</p>
                <details>
                  <summary>Counterargument</summary>
                  <p>{note.counterargument}</p>
                </details>
                {note.openQuestion && (
                  <p className="hygiene-open-question">
                    <strong>Open question:</strong> {note.openQuestion}
                  </p>
                )}
                <footer>
                  <span>{note.effectiveLifecycle}</span>
                  <span>{note.evidenceRefs.join(" · ")}</span>
                  <span>expires {formatTimestamp(note.expiresAt)}</span>
                </footer>
              </article>
            ))}
          </div>
          </>
        )}
      </section>

      <section className="background-card action-ledger">
        <div className="background-card-heading">
          <div>
            <span className="eyebrow">Action integrity</span>
            <h3>Recent runtime receipts</h3>
          </div>
          <small>Prose alone never appears here</small>
        </div>
        {actionReceipts.length === 0 ? (
          <p className="muted">No state-changing tool receipt has been recorded.</p>
        ) : (
          <div className="action-ledger-list">
            {actionReceipts.map((receipt) => (
              <article key={receipt.id}>
                <i
                  className={
                    receipt.status === "failed"
                      ? "receipt-dot failed"
                      : "receipt-dot"
                  }
                />
                <div>
                  <strong>{receipt.summary}</strong>
                  <small>
                    {receipt.actionKind} · {formatTimestamp(receipt.createdAt)}
                  </small>
                </div>
                <b>{receipt.status}</b>
              </article>
            ))}
          </div>
        )}
      </section>
    </section>
  );
}

function MemoryPanel({
  memories,
  meditationReviewItems,
  openMeditation,
  act,
  review,
  purge,
  purgeAll,
}: {
  memories: Memory[];
  meditationReviewItems: MeditationReviewItem[];
  openMeditation: () => void;
  act: (id: string, action: "soft-delete" | "restore") => Promise<void>;
  review: (
    id: string,
    state: Memory["reviewState"],
    rationale: string,
  ) => Promise<void>;
  purge: (id: string) => Promise<void>;
  purgeAll: () => Promise<void>;
}) {
  const [view, setView] = useState<"graph" | "ledger">("graph");
  const [filter, setFilter] = useState<
    "all" | "soft_deleted" | "meditation_review" | Memory["reviewState"]
  >("all");
  const [query, setQuery] = useState("");
  const [purgingTrash, setPurgingTrash] = useState(false);
  const pendingMeditationByMemory = useMemo(() => {
    const grouped = new Map<string, MeditationReviewItem[]>();
    for (const item of meditationReviewItems) {
      const memoryId = meditationReviewMemoryId(item);
      if (!memoryId || item.state === "resolved") continue;
      const current = grouped.get(memoryId) ?? [];
      current.push(item);
      grouped.set(memoryId, current);
    }
    return grouped;
  }, [meditationReviewItems]);
  const counts = useMemo(
    () => ({
      all: memories.length,
      unreviewed: memories.filter(
        (memory) => memory.reviewState === "unreviewed",
      ).length,
      accepted: memories.filter((memory) => memory.reviewState === "accepted")
        .length,
      unsure: memories.filter((memory) => memory.reviewState === "unsure")
        .length,
      disputed: memories.filter((memory) => memory.reviewState === "disputed")
        .length,
      rejected: memories.filter((memory) => memory.reviewState === "rejected")
        .length,
      soft_deleted: memories.filter(
        (memory) => memory.lifecycle === "soft_deleted",
      ).length,
      meditation_review: pendingMeditationByMemory.size,
    }),
    [memories, pendingMeditationByMemory],
  );
  const visibleMemories = useMemo(() => {
    const normalizedQuery = query.trim().toLocaleLowerCase();
    return memories.filter((memory) => {
      if (filter === "soft_deleted" && memory.lifecycle !== "soft_deleted") {
        return false;
      }
      if (
        filter === "meditation_review" &&
        !pendingMeditationByMemory.has(memory.id)
      ) {
        return false;
      }
      if (
        filter !== "all" &&
        filter !== "soft_deleted" &&
        filter !== "meditation_review" &&
        memory.reviewState !== filter
      ) {
        return false;
      }
      if (!normalizedQuery) return true;
      return [
        memory.content,
        memory.kind,
        memory.importance,
        memory.reviewRationale ?? "",
        ...memory.sourceRefs,
        ...(pendingMeditationByMemory.get(memory.id) ?? []).flatMap((item) => [
          item.summary ?? "",
          item.rationale ?? "",
        ]),
      ].some((value) => value.toLocaleLowerCase().includes(normalizedQuery));
    });
  }, [filter, memories, pendingMeditationByMemory, query]);
  const filters: Array<{
    id:
      | "all"
      | "soft_deleted"
      | "meditation_review"
      | Memory["reviewState"];
    label: string;
  }> = [
    { id: "all", label: "All memories" },
    {
      id: "meditation_review",
      label: `Meditation review (${counts.meditation_review})`,
    },
    { id: "unreviewed", label: "Needs review" },
    { id: "unsure", label: "Unsure" },
    { id: "accepted", label: "Accepted" },
    { id: "disputed", label: "Disputed" },
    { id: "rejected", label: "Rejected" },
    { id: "soft_deleted", label: `Trash (${counts.soft_deleted})` },
  ];

  return (
    <section className="memory-workspace">
      <header className="memory-overview">
        <div className="memory-overview-copy">
          <span className="eyebrow">Memory ledger</span>
          <h3>{memories.length} retained memories</h3>
          <p>
            Accepted memories may steer Maya. Unreviewed records remain
            provisional; unsure records await autonomous reconsideration.
            Unsure, disputed, and rejected records stay in the ledger without
            entering conversational context.
          </p>
          {counts.meditation_review > 0 && (
            <button
              className="memory-meditation-summary"
              onClick={() => {
                setView("ledger");
                setFilter("meditation_review");
              }}
            >
              <strong>{counts.meditation_review}</strong>
              <span>
                {counts.meditation_review === 1 ? "memory has" : "memories have"}{" "}
                a pending Meditation decision
              </span>
            </button>
          )}
        </div>
        <div className="memory-stats" aria-label="Memory review summary">
          <div>
            <strong>{counts.unreviewed}</strong>
            <span>Needs review</span>
          </div>
          <div>
            <strong>{counts.accepted}</strong>
            <span>Accepted</span>
          </div>
          <div>
            <strong>{counts.unsure}</strong>
            <span>Unsure</span>
          </div>
          <div>
            <strong>{counts.disputed}</strong>
            <span>Disputed</span>
          </div>
          <div>
            <strong>{counts.rejected}</strong>
            <span>Rejected</span>
          </div>
          <div className={counts.meditation_review > 0 ? "attention" : ""}>
            <strong>{counts.meditation_review}</strong>
            <span>Meditation review</span>
          </div>
        </div>
      </header>

      <div className="memory-view-switch" aria-label="Memory view">
        <div>
          <span className="eyebrow">Explore memory</span>
          <small>
            Map reviewed relationships or inspect the underlying ledger records.
          </small>
        </div>
        <div className="segmented">
          <button
            className={view === "graph" ? "active" : ""}
            onClick={() => setView("graph")}
          >
            Relationship map
          </button>
          <button
            className={view === "ledger" ? "active" : ""}
            onClick={() => setView("ledger")}
          >
            Ledger
          </button>
        </div>
      </div>

      {view === "graph" ? (
        <MemoryGraphExplorer memories={memories} />
      ) : (
        <>
      <div className="memory-toolbar">
        <div className="memory-filters" aria-label="Filter memories">
          {filters.map((item) => (
            <button
              className={filter === item.id ? "active" : ""}
              key={item.id}
              onClick={() => setFilter(item.id)}
            >
              {item.label}
              <span>{counts[item.id]}</span>
            </button>
          ))}
        </div>
        <label className="memory-search">
          <span>Search</span>
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Content, rationale, or source…"
          />
        </label>
      </div>

      {filter === "soft_deleted" && counts.soft_deleted > 0 && (
        <div className="memory-trash-actions">
          <div>
            <strong>Trash contains {counts.soft_deleted} memories</strong>
            <span>
              Purging removes every version, review, consent row, and source link.
            </span>
          </div>
          <button
            className="danger-button"
            disabled={purgingTrash}
            onClick={async () => {
              const confirmation = window.prompt(
                "This cannot be undone. Type PURGE ALL TRASHED MEMORIES to continue.",
              );
              if (confirmation !== "PURGE ALL TRASHED MEMORIES") return;
              setPurgingTrash(true);
              try {
                await purgeAll();
              } finally {
                setPurgingTrash(false);
              }
            }}
          >
            {purgingTrash ? "Purging trash…" : "Purge all"}
          </button>
        </div>
      )}

      <div className="memory-result-summary">
        <strong>{visibleMemories.length}</strong>
        <span>
          {visibleMemories.length === 1 ? "memory" : "memories"} in this view
        </span>
      </div>

      {visibleMemories.length > 0 ? (
        <div className="memory-grid">
          {visibleMemories.map((memory) => (
            <MemoryCard
              memory={memory}
              meditationReviews={
                pendingMeditationByMemory.get(memory.id) ?? []
              }
              openMeditation={openMeditation}
              act={act}
              review={review}
              purge={purge}
              key={memory.id}
            />
          ))}
        </div>
      ) : (
        <div className="memory-empty">
          <h3>No memories match this view.</h3>
          <p>Change the review filter or clear the search.</p>
        </div>
      )}
        </>
      )}
    </section>
  );
}

const GRAPH_WIDTH = 920;
const GRAPH_HEIGHT = 620;

type GraphPoint = { x: number; y: number };

function mappingRunIsActive(run: MemoryGraphMappingRun): boolean {
  return run.status === "queued" || run.status === "running";
}

function primaryActiveMappingRun(
  runs: MemoryGraphMappingRun[],
): MemoryGraphMappingRun | null {
  return (
    runs.find((run) => run.status === "running") ??
    runs.find((run) => run.status === "queued") ??
    null
  );
}

function mappingPhaseLabel(phase: string): string {
  const normalized = phase.trim().replace(/[_-]+/g, " ");
  if (!normalized) return "Waiting for status";
  return normalized.replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function mappingElapsedMs(run: MemoryGraphMappingRun, now: number): number {
  if (run.elapsedMs !== null && !mappingRunIsActive(run)) {
    return Math.max(0, run.elapsedMs);
  }
  const anchor = Date.parse(run.startedAt ?? run.createdAt);
  return Number.isFinite(anchor) ? Math.max(0, now - anchor) : 0;
}

function formatMappingElapsed(milliseconds: number): string {
  const totalSeconds = Math.max(0, Math.floor(milliseconds / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  if (minutes < 1) return `${seconds}s`;
  const hours = Math.floor(minutes / 60);
  if (hours < 1) return `${minutes}m ${String(seconds).padStart(2, "0")}s`;
  return `${hours}h ${String(minutes % 60).padStart(2, "0")}m`;
}

function mappingCount(value: number | null): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

function upsertMappingRun(
  current: MemoryGraphMappingRun[],
  next: MemoryGraphMappingRun,
): MemoryGraphMappingRun[] {
  return [next, ...current.filter((run) => run.id !== next.id)]
    .sort((left, right) => Date.parse(right.createdAt) - Date.parse(left.createdAt))
    .slice(0, 12);
}

function mappingSkippedItems(run: MemoryGraphMappingRun): Array<{
  kind: string;
  index: number | null;
  reason: string;
  detail: string;
}> {
  const result = run.result;
  if (!result || typeof result !== "object") return [];
  const skipped = (result as { skipped?: unknown }).skipped;
  if (!Array.isArray(skipped)) return [];
  return skipped.flatMap((item) => {
    if (!item || typeof item !== "object") return [];
    const record = item as Record<string, unknown>;
    return [
      {
        kind: typeof record.kind === "string" ? record.kind : "proposal",
        index: typeof record.index === "number" ? record.index : null,
        reason:
          typeof record.reason === "string"
            ? record.reason
            : "Skipped during validation",
        detail: typeof record.detail === "string" ? record.detail : "",
      },
    ];
  });
}

function mappingMetricValue(value: unknown): string {
  if (typeof value === "number") return compactNumber(value);
  if (typeof value === "string" || typeof value === "boolean") {
    return String(value);
  }
  return JSON.stringify(value);
}

function MappingActivityPanel({
  runs,
  selectedRunId,
  loading,
  requestError,
  now,
  onSelect,
  onRefresh,
  onRetry,
}: {
  runs: MemoryGraphMappingRun[];
  selectedRunId: string | null;
  loading: boolean;
  requestError: string | null;
  now: number;
  onSelect: (runId: string) => void;
  onRefresh: () => void;
  onRetry: () => void;
}) {
  const selectedRun =
    runs.find((run) => run.id === selectedRunId) ?? runs[0] ?? null;
  const activeRun = primaryActiveMappingRun(runs);
  const elapsed = selectedRun ? mappingElapsedMs(selectedRun, now) : 0;
  const lastUpdateAt = selectedRun ? Date.parse(selectedRun.updatedAt) : NaN;
  const quietForMs =
    selectedRun && mappingRunIsActive(selectedRun) && Number.isFinite(lastUpdateAt)
      ? Math.max(0, now - lastUpdateAt)
      : 0;
  const skipped = selectedRun ? mappingSkippedItems(selectedRun) : [];
  const totalCreated = selectedRun
    ? mappingCount(selectedRun.totalCreatedCandidateCount) ||
      mappingCount(selectedRun.createdEntityCandidateCount) +
        mappingCount(selectedRun.createdAliasCandidateCount) +
        mappingCount(selectedRun.createdAboutCandidateCount) +
        mappingCount(selectedRun.createdCandidateCount)
    : 0;

  return (
    <section className="graph-mapping-activity" aria-label="Mapping activity">
      <header className="graph-mapping-activity-heading">
        <div>
          <span className="eyebrow">Mapping activity</span>
          <h3>
            {selectedRun
              ? selectedRun.status === "completed"
                ? "Relationship mapping completed"
                : selectedRun.status === "failed"
                  ? "Relationship mapping failed"
                  : selectedRun.status === "queued"
                    ? "Relationship mapping queued"
                    : "Relationship mapping in progress"
              : "Relationship mapping has not run yet"}
          </h3>
        </div>
        <button
          className="ghost graph-mapping-refresh"
          disabled={loading}
          onClick={onRefresh}
        >
          {loading ? "Checking…" : "Refresh status"}
        </button>
      </header>

      {runs.length > 0 && (
        <nav className="graph-mapping-runs" aria-label="Recent mapping runs">
          {runs.map((run) => (
            <button
              className={run.id === selectedRun?.id ? "active" : ""}
              aria-current={run.id === selectedRun?.id ? "true" : undefined}
              onClick={() => onSelect(run.id)}
              key={run.id}
            >
              <i className={`run-status ${run.status}`} />
              <span>
                <strong>
                  {mappingRunIsActive(run)
                    ? mappingPhaseLabel(run.phase)
                    : run.status}
                </strong>
                <small>
                  {formatTimestamp(run.createdAt)} · {run.trigger}
                </small>
              </span>
            </button>
          ))}
        </nav>
      )}

      {activeRun && selectedRun?.id !== activeRun.id && (
        <div className="graph-mapping-active-other">
          <span>
            A mapping run is active:{" "}
            <strong>{mappingPhaseLabel(activeRun.phase)}</strong> ·{" "}
            {formatMappingElapsed(mappingElapsedMs(activeRun, now))}
          </span>
          <button onClick={() => onSelect(activeRun.id)}>View live run</button>
        </div>
      )}

      {requestError && (
        <div className="graph-mapping-request-error" role="alert">
          <span>{requestError}</span>
          <button onClick={onRefresh}>Try status again</button>
        </div>
      )}

      {!selectedRun ? (
        <div className="graph-mapping-empty">
          <p>
            “Suggest links” starts a durable background job. Its phases, model
            request, validation, skipped proposals, and result remain visible
            here after a refresh.
          </p>
          <span>
            Proposed entities, aliases, ABOUT links, and semantic relationships
            remain unreviewed until a later review accepts them.
          </span>
        </div>
      ) : (
        <div className="graph-mapping-run-detail">
          <div className="graph-mapping-current">
            <span className="graph-mapping-live-status" role="status">
              Mapping status: {selectedRun.status}. Phase:{" "}
              {mappingPhaseLabel(selectedRun.phase)}. {selectedRun.phaseDetail}
            </span>
            <div>
              <span className={`graph-mapping-status ${selectedRun.status}`}>
                {selectedRun.status}
              </span>
              <strong>{mappingPhaseLabel(selectedRun.phase)}</strong>
              <b>{formatMappingElapsed(elapsed)} elapsed</b>
            </div>
            <p>
              {selectedRun.phaseDetail ||
                (selectedRun.status === "queued"
                  ? "Waiting for a mapping worker."
                  : "Waiting for the next mapping update.")}
            </p>
            <small>
              {selectedRun.provider || "Provider pending"}
              {" · "}
              {selectedRun.model || "model pending"}
              {" · "}
              {formatMappingElapsed(
                mappingCount(selectedRun.timeoutSeconds) * 1_000,
              )}{" "}
              provider timeout budget
              {" · "}
              started{" "}
              {formatTimestamp(selectedRun.startedAt ?? selectedRun.createdAt)}
              {selectedRun.trigger ? ` · ${selectedRun.trigger}` : ""}
            </small>
          </div>

          {mappingRunIsActive(selectedRun) && quietForMs >= 90_000 && (
            <div
              className={
                quietForMs >= 600_000
                  ? "graph-mapping-stale warning"
                  : "graph-mapping-stale"
              }
            >
              <strong>
                No new phase event for {formatMappingElapsed(quietForMs)}.
              </strong>
              <span>
                {quietForMs >= 600_000
                  ? "The job may be stalled. Refresh its status; the server will expose a provider timeout as a failed run that can be retried."
                  : "The provider is still generating its JSON bundle. Transport chunks may keep the connection active, but Maya does not expose partial proposals."}
              </span>
            </div>
          )}

          <dl className="graph-mapping-workload">
            <div>
              <dt>Memory selection</dt>
              <dd>
                {mappingCount(selectedRun.selectedMemoryCount)}
                <span> / {mappingCount(selectedRun.eligibleMemoryCount)} eligible</span>
              </dd>
            </div>
            <div>
              <dt>Evidence</dt>
              <dd>
                {mappingCount(selectedRun.evidenceVersionCount)}
                <span> version snapshots</span>
              </dd>
            </div>
            <div>
              <dt>Provider input</dt>
              <dd>
                {compactNumber(mappingCount(selectedRun.inputCharacters))}
                <span> characters</span>
              </dd>
            </div>
            <div>
              <dt>Existing catalog</dt>
              <dd>
                {mappingCount(selectedRun.existingEntityCount)}
                <span>
                  {" "}
                  entities · {mappingCount(selectedRun.existingAliasCount)} aliases
                </span>
              </dd>
            </div>
          </dl>

          <section className="graph-mapping-categories">
            <header>
              <div>
                <span>Proposal categories</span>
                <strong>
                  {mappingCount(selectedRun.providerProposalCount)} provider
                  proposals · {totalCreated} staged for adjudication
                </strong>
              </div>
              <small>Mapping never bypasses adjudication.</small>
            </header>
            <div>
              <span>
                <strong>
                  {mappingCount(selectedRun.createdEntityCandidateCount)}
                </strong>
                Entities
              </span>
              <span>
                <strong>
                  {mappingCount(selectedRun.createdAliasCandidateCount)}
                </strong>
                Aliases
              </span>
              <span>
                <strong>
                  {mappingCount(selectedRun.createdAboutCandidateCount)}
                </strong>
                ABOUT links
              </span>
              <span>
                <strong>{mappingCount(selectedRun.createdCandidateCount)}</strong>
                Semantic links
              </span>
              <span>
                <strong>{mappingCount(selectedRun.skippedCount)}</strong>
                Skipped
              </span>
            </div>
          </section>

          {mappingRunIsActive(selectedRun) && (
            <div className="graph-mapping-nonstream">
              <strong>
                The provider proposal becomes visible only as one complete JSON
                response.
              </strong>
              <p>
                Transport chunks can keep a long provider call alive, but
                partial proposals are never exposed or persisted. The timeline
                records selection, prompt construction, provider wait,
                validation, and persistence separately.
              </p>
            </div>
          )}

          {selectedRun.status === "failed" && (
            <div className="graph-mapping-failure" role="alert">
              <div>
                <strong>
                  {selectedRun.errorCode === "provider_timeout"
                    ? "The provider request timed out."
                    : selectedRun.errorCode === "provider_invalid_json"
                      ? "The provider response was not valid JSON."
                      : "This mapping run did not complete."}
                </strong>
                <p>{selectedRun.error || "No failure detail was recorded."}</p>
              </div>
              <button
                className="primary"
                disabled={Boolean(activeRun)}
                onClick={onRetry}
              >
                {activeRun ? "Another run is active" : "Retry mapping"}
              </button>
            </div>
          )}

          {selectedRun.status === "completed" && (
            <div className="graph-mapping-complete">
              <strong>
                {totalCreated > 0
                  ? `${totalCreated} candidates await automatic adjudication.`
                  : "No new evidence-supported candidates were retained."}
              </strong>
              <span>
                A full Meditation adjudicates these automatically; only ambiguous
                or high-impact decisions should surface for you.
              </span>
            </div>
          )}

          <section className="graph-mapping-timeline">
            <header>
              <strong>Phase timeline</strong>
              <span>{selectedRun.events.length} recorded events</span>
            </header>
            {selectedRun.events.length === 0 ? (
              <p>Waiting for the worker to record its first phase.</p>
            ) : (
              <ol>
                {selectedRun.events.map((event, index) => {
                  const metrics = Object.entries(event.metrics ?? {});
                  return (
                    <li key={event.id}>
                      <i
                        className={
                          index === selectedRun.events.length - 1 &&
                          mappingRunIsActive(selectedRun)
                            ? "active"
                            : ""
                        }
                      />
                      <div>
                        <header>
                          <strong>{mappingPhaseLabel(event.phase)}</strong>
                          <time dateTime={event.createdAt}>
                            {new Date(event.createdAt).toLocaleTimeString([], {
                              hour: "numeric",
                              minute: "2-digit",
                              second: "2-digit",
                            })}
                          </time>
                        </header>
                        <p>{event.detail}</p>
                        {metrics.length > 0 && (
                          <div className="graph-mapping-event-metrics">
                            {metrics.map(([key, value]) => (
                              <span key={key}>
                                {mappingPhaseLabel(key)}{" "}
                                <strong>{mappingMetricValue(value)}</strong>
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ol>
            )}
          </section>

          {(skipped.length > 0 || selectedRun.result) && (
            <div className="graph-mapping-disclosures">
              {skipped.length > 0 && (
                <details>
                  <summary>
                    Why {skipped.length}{" "}
                    {skipped.length === 1 ? "proposal was" : "proposals were"}{" "}
                    skipped
                  </summary>
                  <ul>
                    {skipped.map((item, index) => (
                      <li key={`${item.kind}-${item.index ?? index}-${index}`}>
                        <strong>
                          {mappingPhaseLabel(item.kind)}
                          {item.index === null ? "" : ` #${item.index + 1}`}
                        </strong>
                        <span>{item.reason}</span>
                        {item.detail && <small>{item.detail}</small>}
                      </li>
                    ))}
                  </ul>
                </details>
              )}
              {selectedRun.result && (
                <details>
                  <summary>Durable result summary JSON</summary>
                  <pre>{JSON.stringify(selectedRun.result, null, 2)}</pre>
                </details>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}

function MemoryGraphExplorer({ memories }: { memories: Memory[] }) {
  const [snapshot, setSnapshot] = useState<MemoryGraphSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [graphError, setGraphError] = useState<string | null>(null);
  const [isMobileGraph, setIsMobileGraph] = useState(() =>
    typeof window === "undefined"
      ? false
      : window.matchMedia("(max-width: 720px)").matches,
  );
  const [mobileGraphMode, setMobileGraphMode] = useState<"list" | "map">("list");
  const [query, setQuery] = useState("");
  const [nodeType, setNodeType] = useState("all");
  const [edgeFilter, setEdgeFilter] = useState<"all" | "accepted" | "candidate">(
    "all",
  );
  const [showIsolated, setShowIsolated] = useState(false);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [targetNodeId, setTargetNodeId] = useState("");
  const [relationType, setRelationType] = useState("");
  const [relationRationale, setRelationRationale] = useState("");
  const [relationConfidence, setRelationConfidence] = useState(0.7);
  const [relationBusy, setRelationBusy] = useState(false);
  const [edgeReviewState, setEdgeReviewState] = useState<
    "accepted" | "disputed" | "rejected"
  >("accepted");
  const [edgeReviewRationale, setEdgeReviewRationale] = useState("");
  const [reviewBusy, setReviewBusy] = useState(false);
  const [mappingRuns, setMappingRuns] = useState<MemoryGraphMappingRun[]>([]);
  const [selectedMappingRunId, setSelectedMappingRunId] = useState<string | null>(
    null,
  );
  const [mappingRunsLoading, setMappingRunsLoading] = useState(true);
  const [mappingStartBusy, setMappingStartBusy] = useState(false);
  const [mappingRunsError, setMappingRunsError] = useState<string | null>(null);
  const [mappingNow, setMappingNow] = useState(() => Date.now());
  const [mappingNotice, setMappingNotice] = useState<string | null>(null);
  const mappingRunsHydratedRef = useRef(false);
  const completedGraphReloadsRef = useRef(new Set<string>());
  const inspectorCloseRef = useRef<HTMLButtonElement | null>(null);
  const dragRef = useRef<{
    pointerId: number;
    x: number;
    y: number;
    panX: number;
    panY: number;
  } | null>(null);

  useEffect(() => {
    const media = window.matchMedia("(max-width: 720px)");
    const updateMobileGraph = () => setIsMobileGraph(media.matches);
    updateMobileGraph();
    media.addEventListener("change", updateMobileGraph);
    return () => media.removeEventListener("change", updateMobileGraph);
  }, []);

  const load = useCallback(async () => {
    setLoading(true);
    setGraphError(null);
    try {
      const next = await getMemoryGraph({ includeIsolated: true, limit: 300 });
      setSnapshot(next);
      setShowIsolated(next.stats.edgeCount === 0);
      setSelectedNodeId((current) =>
        current && next.nodes.some((node) => node.id === current) ? current : null,
      );
      setSelectedEdgeId((current) =>
        current && next.edges.some((edge) => edge.id === current) ? current : null,
      );
      setRelationType((current) => current || next.relationTypes[0]?.id || "");
    } catch (caught) {
      setGraphError(String(caught));
    } finally {
      setLoading(false);
    }
  }, []);

  const loadMappingRuns = useCallback(async (showLoading = true) => {
    if (showLoading) setMappingRunsLoading(true);
    try {
      const next = await getMemoryGraphMappingRuns(12);
      const firstLoad = !mappingRunsHydratedRef.current;
      mappingRunsHydratedRef.current = true;
      const newlyCompleted = next.filter(
        (run) =>
          run.status === "completed" &&
          !completedGraphReloadsRef.current.has(run.id),
      );
      newlyCompleted.forEach((run) =>
        completedGraphReloadsRef.current.add(run.id),
      );
      setMappingRuns(next);
      setSelectedMappingRunId((current) => {
        if (current && next.some((run) => run.id === current)) return current;
        return primaryActiveMappingRun(next)?.id ?? next[0]?.id ?? null;
      });
      setMappingRunsError(null);
      if (!firstLoad && newlyCompleted.length > 0) {
        await load();
      }
    } catch (caught) {
      setMappingRunsError(String(caught));
    } finally {
      if (showLoading) setMappingRunsLoading(false);
    }
  }, [load]);

  useEffect(() => {
    void load();
  }, [load, memories.length]);

  useEffect(() => {
    void loadMappingRuns();
  }, [loadMappingRuns]);

  const activeMappingRun = primaryActiveMappingRun(mappingRuns);
  const activeMappingRunIds = mappingRuns
    .filter(mappingRunIsActive)
    .map((run) => run.id);
  const activeMappingRunKey = activeMappingRunIds.join("|");

  useEffect(() => {
    const discoverBackgroundMapping = window.setInterval(
      () => void loadMappingRuns(false),
      8_000,
    );
    return () => window.clearInterval(discoverBackgroundMapping);
  }, [loadMappingRuns]);

  useEffect(() => {
    if (!activeMappingRunKey) return;
    const clock = window.setInterval(() => setMappingNow(Date.now()), 1_000);
    return () => window.clearInterval(clock);
  }, [activeMappingRunKey]);

  useEffect(() => {
    if (!activeMappingRunKey) return;
    let disposed = false;
    let timer: number | undefined;
    const runIds = activeMappingRunKey.split("|");

    const poll = async () => {
      try {
        const nextRuns = await Promise.all(
          runIds.map((runId) => getMemoryGraphMappingRun(runId)),
        );
        if (disposed) return;
        setMappingRuns((current) =>
          nextRuns.reduce(upsertMappingRun, current),
        );
        setMappingRunsError(null);
        setMappingNow(Date.now());
        const newlyCompleted = nextRuns.filter(
          (run) =>
            run.status === "completed" &&
            !completedGraphReloadsRef.current.has(run.id),
        );
        if (newlyCompleted.length === 0 && nextRuns.some(mappingRunIsActive)) {
          timer = window.setTimeout(() => void poll(), 1_000);
          return;
        }
        if (newlyCompleted.length > 0) {
          newlyCompleted.forEach((run) =>
            completedGraphReloadsRef.current.add(run.id),
          );
          await load();
          const totalCreated = newlyCompleted.reduce(
            (total, run) =>
              total +
              (mappingCount(run.totalCreatedCandidateCount) ||
                mappingCount(run.createdEntityCandidateCount) +
                  mappingCount(run.createdAliasCandidateCount) +
                  mappingCount(run.createdAboutCandidateCount) +
                  mappingCount(run.createdCandidateCount)),
            0,
          );
          setMappingNotice(
            totalCreated > 0
              ? `${totalCreated} mapping candidates staged for automatic adjudication.`
              : "Mapping completed without retaining any new evidence-supported candidates.",
          );
        }
      } catch (caught) {
        if (disposed) return;
        setMappingRunsError(
          `Live mapping status is temporarily unavailable: ${String(caught)}`,
        );
        timer = window.setTimeout(() => void poll(), 2_500);
      }
    };

    timer = window.setTimeout(() => void poll(), 750);
    return () => {
      disposed = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [activeMappingRunKey, load]);

  const nodeTypes = useMemo(
    () =>
      Array.from(new Set((snapshot?.nodes ?? []).map((node) => node.type))).sort(),
    [snapshot],
  );
  const normalizedQuery = query.trim().toLocaleLowerCase();
  const locallyFilteredNodes = useMemo(() => {
    if (!snapshot) return [];
    return snapshot.nodes.filter((node) => {
      if (!showIsolated && node.isolated) return false;
      if (nodeType !== "all" && node.type !== nodeType) return false;
      if (!normalizedQuery) return true;
      return [
        node.label,
        node.description ?? "",
        node.type,
        node.importance ?? "",
        node.reviewState ?? "",
        ...node.sourceRefs,
        ...(node.aliases ?? []).map((alias) => alias.text),
      ].some((value) => value.toLocaleLowerCase().includes(normalizedQuery));
    });
  }, [nodeType, normalizedQuery, showIsolated, snapshot]);
  const visibleNodeIds = useMemo(
    () => new Set(locallyFilteredNodes.map((node) => node.id)),
    [locallyFilteredNodes],
  );
  const visibleEdges = useMemo(() => {
    if (!snapshot) return [];
    return snapshot.edges.filter((edge) => {
      if (!visibleNodeIds.has(edge.sourceId) || !visibleNodeIds.has(edge.targetId)) {
        return false;
      }
      if (edgeFilter === "accepted") return edge.reviewState === "accepted";
      if (edgeFilter === "candidate") return edge.reviewState !== "accepted";
      return true;
    });
  }, [edgeFilter, snapshot, visibleNodeIds]);
  const visibleNodes = locallyFilteredNodes;
  const mobileListNodes = useMemo(
    () =>
      [...visibleNodes]
        .sort(
          (left, right) =>
            right.degree - left.degree ||
            graphNodeDisplayLabel(left).localeCompare(graphNodeDisplayLabel(right)),
        )
        .slice(0, 100),
    [visibleNodes],
  );
  const positions = useMemo(
    () =>
      !isMobileGraph || mobileGraphMode === "map"
        ? layoutMemoryGraph(visibleNodes, visibleEdges)
        : new Map<string, GraphPoint>(),
    [isMobileGraph, mobileGraphMode, visibleEdges, visibleNodes],
  );
  const selectedNode =
    snapshot?.nodes.find((node) => node.id === selectedNodeId) ?? null;
  const isolatedMemoryCount = (snapshot?.nodes ?? []).filter(
    (node) => node.isolated && Boolean(node.memoryId),
  ).length;
  const isolatedEntityCount =
    (snapshot?.stats.isolatedCount ?? 0) - isolatedMemoryCount;
  const unreviewedEdgeCount = (snapshot?.edges ?? []).filter(
    (edge) => edge.reviewState === "unreviewed",
  ).length;
  const selectedEdge =
    snapshot?.edges.find((edge) => edge.id === selectedEdgeId) ?? null;
  const nodesById = useMemo(
    () => new Map((snapshot?.nodes ?? []).map((node) => [node.id, node])),
    [snapshot],
  );
  const selectedRelationships = useMemo(() => {
    if (!snapshot || !selectedNode) return [];
    return snapshot.edges
      .filter(
        (edge) =>
          edge.sourceId === selectedNode.id || edge.targetId === selectedNode.id,
      )
      .map((edge) => {
        const neighborId =
          edge.sourceId === selectedNode.id ? edge.targetId : edge.sourceId;
        return { edge, neighbor: nodesById.get(neighborId) ?? null };
      });
  }, [nodesById, selectedNode, snapshot]);
  const linkableTargets = useMemo(
    () =>
      (snapshot?.nodes ?? [])
        .filter(
          (node) =>
            node.memoryId &&
            node.id !== selectedNode?.id &&
            node.lifecycle !== "soft_deleted",
        )
        .sort((left, right) => left.label.localeCompare(right.label)),
    [selectedNode?.id, snapshot],
  );
  const inspectorOpen = Boolean(selectedNode || selectedEdge);
  const closeInspector = useCallback(() => {
    setSelectedNodeId(null);
    setSelectedEdgeId(null);
  }, []);

  useEffect(() => {
    if (
      targetNodeId &&
      !linkableTargets.some((node) => node.id === targetNodeId)
    ) {
      setTargetNodeId("");
    }
  }, [linkableTargets, targetNodeId]);

  useEffect(() => {
    if (!isMobileGraph || !inspectorOpen) return;
    const focusFrame = window.requestAnimationFrame(() =>
      inspectorCloseRef.current?.focus(),
    );
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") closeInspector();
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => {
      window.cancelAnimationFrame(focusFrame);
      window.removeEventListener("keydown", closeOnEscape);
    };
  }, [closeInspector, inspectorOpen, isMobileGraph]);

  async function focusNeighborhood(nodeId: string) {
    setLoading(true);
    setGraphError(null);
    try {
      const next = await getMemoryGraphNeighborhood(nodeId, 2, 300);
      setSnapshot(next);
      setSelectedNodeId(nodeId);
      setSelectedEdgeId(null);
      setShowIsolated(true);
      setZoom(1);
      setPan({ x: 0, y: 0 });
    } catch (caught) {
      setGraphError(String(caught));
    } finally {
      setLoading(false);
    }
  }

  async function createRelationCandidate() {
    if (
      !selectedNode ||
      !targetNodeId ||
      !relationType ||
      relationRationale.trim().length < 3
    ) {
      return;
    }
    const target = nodesById.get(targetNodeId);
    const sourceRefs = [
      selectedNode.memoryVersionId,
      target?.memoryVersionId,
    ]
      .filter((value): value is string => Boolean(value))
      .map((value) => `memory-version:${value}`);
    if (sourceRefs.length !== 2) {
      setGraphError(
        "Both endpoints need current memory versions before a relation can be proposed.",
      );
      return;
    }
    setRelationBusy(true);
    setGraphError(null);
    try {
      const created = await createMemoryGraphEdgeCandidate({
        sourceNodeId: selectedNode.id,
        targetNodeId,
        relationType,
        rationale: relationRationale.trim(),
        confidence: relationConfidence,
        sourceRefs,
      });
      await load();
      setSelectedEdgeId(created.id);
      setRelationRationale("");
    } catch (caught) {
      setGraphError(String(caught));
    } finally {
      setRelationBusy(false);
    }
  }

  async function reviewSelectedEdge() {
    if (!selectedEdge || edgeReviewRationale.trim().length < 3) return;
    setReviewBusy(true);
    setGraphError(null);
    try {
      const reviewed = await reviewMemoryGraphEdge(
        selectedEdge.id,
        edgeReviewState,
        edgeReviewRationale.trim(),
        selectedEdge.currentVersionId,
      );
      await load();
      setSelectedEdgeId(reviewed.id);
      setEdgeReviewRationale("");
    } catch (caught) {
      setGraphError(String(caught));
    } finally {
      setReviewBusy(false);
    }
  }

  async function suggestRelationships() {
    if (activeMappingRun || mappingStartBusy) {
      setSelectedMappingRunId(activeMappingRun?.id ?? null);
      return;
    }
    setMappingStartBusy(true);
    setMappingNotice(null);
    setMappingRunsError(null);
    try {
      const run = await mapMemoryGraph();
      setMappingRuns((current) => upsertMappingRun(current, run));
      setSelectedMappingRunId(run.id);
      setMappingNow(Date.now());
    } catch (caught) {
      setMappingRunsError(`Could not start relationship mapping: ${String(caught)}`);
    } finally {
      setMappingStartBusy(false);
    }
  }

  if (loading && !snapshot) {
    return (
      <div className="memory-graph-state">
        <span className="graph-loader" />
        <strong>Mapping memory relationships…</strong>
      </div>
    );
  }

  if (!snapshot) {
    return (
      <div className="memory-graph-state error">
        <strong>The relationship map is unavailable.</strong>
        <p>{graphError}</p>
        <button className="ghost" onClick={() => void load()}>
          Try again
        </button>
      </div>
    );
  }

  return (
    <section className="memory-graph-explorer">
      <header className="graph-toolbar">
        <div className="graph-counts">
          <div>
            <strong>{snapshot.stats.nodeCount}</strong>
            <span>nodes</span>
          </div>
          <div>
            <strong>{snapshot.stats.acceptedEdgeCount}</strong>
            <span>accepted links</span>
          </div>
          <div>
            <strong>{unreviewedEdgeCount}</strong>
            <span>awaiting adjudication</span>
          </div>
          <div>
            <strong>{snapshot.stats.isolatedCount}</strong>
            <span>unconnected nodes</span>
            <small>
              {isolatedMemoryCount} memories · {isolatedEntityCount} concepts
            </small>
          </div>
        </div>
        <div className="graph-toolbar-actions">
          <label className="graph-search">
            <span>Find a memory or concept</span>
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder={
                isMobileGraph && mobileGraphMode === "list"
                  ? "Search relationships…"
                  : "Search the map…"
              }
            />
          </label>
          <label>
            <span>Node type</span>
            <select value={nodeType} onChange={(event) => setNodeType(event.target.value)}>
              <option value="all">All types</option>
              {nodeTypes.map((type) => (
                <option value={type} key={type}>
                  {formatGraphType(type)}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>Relationships</span>
            <select
              value={edgeFilter}
              onChange={(event) =>
                setEdgeFilter(
                  event.target.value as "all" | "accepted" | "candidate",
                )
              }
            >
              <option value="all">All links</option>
              <option value="accepted">Accepted only</option>
              <option value="candidate">Needs review</option>
            </select>
          </label>
          <label className="graph-check">
            <input
              type="checkbox"
              checked={showIsolated}
              onChange={(event) => setShowIsolated(event.target.checked)}
            />
            <span>Show unconnected</span>
          </label>
          <button
            className="primary graph-map-button"
            disabled={mappingStartBusy || Boolean(activeMappingRun)}
            title={
              activeMappingRun
                ? `${mappingPhaseLabel(activeMappingRun.phase)} · ${formatMappingElapsed(
                    mappingElapsedMs(activeMappingRun, mappingNow),
                  )} elapsed. Follow the Mapping activity panel below.`
                : "Start an inspectable mapping job that proposes evidence-bound candidates; nothing is auto-accepted."
            }
            onClick={() => void suggestRelationships()}
          >
            {mappingStartBusy
              ? "Starting mapping…"
              : activeMappingRun
                ? `${mappingPhaseLabel(activeMappingRun.phase)} · ${formatMappingElapsed(
                    mappingElapsedMs(activeMappingRun, mappingNow),
                  )}`
                : "Suggest links"}
          </button>
        </div>
      </header>

      <MappingActivityPanel
        runs={mappingRuns}
        selectedRunId={selectedMappingRunId}
        loading={mappingRunsLoading}
        requestError={mappingRunsError}
        now={mappingNow}
        onSelect={setSelectedMappingRunId}
        onRefresh={() => void loadMappingRuns()}
        onRetry={() => void suggestRelationships()}
      />

      {isMobileGraph && (
        <div className="graph-mobile-mode" aria-label="Relationship explorer view">
          <div>
            <strong>
              {mobileGraphMode === "list" ? "Relationship list" : "Interactive map"}
            </strong>
            <span>
              {mobileGraphMode === "list"
                ? "Search and open a memory to trace its nearby relationships."
                : "Drag to pan. Return to the list for normal page scrolling."}
            </span>
          </div>
          <button
            className="ghost graph-mobile-refresh"
            disabled={loading}
            onClick={() => void load()}
          >
            {loading ? "Refreshing…" : "Refresh"}
          </button>
          <div className="segmented">
            <button
              className={mobileGraphMode === "list" ? "active" : ""}
              aria-pressed={mobileGraphMode === "list"}
              onClick={() => setMobileGraphMode("list")}
            >
              List
            </button>
            <button
              className={mobileGraphMode === "map" ? "active" : ""}
              aria-pressed={mobileGraphMode === "map"}
              onClick={() => setMobileGraphMode("map")}
            >
              Open map
            </button>
          </div>
        </div>
      )}

      {graphError && (
        <div className="graph-inline-error">
          <span>{graphError}</span>
          <button onClick={() => setGraphError(null)}>Dismiss</button>
        </div>
      )}

      {mappingNotice && (
        <div className="graph-mapping-notice">
          <span>{mappingNotice}</span>
          <button onClick={() => setMappingNotice(null)}>Dismiss</button>
        </div>
      )}

      {snapshot.rootNodeId && (
        <div className="graph-focus-banner">
          <span>
            Showing a two-hop neighborhood around{" "}
            <strong>{nodesById.get(snapshot.rootNodeId)?.label ?? "one node"}</strong>.
          </span>
          <button onClick={() => void load()}>Return to the whole map</button>
        </div>
      )}

      <div
        className={[
          "memory-graph-layout",
          isMobileGraph ? `mobile-${mobileGraphMode}` : "",
        ]
          .filter(Boolean)
          .join(" ")}
      >
        {isMobileGraph && mobileGraphMode === "list" && (
          <section className="graph-mobile-list" aria-label="Relationship nodes">
            <header>
              <div>
                <strong>
                  {visibleNodes.length}{" "}
                  {visibleNodes.length === 1 ? "node" : "nodes"}
                </strong>
                <span>
                  Ordered by connectedness
                  {normalizedQuery ? " among search matches" : ""}.
                </span>
              </div>
              {visibleNodes.length > mobileListNodes.length && (
                <small>Showing the first {mobileListNodes.length}</small>
              )}
            </header>
            {mobileListNodes.length > 0 ? (
              <div className="graph-mobile-list-items">
                {mobileListNodes.map((node) => {
                  const candidateCount = visibleEdges.filter(
                    (edge) =>
                      edge.reviewState !== "accepted" &&
                      (edge.sourceId === node.id || edge.targetId === node.id),
                  ).length;
                  return (
                    <button
                      className="graph-mobile-node"
                      key={node.id}
                      onClick={() => {
                        setSelectedNodeId(node.id);
                        setSelectedEdgeId(null);
                      }}
                      aria-label={`Open ${graphNodeDisplayLabel(node)}, ${node.degree} relationships`}
                    >
                      <i
                        className={[
                          "graph-mobile-node-mark",
                          graphNodeClass(node),
                        ].join(" ")}
                        aria-hidden="true"
                      />
                      <span className="graph-mobile-node-copy">
                        <strong>{graphNodeDisplayLabel(node, 86)}</strong>
                        <small>
                          {formatGraphType(node.type)}
                          {(node.aliases?.length ?? 0) > 0
                            ? ` · ${node.aliases?.length} ${
                                node.aliases?.length === 1 ? "alias" : "aliases"
                              }`
                            : ""}
                        </small>
                      </span>
                      <span className="graph-mobile-node-meta">
                        <strong>{node.degree}</strong>
                        <small>{node.degree === 1 ? "link" : "links"}</small>
                        {candidateCount > 0 && <i>{candidateCount} review</i>}
                      </span>
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="graph-mobile-list-empty">
                <strong>No nodes match this view.</strong>
                <p>Clear a filter or show unconnected memories.</p>
              </div>
            )}
          </section>
        )}

        {(!isMobileGraph || mobileGraphMode === "map") && (
        <div className="graph-canvas-shell">
          <div className="graph-canvas-controls">
            <button
              aria-label="Zoom out"
              title="Zoom out"
              onClick={() => setZoom((current) => Math.max(0.55, current - 0.15))}
            >
              −
            </button>
            <button
              aria-label="Reset map view"
              title="Reset map view"
              onClick={() => {
                setZoom(1);
                setPan({ x: 0, y: 0 });
              }}
            >
              Fit
            </button>
            <button
              aria-label="Zoom in"
              title="Zoom in"
              onClick={() => setZoom((current) => Math.min(2.4, current + 0.15))}
            >
              +
            </button>
          </div>
          {visibleNodes.length > 0 ? (
            <svg
              className="memory-graph-canvas"
              viewBox={`0 0 ${GRAPH_WIDTH} ${GRAPH_HEIGHT}`}
              role="group"
              aria-label={`Memory relationship graph with ${visibleNodes.length} nodes and ${visibleEdges.length} edges`}
              onWheel={(event) => {
                event.preventDefault();
                setZoom((current) =>
                  Math.min(
                    2.4,
                    Math.max(0.55, current + (event.deltaY < 0 ? 0.08 : -0.08)),
                  ),
                );
              }}
              onPointerDown={(event) => {
                if (event.button !== 0) return;
                dragRef.current = {
                  pointerId: event.pointerId,
                  x: event.clientX,
                  y: event.clientY,
                  panX: pan.x,
                  panY: pan.y,
                };
                event.currentTarget.setPointerCapture(event.pointerId);
              }}
              onPointerMove={(event) => {
                const drag = dragRef.current;
                if (!drag || drag.pointerId !== event.pointerId) return;
                const bounds = event.currentTarget.getBoundingClientRect();
                const scale = GRAPH_WIDTH / Math.max(bounds.width, 1);
                setPan({
                  x: drag.panX + (event.clientX - drag.x) * scale,
                  y: drag.panY + (event.clientY - drag.y) * scale,
                });
              }}
              onPointerUp={(event) => {
                if (dragRef.current?.pointerId === event.pointerId) {
                  dragRef.current = null;
                  event.currentTarget.releasePointerCapture(event.pointerId);
                }
              }}
              onPointerCancel={() => {
                dragRef.current = null;
              }}
            >
              <defs>
                <marker
                  id="graph-arrow"
                  markerWidth="7"
                  markerHeight="7"
                  refX="7"
                  refY="3.5"
                  orient="auto"
                  markerUnits="strokeWidth"
                >
                  <path d="M0,0 L7,3.5 L0,7 z" />
                </marker>
              </defs>
              <g transform={`translate(${pan.x} ${pan.y}) scale(${zoom})`}>
                {visibleEdges.map((edge) => {
                  const source = positions.get(edge.sourceId);
                  const target = positions.get(edge.targetId);
                  if (!source || !target) return null;
                  const selected = selectedEdge?.id === edge.id;
                  return (
                    <g
                      className="graph-edge-group"
                      key={edge.id}
                      role="button"
                      tabIndex={0}
                      aria-label={`${edge.label} relationship, ${edge.reviewState}`}
                      onClick={(event) => {
                        event.stopPropagation();
                        setSelectedEdgeId(edge.id);
                        setSelectedNodeId(null);
                      }}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") {
                          event.preventDefault();
                          setSelectedEdgeId(edge.id);
                          setSelectedNodeId(null);
                        }
                      }}
                    >
                      <line
                        className={[
                          "graph-edge",
                          edge.reviewState === "accepted" ? "accepted" : "candidate",
                          selected ? "selected" : "",
                        ]
                          .filter(Boolean)
                          .join(" ")}
                        x1={source.x}
                        y1={source.y}
                        x2={target.x}
                        y2={target.y}
                        markerEnd={edge.directed ? "url(#graph-arrow)" : undefined}
                      />
                      <line
                        className="graph-edge-hit"
                        x1={source.x}
                        y1={source.y}
                        x2={target.x}
                        y2={target.y}
                      />
                      {selected && (
                        <text
                          className="graph-edge-label"
                          x={(source.x + target.x) / 2}
                          y={(source.y + target.y) / 2 - 7}
                          textAnchor="middle"
                        >
                          {edge.label}
                        </text>
                      )}
                    </g>
                  );
                })}
                {visibleNodes.map((node) => {
                  const point = positions.get(node.id);
                  if (!point) return null;
                  const selected = selectedNode?.id === node.id;
                  return (
                    <g
                      className={[
                        "graph-node",
                        graphNodeClass(node),
                        selected ? "selected" : "",
                        node.reviewState === "accepted" ? "accepted" : "",
                      ]
                        .filter(Boolean)
                        .join(" ")}
                      key={node.id}
                      role="button"
                      tabIndex={0}
                      aria-label={`${graphNodeDisplayLabel(node)}, ${formatGraphType(node.type)}`}
                      transform={`translate(${point.x} ${point.y})`}
                      onPointerDown={(event) => event.stopPropagation()}
                      onClick={(event) => {
                        event.stopPropagation();
                        setSelectedNodeId(node.id);
                        setSelectedEdgeId(null);
                      }}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") {
                          event.preventDefault();
                          setSelectedNodeId(node.id);
                          setSelectedEdgeId(null);
                        }
                      }}
                    >
                      <circle className="graph-node-hit" r={26} />
                      <circle r={selected ? 12 : node.degree > 2 ? 9 : 7} />
                      <text y={selected ? 26 : 21} textAnchor="middle">
                        {truncateGraphLabel(graphNodeDisplayLabel(node))}
                      </text>
                    </g>
                  );
                })}
              </g>
            </svg>
          ) : (
            <div className="graph-canvas-empty">
              <strong>No nodes match this view.</strong>
              <p>Clear a filter or show unconnected memories.</p>
            </div>
          )}
          <div className="graph-legend" aria-label="Map legend">
            <span><i className="legend-memory" />Memory</span>
            <span><i className="legend-person" />Person</span>
            <span><i className="legend-concept" />Concept</span>
            <span><i className="legend-event" />Event</span>
            <span><i className="legend-candidate" />Candidate link</span>
          </div>
        </div>
        )}

        {isMobileGraph && inspectorOpen && (
          <button
            className="graph-inspector-backdrop"
            aria-label="Close relationship details"
            onClick={closeInspector}
          />
        )}
        <aside
          className={[
            "graph-inspector",
            isMobileGraph ? "mobile-sheet" : "",
            inspectorOpen ? "open" : "",
          ]
            .filter(Boolean)
            .join(" ")}
          role={isMobileGraph && inspectorOpen ? "dialog" : undefined}
          aria-modal={isMobileGraph && inspectorOpen ? true : undefined}
          aria-label={
            isMobileGraph && inspectorOpen ? "Relationship details" : undefined
          }
        >
          <div className="graph-inspector-mobile-header">
            <span>Relationship details</span>
            <button
              ref={inspectorCloseRef}
              onClick={closeInspector}
              aria-label="Close relationship details"
            >
              Close
            </button>
          </div>
          {selectedEdge ? (
            <GraphEdgeInspector
              edge={selectedEdge}
              source={nodesById.get(selectedEdge.sourceId) ?? null}
              target={nodesById.get(selectedEdge.targetId) ?? null}
              reviewState={edgeReviewState}
              setReviewState={setEdgeReviewState}
              rationale={edgeReviewRationale}
              setRationale={setEdgeReviewRationale}
              busy={reviewBusy}
              review={() => void reviewSelectedEdge()}
              selectNode={(nodeId) => {
                setSelectedNodeId(nodeId);
                setSelectedEdgeId(null);
              }}
            />
          ) : selectedNode ? (
            <>
              <div className="graph-inspector-heading">
                <span className="eyebrow">{formatGraphType(selectedNode.type)}</span>
                <h3>{selectedNode.label}</h3>
                <div className="graph-node-badges">
                  <span>{selectedNode.lifecycle}</span>
                  {selectedNode.reviewState && <span>{selectedNode.reviewState}</span>}
                  {selectedNode.confidence !== null && (
                    <span>{Math.round(selectedNode.confidence * 100)}% confidence</span>
                  )}
                </div>
              </div>
              {selectedNode.description && (
                <p className="graph-node-description">{selectedNode.description}</p>
              )}
              {(selectedNode.aliases?.length ?? 0) > 0 && (
                <details className="graph-source-refs" open>
                  <summary>Aliases · {selectedNode.aliases?.length ?? 0}</summary>
                  <ul>
                    {selectedNode.aliases?.map((alias) => (
                      <li key={alias.id}>
                        {alias.text} · {formatGraphType(alias.kind)} ·{" "}
                        {Math.round(alias.confidence * 100)}%
                      </li>
                    ))}
                  </ul>
                </details>
              )}
              <button
                className="ghost graph-focus-button"
                onClick={() => void focusNeighborhood(selectedNode.id)}
              >
                Focus on two-hop neighborhood
              </button>
              <section className="graph-connections">
                <span className="eyebrow">Relationships</span>
                {selectedRelationships.length ? (
                  <div>
                    {selectedRelationships.map(({ edge, neighbor }) => (
                      <button
                        key={edge.id}
                        onClick={() => setSelectedEdgeId(edge.id)}
                      >
                        <span>
                          {edge.sourceId === selectedNode.id
                            ? edge.label
                            : edge.inverseLabel || edge.label}
                        </span>
                        <strong>
                          {neighbor
                            ? graphNodeDisplayLabel(neighbor, 52)
                            : "Unknown node"}
                        </strong>
                        <i className={edge.reviewState === "accepted" ? "accepted" : ""}>
                          {edge.reviewState === "accepted" ? "accepted" : "review"}
                        </i>
                      </button>
                    ))}
                  </div>
                ) : (
                  <p>No relationships have been mapped for this node yet.</p>
                )}
              </section>
              {selectedNode.memoryId && (
                <section className="graph-relation-form">
                  <div>
                    <span className="eyebrow">Propose a connection</span>
                    <p>
                      This creates a candidate only. It cannot guide retrieval until
                      an exact-version review accepts it.
                    </p>
                  </div>
                  <label>
                    <span>Connect to</span>
                    <select
                      value={targetNodeId}
                      onChange={(event) => setTargetNodeId(event.target.value)}
                    >
                      <option value="">Choose a memory…</option>
                      {linkableTargets.map((node) => (
                        <option value={node.id} key={node.id}>
                          {graphNodeDisplayLabel(node, 72)}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    <span>Relationship</span>
                    <select
                      value={relationType}
                      onChange={(event) => setRelationType(event.target.value)}
                      disabled={!snapshot.relationTypes.length}
                    >
                      {!snapshot.relationTypes.length && (
                        <option value="">No relation types configured</option>
                      )}
                      {snapshot.relationTypes.map((relation) => (
                        <option value={relation.id} key={relation.id}>
                          {relation.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    <span>Architect rationale</span>
                    <textarea
                      value={relationRationale}
                      onChange={(event) => setRelationRationale(event.target.value)}
                      placeholder="Why does this relationship belong in the map?"
                    />
                  </label>
                  <label>
                    <span>
                      Confidence · {Math.round(relationConfidence * 100)}%
                    </span>
                    <input
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={relationConfidence}
                      onChange={(event) =>
                        setRelationConfidence(Number(event.target.value))
                      }
                    />
                  </label>
                  <button
                    className="primary"
                    disabled={
                      relationBusy ||
                      !targetNodeId ||
                      !relationType ||
                      relationRationale.trim().length < 3
                    }
                    onClick={() => void createRelationCandidate()}
                  >
                    {relationBusy ? "Proposing…" : "Create relation candidate"}
                  </button>
              </section>
              )}
              {selectedNode.sourceRefs.length > 0 && (
                <details className="graph-source-refs">
                  <summary>Provenance · {selectedNode.sourceRefs.length} refs</summary>
                  <ul>
                    {selectedNode.sourceRefs.map((sourceRef) => (
                      <li key={sourceRef}>{sourceRef}</li>
                    ))}
                  </ul>
                </details>
              )}
            </>
          ) : (
            <div className="graph-inspector-empty">
              <span className="eyebrow">Relationship inspector</span>
              <h3>Select a node or link</h3>
              <p>
                Inspect its evidence, trace nearby memory, or propose a reviewed
                connection between two retained memories.
              </p>
            </div>
          )}
        </aside>
      </div>
    </section>
  );
}

function GraphEdgeInspector({
  edge,
  source,
  target,
  reviewState,
  setReviewState,
  rationale,
  setRationale,
  busy,
  review,
  selectNode,
}: {
  edge: MemoryGraphEdge;
  source: MemoryGraphNode | null;
  target: MemoryGraphNode | null;
  reviewState: "accepted" | "disputed" | "rejected";
  setReviewState: (value: "accepted" | "disputed" | "rejected") => void;
  rationale: string;
  setRationale: (value: string) => void;
  busy: boolean;
  review: () => void;
  selectNode: (nodeId: string) => void;
}) {
  return (
    <div className="graph-edge-inspector">
      <div className="graph-inspector-heading">
        <span className="eyebrow">Relationship</span>
        <h3>{edge.label}</h3>
        <div className="graph-node-badges">
          <span>{edge.reviewState === "accepted" ? "accepted" : "candidate"}</span>
          <span>{Math.round(edge.confidence * 100)}% confidence</span>
          <span>{edge.directed ? "directed" : "mutual"}</span>
        </div>
      </div>
      <div className="graph-edge-path">
        <button onClick={() => source && selectNode(source.id)}>
          {source ? graphNodeDisplayLabel(source, 52) : "Unknown source"}
        </button>
        <span>{edge.label}</span>
        <button onClick={() => target && selectNode(target.id)}>
          {target ? graphNodeDisplayLabel(target, 52) : "Unknown target"}
        </button>
      </div>
      {edge.rationale && (
        <div className="graph-edge-rationale">
          <span>Candidate rationale</span>
          <p>{edge.rationale}</p>
        </div>
      )}
      <section className="graph-edge-review">
        <span className="eyebrow">Review exact edge version</span>
        <p>
          Acceptance is required before a retrieval-enabled relationship type can
          enter bounded graph retrieval. Disputed and rejected links remain as
          provenance.
        </p>
        <label>
          <span>Decision</span>
          <select
            value={reviewState}
            onChange={(event) =>
              setReviewState(
                event.target.value as "accepted" | "disputed" | "rejected",
              )
            }
          >
            <option value="accepted">Accept</option>
            <option value="disputed">Dispute</option>
            <option value="rejected">Reject</option>
          </select>
        </label>
        <label>
          <span>Review rationale</span>
          <textarea
            value={rationale}
            onChange={(event) => setRationale(event.target.value)}
            placeholder="Record the evidence-based reason for this decision."
          />
        </label>
        <button
          className="primary"
          disabled={busy || rationale.trim().length < 3}
          onClick={review}
        >
          {busy ? "Recording…" : "Record relation review"}
        </button>
      </section>
      {edge.sourceRefs.length > 0 && (
        <details className="graph-source-refs">
          <summary>Evidence · {edge.sourceRefs.length} refs</summary>
          <ul>
            {edge.sourceRefs.map((sourceRef) => (
              <li key={sourceRef}>{sourceRef}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

function layoutMemoryGraph(
  nodes: MemoryGraphNode[],
  edges: MemoryGraphEdge[],
): Map<string, GraphPoint> {
  const positions = new Map<string, GraphPoint>();
  if (!nodes.length) return positions;
  if (!edges.length) {
    const columns = Math.max(1, Math.ceil(Math.sqrt(nodes.length * 1.45)));
    const rows = Math.ceil(nodes.length / columns);
    const horizontal = GRAPH_WIDTH / (columns + 1);
    const vertical = GRAPH_HEIGHT / (rows + 1);
    nodes.forEach((node, index) => {
      positions.set(node.id, {
        x: horizontal * ((index % columns) + 1),
        y: vertical * (Math.floor(index / columns) + 1),
      });
    });
    return positions;
  }

  const degree = new Map(nodes.map((node) => [node.id, 0]));
  edges.forEach((edge) => {
    degree.set(edge.sourceId, (degree.get(edge.sourceId) ?? 0) + 1);
    degree.set(edge.targetId, (degree.get(edge.targetId) ?? 0) + 1);
  });
  const connected = nodes
    .filter((node) => (degree.get(node.id) ?? 0) > 0)
    .sort(
      (left, right) =>
        (degree.get(right.id) ?? 0) - (degree.get(left.id) ?? 0) ||
        left.id.localeCompare(right.id),
    );
  const isolated = nodes.filter((node) => (degree.get(node.id) ?? 0) === 0);
  connected.forEach((node, index) => {
    if (index === 0) {
      positions.set(node.id, { x: GRAPH_WIDTH / 2, y: GRAPH_HEIGHT / 2 });
      return;
    }
    const seed = stableGraphHash(node.id);
    const angle = (seed % 6283) / 1000 + index * 2.39996;
    const radius = 105 + 27 * Math.sqrt(index);
    positions.set(node.id, {
      x: GRAPH_WIDTH / 2 + Math.cos(angle) * radius,
      y: GRAPH_HEIGHT / 2 + Math.sin(angle) * Math.min(radius, 230),
    });
  });

  for (let iteration = 0; iteration < 70; iteration += 1) {
    const force = new Map(
      connected.map((node) => [node.id, { x: 0, y: 0 }]),
    );
    for (let leftIndex = 0; leftIndex < connected.length; leftIndex += 1) {
      for (
        let rightIndex = leftIndex + 1;
        rightIndex < connected.length;
        rightIndex += 1
      ) {
        const left = positions.get(connected[leftIndex].id)!;
        const right = positions.get(connected[rightIndex].id)!;
        let dx = left.x - right.x;
        let dy = left.y - right.y;
        if (Math.abs(dx) + Math.abs(dy) < 0.1) dx = 0.1;
        const distanceSquared = Math.max(64, dx * dx + dy * dy);
        const magnitude = Math.min(5, 1900 / distanceSquared);
        const distance = Math.sqrt(distanceSquared);
        dx /= distance;
        dy /= distance;
        const leftForce = force.get(connected[leftIndex].id)!;
        const rightForce = force.get(connected[rightIndex].id)!;
        leftForce.x += dx * magnitude;
        leftForce.y += dy * magnitude;
        rightForce.x -= dx * magnitude;
        rightForce.y -= dy * magnitude;
      }
    }
    edges.forEach((edge) => {
      const source = positions.get(edge.sourceId);
      const target = positions.get(edge.targetId);
      const sourceForce = force.get(edge.sourceId);
      const targetForce = force.get(edge.targetId);
      if (!source || !target || !sourceForce || !targetForce) return;
      const dx = target.x - source.x;
      const dy = target.y - source.y;
      const distance = Math.max(1, Math.sqrt(dx * dx + dy * dy));
      const pull = (distance - 118) * 0.012;
      sourceForce.x += (dx / distance) * pull;
      sourceForce.y += (dy / distance) * pull;
      targetForce.x -= (dx / distance) * pull;
      targetForce.y -= (dy / distance) * pull;
    });
    connected.forEach((node) => {
      const point = positions.get(node.id)!;
      const nodeForce = force.get(node.id)!;
      nodeForce.x += (GRAPH_WIDTH / 2 - point.x) * 0.002;
      nodeForce.y += (GRAPH_HEIGHT / 2 - point.y) * 0.002;
      point.x = Math.min(
        GRAPH_WIDTH - 55,
        Math.max(55, point.x + nodeForce.x * 0.72),
      );
      point.y = Math.min(
        GRAPH_HEIGHT - 55,
        Math.max(55, point.y + nodeForce.y * 0.72),
      );
    });
  }

  isolated.forEach((node, index) => {
    const angle = (Math.PI * 2 * index) / Math.max(isolated.length, 1);
    positions.set(node.id, {
      x: GRAPH_WIDTH / 2 + Math.cos(angle) * (GRAPH_WIDTH / 2 - 48),
      y: GRAPH_HEIGHT / 2 + Math.sin(angle) * (GRAPH_HEIGHT / 2 - 48),
    });
  });
  return positions;
}

function stableGraphHash(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function formatGraphType(value: string): string {
  return value.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function graphNodeDisplayLabel(node: MemoryGraphNode, length = 64): string {
  const generic = new Set(["maya", "user", "memory"]);
  const normalized = node.label.trim().toLocaleLowerCase();
  const detail = node.description?.replace(/\s+/g, " ").trim();
  const label =
    generic.has(normalized) && detail ? `${node.label} · ${detail}` : node.label;
  return label.length <= length ? label : `${label.slice(0, length - 1)}…`;
}

function truncateGraphLabel(value: string, length = 26): string {
  return value.length <= length ? value : `${value.slice(0, length - 1)}…`;
}

function graphNodeClass(node: MemoryGraphNode): string {
  const type = node.type.toLocaleLowerCase();
  if (type.includes("person") || type === "user" || type === "maya") {
    return "person";
  }
  if (type.includes("event") || type.includes("episodic")) return "event";
  if (
    type.includes("concept") ||
    type.includes("theme") ||
    type.includes("semantic")
  ) {
    return "concept";
  }
  if (type.includes("identity") || type.includes("facet")) return "identity";
  return "memory";
}

function meditationReviewMemoryId(
  item: MeditationReviewItem,
): string | null {
  if (!item.action || typeof item.action !== "object") return null;
  const targetId = (item.action as { targetId?: unknown }).targetId;
  return typeof targetId === "string" && targetId ? targetId : null;
}

function meditationReviewActionType(
  item: MeditationReviewItem,
): string {
  if (!item.action || typeof item.action !== "object") return "memory change";
  const actionType = (item.action as { type?: unknown }).type;
  return typeof actionType === "string"
    ? actionType.replaceAll("_", " ")
    : "memory change";
}

function MemoryCard({
  memory,
  meditationReviews,
  openMeditation,
  act,
  review,
  purge,
}: {
  memory: Memory;
  meditationReviews: MeditationReviewItem[];
  openMeditation: () => void;
  act: (id: string, action: "soft-delete" | "restore") => Promise<void>;
  review: (
    id: string,
    state: Memory["reviewState"],
    rationale: string,
  ) => Promise<void>;
  purge: (id: string) => Promise<void>;
}) {
  const [reviewState, setReviewState] = useState(memory.reviewState);
  const [rationale, setRationale] = useState(memory.reviewRationale ?? "");
  const [busy, setBusy] = useState(false);
  const [actionBusy, setActionBusy] = useState(false);
  const [reviewError, setReviewError] = useState<string | null>(null);
  const [reviewOpen, setReviewOpen] = useState(
    () => !window.matchMedia("(max-width: 820px)").matches,
  );
  useEffect(() => {
    setReviewState(memory.reviewState);
    setRationale(memory.reviewRationale ?? "");
  }, [memory.reviewRationale, memory.reviewState]);
  const reviewChanged =
    reviewState !== memory.reviewState ||
    rationale.trim() !== (memory.reviewRationale ?? "");
  const hasTread =
    memory.hygieneTread !== undefined ||
    memory.conversationTread !== undefined ||
    memory.toolReadTread !== undefined;
  const hasClaimMetadata =
    memory.claimMetadata &&
    Object.keys(memory.claimMetadata).length > 0;

  return (
    <article className="data-card memory-card">
      <div className="memory-card-header">
        <div>
          <span className="eyebrow">{memory.kind}</span>
          <span className={`pill ${memory.reviewState}`}>
            {reviewStateLabel(memory.reviewState)}
          </span>
        </div>
        <span className={`pill ${memory.lifecycle}`}>{memory.lifecycle}</span>
      </div>
      <p className="memory-copy">{memory.content}</p>
      {meditationReviews.length > 0 && (
        <section className="memory-meditation-review" aria-label="Meditation review">
          <header>
            <div>
              <span className="eyebrow">Pending Meditation review</span>
              <strong>
                {meditationReviews.length === 1
                  ? "This memory changed in place"
                  : `${meditationReviews.length} changes need review`}
              </strong>
            </div>
            <span>{meditationReviews.length}</span>
          </header>
          <p>
            In-place updates create a new version without changing the retained
            memory count.
          </p>
          {meditationReviews.map((item) => (
            <article key={item.id}>
              <div>
                <b>{meditationReviewActionType(item)}</b>
                <span>{item.summary ?? "Meditation changed this memory."}</span>
              </div>
              {item.rationale && <small>{item.rationale}</small>}
              {item.createdAt && <time>{formatTimestamp(item.createdAt)}</time>}
            </article>
          ))}
          <button className="ghost" onClick={openMeditation}>
            Review or rollback in Meditation
          </button>
        </section>
      )}
      <div className="memory-evidence">
        <span>{memory.importance}</span>
        <span>{Math.round(memory.confidence * 100)}% source confidence</span>
        <span>
          {memory.sourceRefs.length}{" "}
          {memory.sourceRefs.length === 1 ? "source" : "sources"}
        </span>
        {memory.sensitivity && (
          <span>sensitivity: {memory.sensitivity}</span>
        )}
        {memory.origin && <span>origin: {memory.origin}</span>}
      </div>

      {hasTread && (
        <div className="memory-tread" aria-label="Memory tread">
          <span>
            <strong>{memory.hygieneTread ?? 0}</strong> hygiene
          </span>
          <span>
            <strong>{memory.conversationTread ?? 0}</strong> conversation
          </span>
          <span>
            <strong>{memory.toolReadTread ?? 0}</strong> tool reads
          </span>
        </div>
      )}

      {hasClaimMetadata && (
        <details className="memory-claim-metadata">
          <summary>Claim metadata</summary>
          <pre>{JSON.stringify(memory.claimMetadata, null, 2)}</pre>
        </details>
      )}

      {memory.reviewRationale && (
        <div className="memory-last-review">
          <span>Current review rationale</span>
          <p>{memory.reviewRationale}</p>
          {memory.reviewedBy && <small>Recorded by {memory.reviewedBy}</small>}
        </div>
      )}

      <button
        className="memory-review-toggle"
        aria-expanded={reviewOpen}
        onClick={() => setReviewOpen((current) => !current)}
      >
        <span>{reviewOpen ? "Hide review" : "Review memory"}</span>
        <strong>{reviewStateLabel(memory.reviewState)}</strong>
        <i>{reviewOpen ? "⌃" : "⌄"}</i>
      </button>

      {reviewOpen && <div className="memory-review-panel">
        <div className="memory-review-heading">
          <div>
            <span className="eyebrow">Review this memory</span>
            <strong>{reviewStateLabel(reviewState)}</strong>
          </div>
          <small>
            Acceptance makes it usable context; it does not prove objective
            truth.
          </small>
        </div>
        <div className="memory-review-form">
          <label>
            <span>Status</span>
            <select
              value={reviewState}
              disabled={busy}
              onChange={(event) =>
                setReviewState(event.target.value as Memory["reviewState"])
              }
            >
              <option value="unreviewed">Leave unreviewed</option>
              <option value="unsure">Mark as unsure</option>
              <option value="accepted">Accept as usable context</option>
              <option value="disputed">Mark as disputed</option>
              <option value="rejected">Reject from context</option>
            </select>
          </label>
          <label className="memory-rationale">
            <span>Rationale</span>
            <textarea
              value={rationale}
              rows={2}
              disabled={busy}
              onChange={(event) => setRationale(event.target.value)}
              placeholder="What makes this usable, uncertain, or wrong?"
            />
          </label>
        </div>
        {reviewError && <small className="danger">{reviewError}</small>}
        <div className="memory-card-actions">
          <button
            className="primary"
            disabled={
              busy ||
              !reviewChanged ||
              rationale.trim().length < 3
            }
            onClick={async () => {
              setBusy(true);
              setReviewError(null);
              try {
                await review(memory.id, reviewState, rationale.trim());
              } catch (caught) {
                setReviewError(String(caught));
              } finally {
                setBusy(false);
              }
            }}
          >
            {busy ? "Saving review…" : "Save review"}
          </button>
          {memory.lifecycle === "soft_deleted" && (
            <button
              className="text-button danger"
              disabled={actionBusy}
              onClick={async () => {
                const confirmed = window.confirm(
                  "Permanently purge this memory and all of its versions, reviews, " +
                    "consent rows, and source links? This cannot be undone.",
                );
                if (!confirmed) return;
                setActionBusy(true);
                try {
                  await purge(memory.id);
                } finally {
                  setActionBusy(false);
                }
              }}
            >
              Purge permanently
            </button>
          )}
          <button
            className="text-button"
            disabled={actionBusy}
            onClick={async () => {
              setActionBusy(true);
              try {
                await act(
                  memory.id,
                  memory.lifecycle === "soft_deleted"
                    ? "restore"
                    : "soft-delete",
                );
              } finally {
                setActionBusy(false);
              }
            }}
          >
            {actionBusy
              ? "Working…"
              : memory.lifecycle === "soft_deleted"
                ? "Restore memory"
                : "Soft delete"}
          </button>
        </div>
      </div>}

      <details className="memory-provenance">
        <summary>
          Provenance · {memory.sourceRefs.length}{" "}
          {memory.sourceRefs.length === 1 ? "source" : "sources"}
        </summary>
        <ul>
          {memory.sourceRefs.map((source) => (
            <li key={source}>{source}</li>
          ))}
        </ul>
      </details>
    </article>
  );
}

function reviewStateLabel(state: Memory["reviewState"]): string {
  return {
    unreviewed: "Needs review",
    unsure: "Unsure",
    accepted: "Accepted",
    disputed: "Disputed",
    rejected: "Rejected",
  }[state];
}

function BehaviorPanel({
  prompt,
  status,
  save,
}: {
  prompt: MainPrompt;
  status: Status;
  save: (content: string, rationale: string) => Promise<void>;
}) {
  const [draft, setDraft] = useState(prompt.content);
  const [rationale, setRationale] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    setDraft(prompt.content);
  }, [prompt.id, prompt.content]);
  return (
    <section className="behavior-panel">
      <div className="feature-card prompt-editor">
        <div className="card-meta">
          <span>Active main prompt · v{prompt.version}</span>
          <span>{prompt.createdBy}</span>
        </div>
        <h3>Default conversational behavior</h3>
        <p>
          This is the editable steering layer. Hard governance and the active
          identity stay above it; accepted memory and conversation sit below it.
        </p>
        <textarea
          value={draft}
          rows={24}
          onChange={(event) => setDraft(event.target.value)}
        />
        <div className="inline-form prompt-save">
          <input
            value={rationale}
            placeholder="Reason for this prompt version"
            onChange={(event) => setRationale(event.target.value)}
          />
          <button
            className="primary"
            disabled={
              busy ||
              rationale.trim().length < 3 ||
              draft.trim().length < 40 ||
              draft.trim() === prompt.content
            }
            onClick={async () => {
              setBusy(true);
              try {
                await save(draft, rationale.trim());
                setRationale("");
              } finally {
                setBusy(false);
              }
            }}
          >
            {busy ? "Saving…" : "Save new version"}
          </button>
        </div>
      </div>
      <aside className="behavior-diagnostics">
        <div className="feature-card">
          <span className="eyebrow">Prompt precedence</span>
          <ol>
            {status.context.precedence.map((layer) => (
              <li key={layer}>{layer}</li>
            ))}
          </ol>
          <details className="governance-details">
            <summary>View hard governance</summary>
            <small>
              Read-only · {status.context.hardGovernance.source}
            </small>
            <pre>{status.context.hardGovernance.content}</pre>
          </details>
        </div>
        <div className="feature-card">
          <span className="eyebrow">Cognitive routing</span>
          <strong>
            {status.brain.provider === "mock"
              ? "Mock conversation provider"
              : "Selected conversation provider"}
          </strong>
          <p>
            Conversations use the selected provider, or the mock provider in demo
            mode. The local planner selects direct, adaptive, or deliberate cognition
            without making an extra provider-routing call.
          </p>
          <small>
            Optional DeepSeek gateway ({status.cognition.fastPath.model}):{" "}
            {status.cognition.fastPath.configured
              ? "configured; explicit opt-in required"
              : "not configured"}
            . This gateway is separate from selecting DeepSeek as the conversation
            provider.
          </small>
        </div>
        <div className="feature-card">
          <span className="eyebrow">Operational context</span>
          <strong>
            {status.context.inputBudgetTokens.toLocaleString()} token input budget
          </strong>
          <p>
            Provider window {status.context.providerWindowTokens.toLocaleString()},
            with {status.context.reservedOutputTokens.toLocaleString()} reserved
            for output. Estimates use {status.context.estimateMethod.toLowerCase()}.
          </p>
        </div>
        <div className="feature-card">
          <span className="eyebrow">Memory review</span>
          <p>
            {status.context.memoryReviews.accepted} accepted ·{" "}
            {status.context.memoryReviews.unreviewed} unreviewed ·{" "}
            {status.context.memoryReviews.unsure} unsure ·{" "}
            {status.context.memoryReviews.disputed} disputed ·{" "}
            {status.context.memoryReviews.rejected} rejected
          </p>
          <small>
            Unsure, disputed, and rejected records remain retained for
            provenance but do not steer prompts.
          </small>
        </div>
        <div className="feature-card">
          <span className="eyebrow">Maya app tools</span>
          {status.toolsEnabled.map((tool) => (
            <p key={tool.name}>
              <code>{tool.name}</code>
              <br />
              <small>{tool.description}</small>
            </p>
          ))}
        </div>
      </aside>
    </section>
  );
}

function HistoryPanel({
  sources,
  upload,
  act,
}: {
  sources: HistoricalSource[];
  upload: (file: File) => Promise<void>;
  act: (id: string, action: "soft-delete" | "restore") => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  return (
    <section>
      <label className="upload-zone">
        <input
          type="file"
          accept=".json,.jsonl,.md,.markdown,.txt"
          disabled={busy}
          onChange={async (event) => {
            const file = event.target.files?.[0];
            if (!file) return;
            setBusy(true);
            try {
              await upload(file);
            } finally {
              setBusy(false);
              event.target.value = "";
            }
          }}
        />
        <strong>{busy ? "Importing…" : "Import historical material"}</strong>
        <span>JSON, JSONL, Markdown, or plain text enters quarantine.</span>
      </label>
      <div className="grid-list">
        {sources.map((source) => (
          <article className="data-card compact" key={source.id}>
            <div className="card-meta">
              <span>{source.kind}</span>
              <span className={`pill ${source.lifecycle}`}>{source.lifecycle}</span>
            </div>
            <h3>{source.title}</h3>
            <p className="hash">{source.contentSha256.slice(0, 20)}</p>
            <div className="evidence">
              <span>{source.segments} segments</span>
              <span>{source.retentionMode}</span>
            </div>
            <button
              className="text-button"
              onClick={() =>
                act(
                  source.id,
                  source.lifecycle === "soft_deleted" ? "restore" : "soft-delete",
                )
              }
            >
              {source.lifecycle === "soft_deleted" ? "Restore" : "Soft delete"}
            </button>
          </article>
        ))}
      </div>
    </section>
  );
}

function RevisionPanel({ revisions }: { revisions: Revision[] }) {
  return (
    <section className="timeline">
      {revisions.length === 0 && (
        <div className="empty-state small">
          <h3>No self-revisions staged.</h3>
          <p>Validated changes will activate at the next session boundary.</p>
        </div>
      )}
      {revisions.map((revision) => (
        <article key={revision.revisionId}>
          <i className={`dot ${revision.state === "active" ? "online" : ""}`} />
          <div>
            <div className="card-meta">
              <span>{revision.kind}</span>
              <span className={`pill ${revision.state}`}>{revision.state}</span>
            </div>
            <p>{revision.rationale}</p>
            <div className="revision-timestamps">
              <span>
                Proposed{" "}
                <time dateTime={revision.createdAt}>
                  {formatTimestamp(revision.createdAt)}
                </time>
              </span>
              {revision.activatedAt && (
                <span>
                  Activated{" "}
                  <time dateTime={revision.activatedAt}>
                    {formatTimestamp(revision.activatedAt)}
                  </time>
                </span>
              )}
            </div>
            {revision.error && <small className="danger">{revision.error}</small>}
          </div>
        </article>
      ))}
    </section>
  );
}

function DatasetPanel({
  exampleCount,
  exportRelease,
}: {
  exampleCount: number;
  exportRelease: (version: string) => Promise<unknown>;
}) {
  const [version, setVersion] = useState("0.1.0");
  const [result, setResult] = useState("");
  return (
    <section className="dataset-panel">
      <div className="feature-card">
        <span className="eyebrow">Dataset-ready, not weight-trained</span>
        <h3>{exampleCount} active behavioral examples</h3>
        <p>
          Releases contain source-level train, validation, and test splits with
          lineage. Autobiographical memories are excluded by default.
        </p>
        <div className="inline-form">
          <input value={version} onChange={(event) => setVersion(event.target.value)} />
          <button
            className="primary"
            onClick={async () => {
              const exported = await exportRelease(version);
              setResult(JSON.stringify(exported, null, 2));
            }}
          >
            Export release
          </button>
        </div>
        {result && <pre>{result}</pre>}
      </div>
    </section>
  );
}
