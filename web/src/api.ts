import type { GemmaInputMode } from "./localVoicePath";

export type { GemmaInputMode } from "./localVoicePath";

export type Status = {
  identity: { version: string; hash: string; lifecycle: string };
  brain: {
    provider: string;
    model: string;
    configured: boolean;
    fallback: null;
    thinkingMode: "adaptive";
    conversationChoices: ConversationBrainChoice[];
    webSearch: {
      enabled: boolean;
      mode: "explicit_or_freshness_text_v1";
      providerHosted: boolean;
      textChatOnly: true;
    };
  };
  cognition: {
    router: {
      method: string;
      livePathExtraModelCall: string;
      conversationPolicy: "primary_only";
      modes: Array<"direct" | "adaptive" | "deliberate">;
    };
    fastPath: {
      provider: "deepseek";
      model: string;
      configured: boolean;
      requiresExplicitOptIn: true;
      conversationEnabled: false;
      canAuthorSpeech: boolean;
      canMutateState: false;
      receivesIdentity: true;
      receivesMemory: true;
      answerConfidenceThreshold: number;
      timeoutSeconds: number;
      counts: Record<string, number>;
    };
  };
  temporalSessions: {
    enabled: boolean;
    transport: "text";
    presenceLeaseSeconds: number;
    followupWakeSeconds: number;
    maxMessagesPerActivation: number;
    maxAgentTurnsPerHour: number;
  };
  network: {
    dashboardBinding: string;
    lanAccessible: boolean;
    tailnetAccessible: boolean;
    tailscaleServeUrl: string | null;
  };
  capture?: {
    enabled: boolean;
    bootId: string | null;
    root: string | null;
    retention: "manual_deletion_only" | null;
  };
  voice: Array<{
    name: string;
    configured: boolean;
    retention_mode: string;
    role: string;
  }>;
  synthesis: {
    provider: string;
    configured: boolean;
    voiceMode: "preset" | "disabled";
    externalDisclosure: string | null;
    activeVoiceName: string | null;
  };
  localVoice?: {
    state?: "disabled" | "starting" | "ready" | "unavailable";
    enabled?: boolean;
    configured?: boolean;
    endpoint?: string;
    transport?: "websocket" | "local_websocket";
    speaker?: string;
    inputSampleRate?: number;
    outputSampleRate?: number;
    defaultPreset?: LocalVoicePreset;
    presets?: Partial<
      Record<
        LocalVoicePreset,
        {
          label?: string;
          description?: string;
        }
      >
    >;
    gemma?: {
      state?: string;
      model?: string;
      revision?: string | null;
      inputModes?: GemmaInputMode[];
      defaultInputMode?: GemmaInputMode;
      [key: string]: unknown;
    };
    authoritativeAuthor?: {
      provider: "deepseek";
      model: string;
      [key: string]: unknown;
    };
    missing?: string[];
    [key: string]: unknown;
  };
  context: {
    hardGovernance: {
      source: string;
      editable: false;
      content: string;
    };
    precedence: string[];
    providerWindowTokens: number;
    inputBudgetTokens: number;
    reservedOutputTokens: number;
    estimateMethod: string;
    identityVersion: string;
    mainPrompt: {
      id: string;
      version: number;
      characters: number;
      createdBy: string;
      rationale: string;
    };
    memoryReviews: Record<
      "unreviewed" | "unsure" | "accepted" | "disputed" | "rejected",
      number
    >;
    toolBoundary: {
      arbitraryShell: boolean;
      arbitraryFilesystem: boolean;
      credentials: boolean;
      permanentPurge: boolean;
      boundedInspection: boolean;
      stagedMutation: boolean;
    };
    responseLengthPolicy: {
      method: string;
      tiers: Array<"brief" | "conversational" | "deep">;
      turnKinds: Array<"conversation" | "task" | "analysis">;
      softCeilingNotMinimum: boolean;
      cumulativeVisibleBudget: boolean;
      spokenDefaultMaximumWords: number;
    };
  };
  toolsEnabled: Array<{
    name: string;
    description: string;
    side_effect: boolean;
  }>;
  counts: {
    memories: number;
    sources: number;
    revisions: number;
    examples: number;
  };
  security: {
    databaseEncryption: string;
    protectionBoundary: string;
    diskEncryption: string;
    warning: string;
  };
};

export type ConversationBrain = "glm" | "deepseek";

export type ConversationBrainChoice = {
  id: ConversationBrain;
  label: string;
  provider: string;
  model: string;
  configured: boolean;
  hostedWebSearch: boolean;
};

export type LocalVoicePreset = "responsive" | "balanced" | "patient";

export type Memory = {
  id: string;
  kind: string;
  subject: string;
  lifecycle: string;
  importance: string;
  content: string;
  confidence: number;
  confidenceBasis: string;
  currentVersionId: string;
  sourceRefs: string[];
  consentScopes: string[];
  reviewState: "unreviewed" | "unsure" | "accepted" | "disputed" | "rejected";
  reviewRationale: string | null;
  reviewedBy: string | null;
  reviewedAt: string | null;
  reviewedVersionId: string | null;
  claimMetadata?: Record<string, unknown> | null;
  sensitivity?: string | null;
  origin?: string | null;
  hygieneTread?: number;
  conversationTread?: number;
  toolReadTread?: number;
};

export type MemoryGraphNode = {
  id: string;
  type: string;
  label: string;
  description: string | null;
  memoryId: string | null;
  memoryVersionId: string | null;
  identityFacetId: string | null;
  lifecycle: string;
  reviewState:
    | "unreviewed"
    | "unsure"
    | "accepted"
    | "disputed"
    | "rejected"
    | null;
  importance: string | null;
  confidence: number | null;
  sensitivity: string | null;
  sourceRefs: string[];
  consentScopes: string[];
  aliases?: Array<{
    id: string;
    text: string;
    kind: string;
    confidence: number;
  }>;
  createdAt: string | null;
  updatedAt: string | null;
  degree: number;
  isolated: boolean;
  metadata: Record<string, unknown>;
};

export type DeepSeekBalanceEntry = {
  currency: string;
  totalBalance: string;
  grantedBalance: string;
  toppedUpBalance: string;
};

export type DeepSeekBalance = {
  provider: "deepseek";
  configured: boolean;
  status: "available" | "unavailable" | "unconfigured";
  isAvailable: boolean | null;
  balances: DeepSeekBalanceEntry[];
  fetchedAt: string | null;
  error: string | null;
};

export type MemoryGraphEdge = {
  id: string;
  sourceId: string;
  targetId: string;
  relationType: string;
  label: string;
  inverseLabel: string | null;
  directed: boolean;
  lifecycle: string;
  reviewState: "unreviewed" | "accepted" | "disputed" | "rejected";
  confidence: number;
  sensitivity: string | null;
  retrievalEligible: boolean;
  currentVersionId: string;
  rationale: string;
  sourceRefs: string[];
  consentScopes: string[];
  createdAt: string | null;
  updatedAt: string | null;
  metadata: Record<string, unknown>;
};

export type MemoryGraphSnapshot = {
  schemaVersion: "1.0.0";
  generatedAt: string;
  rootNodeId: string | null;
  depth: number;
  nodes: MemoryGraphNode[];
  edges: MemoryGraphEdge[];
  relationTypes: Array<{
    id: string;
    label: string;
    inverseLabel: string | null;
    directed: boolean;
    description: string | null;
  }>;
  stats: {
    nodeCount: number;
    edgeCount: number;
    isolatedCount: number;
    candidateEdgeCount: number;
    acceptedEdgeCount: number;
    truncated: boolean;
    availableNodeCount: number;
    availableEdgeCount: number;
  };
};

export type MemoryGraphMapReceipt = {
  eligibleMemoryCount: number;
  providerProposalCount: number;
  createdCandidateCount: number;
  createdCandidates: MemoryGraphEdge[];
  createdEntityCandidateCount?: number;
  createdAliasCandidateCount?: number;
  createdAboutCandidateCount?: number;
  totalCreatedCandidateCount?: number;
  skipped: Array<{
    kind?: string;
    index: number;
    reason: string;
    detail?: string;
  }>;
  autoAcceptedCount: 0;
  disclosureId: string;
};

export type MemoryGraphMappingEvent = {
  id: string;
  phase: string;
  detail: string;
  metrics: Record<string, unknown>;
  createdAt: string;
};

export type MemoryGraphMappingRun = {
  id: string;
  trigger: string;
  backgroundRunId: string | null;
  status: "queued" | "running" | "completed" | "failed";
  phase: string;
  phaseDetail: string;
  provider: string | null;
  model: string | null;
  eligibleMemoryCount: number | null;
  selectedMemoryCount: number | null;
  evidenceVersionCount: number | null;
  inputCharacters: number | null;
  existingEntityCount: number | null;
  existingAliasCount: number | null;
  providerProposalCount: number | null;
  createdEntityCandidateCount: number | null;
  createdAliasCandidateCount: number | null;
  createdAboutCandidateCount: number | null;
  createdCandidateCount: number | null;
  totalCreatedCandidateCount: number | null;
  skippedCount: number | null;
  timeoutSeconds: number;
  createdAt: string;
  startedAt: string | null;
  updatedAt: string;
  completedAt: string | null;
  elapsedMs: number | null;
  result: MemoryGraphMapReceipt | Record<string, unknown> | null;
  error: string | null;
  errorCode: string | null;
  events: MemoryGraphMappingEvent[];
};

export type MainPrompt = {
  id: string;
  version: number;
  content: string;
  lifecycle: "active" | "superseded";
  createdBy: string;
  rationale: string;
  sourceRef: string;
  createdSessionId: string | null;
  createdAt: string;
  activatedAt: string;
};

export type HistoricalSource = {
  id: string;
  kind: string;
  title: string;
  contentSha256: string;
  lifecycle: string;
  retentionMode: string;
  segments: number;
  importedAt: string;
};

export type Revision = {
  revisionId: string;
  kind: string;
  state: string;
  rationale: string;
  error: string | null;
  createdAt: string;
  activatedAt: string | null;
};

export type ConversationTurn = {
  id: string;
  sessionId?: string;
  ordinal: number;
  role: "user" | "assistant" | "system";
  content: string;
  deliveryState: "complete" | "pending" | "interrupted";
  heardThrough: number | null;
  deliveryPlanAuthored: boolean | null;
  authorProvider: string | null;
  authorModel: string | null;
  reasoningContent: string | null;
  authorshipCycleId: string | null;
  voiceSegmentKind:
    | "bridge"
    | "continuation"
    | "repair"
    | "clarification"
    | null;
  triggeringRevisionId: string | null;
  transcription: TurnTranscription | null;
  triggerKind: string | null;
  triggerRef: string | null;
  initiatedAt: string | null;
  createdAt: string;
  sources: WebSource[];
  actionReceipts: ActionReceipt[];
};

export type TranscriptionState =
  | "committed_fast"
  | "refining"
  | "refined"
  | "needs_confirmation"
  | "user_corrected"
  | "failed";

export type TurnTranscription = {
  state: TranscriptionState;
  activeRevisionId: string | null;
  activeRevisionNo: number;
  source: string;
  changed: boolean;
  editable: boolean;
};

export class TranscriptRevisionConflictError extends Error {
  readonly currentTurn: ConversationTurn | null;

  constructor(message: string, currentTurn: ConversationTurn | null = null) {
    super(message);
    this.name = "TranscriptRevisionConflictError";
    this.currentTurn = currentTurn;
  }
}

export type ActionReceipt = {
  id: string;
  actionKind: string;
  status: string;
  summary: string;
  objectRefs: unknown[] | Record<string, unknown>;
  details: Record<string, unknown>;
  createdAt: string;
};

export type BackgroundRun = {
  id: string;
  kind: "memory_review" | "reflection";
  slotKey: string;
  status: string;
  scheduledFor: string;
  inputSnapshotHash: string;
  input: Record<string, unknown>;
  result: Record<string, unknown> | null;
  error: string | null;
  attemptNo: number;
  leaseExpiresAt: string | null;
  createdAt: string;
  startedAt: string | null;
  updatedAt: string;
  completedAt: string | null;
};

export type BackgroundFocus = {
  id: string;
  question: string;
  rationale: string;
  sourceRefs: string[];
  status: string;
  priority: number;
  createdBy: string;
  createdSessionId: string | null;
  notBefore: string | null;
  createdAt: string;
  completedRunId: string | null;
};

export type HygieneNote = {
  id: string;
  backgroundRunId: string;
  queueItemId: string | null;
  topic: string;
  content: string;
  counterargument: string;
  evidenceRefs: string[];
  confidence: number;
  openQuestion: string;
  lifecycle: string;
  effectiveLifecycle: string;
  expiresAt: string;
  expired: boolean;
  createdAt: string;
};

export type BackgroundState = {
  enabled: boolean;
  intervalHours: number;
  pollSeconds: number;
  reviewBatchSize: number;
  reviewProvider: {
    provider: string;
    model: string | null;
    configured: boolean;
  };
  leaseMinutes: number;
  reflectionNoteTtlDays: number;
  currentSlotKey: string;
  interactiveWorkActive: boolean;
  reviewBacklog: number;
  reviewBacklogBreakdown: {
    memories: number;
    unreviewedMemories: number;
    unsureMemories: number;
    entities: number;
    aliases: number;
    relationships: number;
    total: number;
  };
  queuedReflections: number;
  activeReflectionNotes: number;
  phases: {
    memoryReview: BackgroundRun | null;
    corpusHygiene: BackgroundRun | null;
  };
  lastPipeline: {
    slotKey: string;
    status: string;
    phases: {
      memoryReview: BackgroundRun;
      corpusHygiene: BackgroundRun;
    };
  } | null;
  recentRuns: BackgroundRun[];
  queue: BackgroundFocus[];
  notes: HygieneNote[];
  recentActionReceipts: ActionReceipt[];
};

export type MeditationIntake = {
  queued: number;
  running: number;
  retryPending: number;
  applied: number;
  held: number;
  superseded: number;
};

export type MeditationProviderStatus = {
  provider?: string;
  model?: string | null;
  configured?: boolean;
  status?: string;
  error?: string | null;
};

export type MeditationCompatibility = {
  meditationApiVersion: number | null;
  restartRequired: boolean;
  mutationsAllowed: boolean;
  message: string | null;
};

export type MeditationReport = {
  id: string;
  reflection?: string;
  summary?: string;
  changeSetId?: string | null;
  createdAt?: string;
  [key: string]: unknown;
};

export type MeditationReviewDecision =
  | "approve"
  | "reject"
  | "rollback"
  | "reconsider";

export type MeditationReviewItem = {
  id: string;
  state?: string;
  disposition?: string;
  urgent?: boolean;
  domain?: string;
  action?: unknown;
  summary?: string;
  rationale?: string;
  createdAt?: string;
  [key: string]: unknown;
};

export type MeditationRecentChange = {
  id: string;
  kind: "meditation" | "memory_intake" | string;
  state: string;
  urgent?: boolean;
  summary?: string;
  rationale?: string;
  action?: unknown;
  canRollback?: boolean;
  createdAt?: string;
  appliedAt?: string | null;
  [key: string]: unknown;
};

export type MaintenanceSpendAggregate = {
  costUsd: string;
  hasUnpricedUsage: boolean;
  accuracy: string;
  eventCount: number;
  backgroundRunIds: string[];
  inputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
  providers: ProviderSpend[];
  purposes: PurposeSpend[];
};

export type MaintenanceSpendSummary = {
  currency: "USD";
  basis: "provider_usage_at_recorded_list_rates";
  trackedRunId: string | null;
  currentRun: MaintenanceSpendAggregate;
  lifetime: MaintenanceSpendAggregate;
  updatedAt: string | null;
};

/**
 * Meditation is an additive replacement for the Background workspace. Fields
 * remain optional while older runtimes return only the legacy BackgroundState
 * payload through the compatibility route.
 */
export type MeditationState = Partial<BackgroundState> & {
  apiCapabilities?: {
    meditation?: number;
    [key: string]: unknown;
  };
  compatibility?: MeditationCompatibility;
  intake?: Partial<MeditationIntake>;
  provider?: MeditationProviderStatus;
  maintenanceProvider?: MeditationProviderStatus;
  reports?: MeditationReport[];
  reviewItems?: MeditationReviewItem[];
  recentChanges?: MeditationRecentChange[];
  maintenanceSpend?: MaintenanceSpendSummary;
};

export type WebSource = {
  id: string;
  reference: string;
  title: string;
  url: string;
  media: string;
  publishDate: string;
  content: string;
  retrievedAt: string;
};

export type TextGeneration = {
  id: string;
  sessionId: string;
  userTurnId: string;
  assistantTurnId: string | null;
  status:
    | "queued"
    | "running"
    | "cancel_requested"
    | "complete"
    | "error"
    | "cancelled";
  phase: string;
  authorProvider: string | null;
  authorModel: string | null;
  partialText: string;
  reasoningText: string;
  finishReason: string | null;
  error: string | null;
  sources: WebSource[];
  actionReceipts: ActionReceipt[];
  createdAt: string;
};

export type ContextUsage = {
  conversationWords: number;
  conversationTokensEstimate: number;
  includedConversationTokensEstimate: number;
  estimatedTotalInputTokens: number;
  inputBudgetTokens: number;
  remainingInputTokensEstimate: number;
  percentUsed: number;
  historyTurns: number;
  historyTurnsDropped: number;
  lineageSessions: number;
  state:
    | "comfortable"
    | "consider_new"
    | "start_new"
    | "history_dropped";
  estimateMethod: string;
  continuationKeepsContext: boolean;
};

export type SessionCloseReceipt = {
  closed: true;
  sessionId: string;
  alreadyClosed?: boolean;
  transcript: {
    status: "stored";
    turnsPreserved: number;
    storageTiming: "persisted_continuously";
  };
  memoryIntake?: {
    boundaryId?: string | null;
    status?: string;
    frozen?: boolean | number;
    frozenTurnOrdinal?: number;
    frozenRevisionCount?: number;
    completed?: number;
    retryPending?: number;
    applied?: number;
    held?: number;
    queued?: number;
    running?: number;
    error?: string;
    reason?: string;
  };
  handoff?: {
    status?: string;
    error?: string | null;
  };
  pendingActivation?: {
    total: number;
    byKind: Record<string, number>;
  };
  activatesOn?: "next_session_start";
};

export type ConversationSummary = {
  id: string;
  status: "active" | "closed";
  identityHash: string;
  continuedFromSessionId: string | null;
  conversationBrain: ConversationBrain;
  title: string;
  preview: string;
  turnCount: number;
  transport: "text" | "voice";
  startedAt: string;
  lastActivityAt: string;
  endedAt: string | null;
  spend: SpendSummary;
};

export type ProviderSpend = {
  provider: string;
  models: string[];
  costUsd: string;
  hasUnpricedUsage: boolean;
  eventCount: number;
  inputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
  characters: number;
  durationSeconds: number;
};

export type PurposeSpend = {
  purpose: string;
  costUsd: string;
  hasUnpricedUsage: boolean;
  callCount: number;
  eventCount: number;
  inputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
  characters: number;
  durationSeconds: number;
};

export type SpendAggregate = {
  costUsd: string;
  hasUnpricedUsage: boolean;
  accuracy: "none" | "exact" | "estimated" | "reconciled" | "mixed" | "unknown";
  eventCount: number;
  sessionIds: string[];
  providers: ProviderSpend[];
  purposes: PurposeSpend[];
};

export type SpendSummary = {
  currency: "USD";
  basis: "provider_usage_at_recorded_list_rates";
  humePlan: string | null;
  direct: SpendAggregate;
  lineage: SpendAggregate;
};

export type ConversationDetail = {
  id: string;
  status: "active" | "closed";
  identityHash: string;
  continuedFromSessionId: string | null;
  conversationBrain: ConversationBrain;
  startedAt: string;
  endedAt: string | null;
  turns: ConversationTurn[];
  contextTurns: ConversationTurn[];
  activeGeneration: TextGeneration | null;
  temporal: TemporalState;
  contextUsage: ContextUsage;
  spend: SpendSummary;
};

export type TemporalState = {
  enabled: boolean;
  sessionId: string;
  state: "active" | "dormant";
  leaseExpiresAt: string | null;
  causalGeneration: number;
  nextWakeAt: string | null;
  thinking: boolean;
  activation: {
    id: string;
    triggerKind: string;
    triggerRef: string | null;
    status: "queued" | "running";
    dueAt: string;
    createdAt: string;
    startedAt: string | null;
  } | null;
};

export type TemporalPresence = {
  temporal: TemporalState;
  turns: ConversationTurn[];
  latestOrdinal: number;
};

export type ChatEvent = {
  type:
    | "text_delta"
    | "reasoning_delta"
    | "complete"
    | "error"
    | "tool_status"
    | "usage"
    | "assistant_turn"
    | "action_receipts"
    | "web_sources"
    | "job_started"
    | "job_status";
  data: Record<string, unknown>;
};

type ExpectedResponse = "json" | "event-stream" | "binary";

async function checked(
  response: Response,
  expectedResponse: ExpectedResponse = "json",
) {
  if (!response.ok) {
    const text = await response.text();
    const mediaType = (response.headers.get("content-type") ?? "")
      .split(";", 1)[0]
      .trim()
      .toLowerCase();
    if (
      mediaType === "text/html" ||
      /^\s*<!doctype html/i.test(text) ||
      /ERR_NGROK_\d+/i.test(text)
    ) {
      const gateway = text.match(/ERR_NGROK_\d+/i)?.[0];
      throw new Error(
        gateway
          ? `The ngrok gateway lost the backend response (${gateway}). Maya may still be working; refresh Meditation to inspect the durable run.`
          : "A gateway returned an HTML error page instead of Maya JSON. Refresh and inspect the durable Meditation run.",
      );
    }
    throw new Error(text || `${response.status} ${response.statusText}`);
  }
  if (expectedResponse === "json") {
    const mediaType = (response.headers.get("content-type") ?? "")
      .split(";", 1)[0]
      .trim()
      .toLowerCase();
    if (mediaType !== "application/json" && !mediaType.endsWith("+json")) {
      throw new Error("Maya backend is out of date; restart the service.");
    }
  }
  return response;
}

export async function getStatus(): Promise<Status> {
  return checked(await fetch("/api/status")).then((response) => response.json());
}

export const MEDITATION_API_VERSION = 1;
export const MEDITATION_RESTART_REQUIRED_MESSAGE =
  "This dashboard is newer than the running Maya backend. Restart Maya before running Meditation; no maintenance action was sent.";

function meditationApiVersion(state: MeditationState): number | null {
  const value = state.apiCapabilities?.meditation;
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function withMeditationCompatibility(
  state: MeditationState,
  version: number | null,
): MeditationState {
  const restartRequired =
    version === null || version < MEDITATION_API_VERSION;
  return {
    ...state,
    compatibility: {
      meditationApiVersion: version,
      restartRequired,
      mutationsAllowed: !restartRequired,
      message: restartRequired
        ? MEDITATION_RESTART_REQUIRED_MESSAGE
        : null,
    },
  };
}

async function checkedMeditationMutation(response: Response): Promise<Response> {
  if (response.status === 404) {
    throw new Error(MEDITATION_RESTART_REQUIRED_MESSAGE);
  }
  return checked(response);
}

export async function getMeditation(): Promise<MeditationState> {
  const response = await fetch("/api/meditation", { cache: "no-store" });
  if (response.status === 404) {
    const legacyResponse = await checked(
      await fetch("/api/background", { cache: "no-store" }),
    );
    const legacyState = (await legacyResponse.json()) as MeditationState;
    return withMeditationCompatibility(legacyState, null);
  }
  const state = (await (await checked(response)).json()) as MeditationState;
  return withMeditationCompatibility(state, meditationApiVersion(state));
}

/** @deprecated Use getMeditation. */
export async function getBackground(): Promise<MeditationState> {
  return getMeditation();
}

export async function runMeditation(mode: "full" = "full") {
  const headers = { "Content-Type": "application/json" };
  return checkedMeditationMutation(
    await fetch("/api/meditation/run", {
      method: "POST",
      headers,
      body: JSON.stringify({ mode }),
    }),
  ).then((response) => response.json());
}

/** @deprecated Use runMeditation. */
export async function runBackground(
  _kind: "all" | "memory_review" | "corpus_hygiene" = "all",
) {
  return runMeditation();
}

export async function queueMeditationFocus(
  question: string,
  rationale: string,
  priority = 0,
) {
  const request = {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      rationale,
      source_refs: [],
      priority,
    }),
  };
  return checkedMeditationMutation(
    await fetch("/api/meditation/focus", request),
  ).then((response) => response.json());
}

/** @deprecated Use queueMeditationFocus. */
export async function queueBackgroundFocus(
  question: string,
  rationale: string,
  priority = 0,
) {
  return queueMeditationFocus(question, rationale, priority);
}

export async function decideMeditationReviewItem(
  itemId: string,
  decision: MeditationReviewDecision,
  rationale = "",
) {
  return checkedMeditationMutation(
    await fetch(
      `/api/meditation/review-items/${encodeURIComponent(itemId)}/decision`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision, rationale }),
      },
    ),
  ).then((response) => response.json());
}

export async function getSessions(): Promise<ConversationSummary[]> {
  return checked(await fetch("/api/sessions")).then((response) => response.json());
}

export async function getSession(
  sessionId: string,
): Promise<ConversationDetail> {
  return checked(
    await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`),
  ).then((response) => response.json());
}

export async function startSession(
  continuedFromSessionId?: string,
  conversationBrain: ConversationBrain = "deepseek",
) {
  return checked(
    await fetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        continued_from_session_id: continuedFromSessionId ?? null,
        conversation_brain: conversationBrain,
      }),
    }),
  ).then((response) => response.json());
}

export async function updateConversationBrain(
  sessionId: string,
  conversationBrain: ConversationBrain,
): Promise<{ id: string; conversationBrain: ConversationBrain }> {
  return checked(
    await fetch(
      `/api/sessions/${encodeURIComponent(sessionId)}/conversation-brain`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conversation_brain: conversationBrain }),
      },
    ),
  ).then((response) => response.json());
}

export async function getDeepSeekBalance(): Promise<DeepSeekBalance> {
  return checked(await fetch("/api/providers/deepseek/balance")).then(
    (response) => response.json(),
  );
}

export async function updateTurnTranscript(
  sessionId: string,
  turnId: string,
  content: string,
  baseRevisionId: string,
): Promise<ConversationTurn> {
  const response = await fetch(
    `/api/sessions/${encodeURIComponent(sessionId)}/turns/${encodeURIComponent(turnId)}/transcript`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content, baseRevisionId }),
    },
  );
  if (response.status === 409) {
    const payload = await response.json().catch(() => null);
    const detail = recordField(payload, "detail");
    const currentTurn =
      conversationTurnField(payload, "turn") ??
      conversationTurnField(payload, "currentTurn") ??
      conversationTurnField(detail, "turn") ??
      conversationTurnField(detail, "currentTurn");
    const message =
      stringField(payload, "message") ??
      stringField(detail, "message") ??
      "The transcript changed while you were editing.";
    throw new TranscriptRevisionConflictError(message, currentTurn);
  }
  return checked(response).then((checkedResponse) => checkedResponse.json());
}

export async function closeSession(
  sessionId: string,
): Promise<SessionCloseReceipt> {
  return checked(
    await fetch(`/api/sessions/${sessionId}/close`, { method: "POST" }),
  ).then((response) => response.json());
}

export async function updateTemporalPresence(
  sessionId: string,
  active: boolean,
  afterOrdinal: number,
): Promise<TemporalPresence> {
  return checked(
    await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/presence`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        active,
        after_ordinal: afterOrdinal,
      }),
    }),
  ).then((response) => response.json());
}

export async function deleteSession(sessionId: string) {
  return checked(
    await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirm_session_id: sessionId }),
    }),
  ).then((response) => response.json());
}

export async function streamChat(
  sessionId: string,
  message: string,
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
) {
  const response = await checked(
    await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message }),
      signal,
    }),
    "event-stream",
  );
  return consumeChatStream(response, onEvent);
}

async function consumeChatStream(
  response: Response,
  onEvent: (event: ChatEvent) => void,
) {
  const reader = response.body?.getReader();
  if (!reader) throw new Error("Streaming response body is unavailable.");
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      const dataLine = frame
        .split("\n")
        .find((line) => line.startsWith("data: "));
      if (!dataLine) continue;
      onEvent(JSON.parse(dataLine.slice(6)) as ChatEvent);
    }
  }
}

export async function resumeChat(
  jobId: string,
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
) {
  return consumeChatStream(
    await checked(
      await fetch(`/api/chat/jobs/${encodeURIComponent(jobId)}/stream`, {
        signal,
      }),
      "event-stream",
    ),
    onEvent,
  );
}

export async function cancelChat(jobId: string) {
  return checked(
    await fetch(`/api/chat/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),
  ).then((response) => response.json());
}

export async function getMemories(lifecycle?: string): Promise<Memory[]> {
  const suffix = lifecycle ? `?lifecycle=${encodeURIComponent(lifecycle)}` : "";
  return checked(await fetch(`/api/memories${suffix}`)).then((response) =>
    response.json(),
  );
}

export async function getMemoryGraph(options?: {
  query?: string;
  rootNodeId?: string;
  depth?: number;
  includeInactive?: boolean;
  includeIsolated?: boolean;
  limit?: number;
}): Promise<MemoryGraphSnapshot> {
  const params = new URLSearchParams();
  if (options?.query) params.set("query", options.query);
  if (options?.rootNodeId) params.set("root_id", options.rootNodeId);
  if (options?.depth !== undefined) params.set("depth", String(options.depth));
  if (options?.includeInactive) params.set("include_inactive", "true");
  if (options?.includeIsolated === false) params.set("include_isolated", "false");
  if (options?.limit !== undefined) params.set("limit", String(options.limit));
  const suffix = params.size ? `?${params.toString()}` : "";
  return checked(await fetch(`/api/memory-graph${suffix}`)).then((response) =>
    response.json(),
  );
}

export async function getMemoryGraphNeighborhood(
  nodeId: string,
  depth = 1,
  limit = 250,
): Promise<MemoryGraphSnapshot> {
  const params = new URLSearchParams({
    depth: String(depth),
    limit: String(limit),
  });
  return checked(
    await fetch(
      `/api/memory-graph/neighborhood/${encodeURIComponent(nodeId)}?${params}`,
    ),
  ).then((response) => response.json());
}

export async function mapMemoryGraph(): Promise<MemoryGraphMappingRun> {
  return checked(
    await fetch("/api/memory-graph/map", {
      method: "POST",
    }),
  ).then((response) => response.json());
}

export async function getMemoryGraphMappingRuns(
  limit = 12,
): Promise<MemoryGraphMappingRun[]> {
  const params = new URLSearchParams({ limit: String(limit) });
  return checked(
    await fetch(`/api/memory-graph/map-runs?${params}`, { cache: "no-store" }),
  )
    .then((response) => response.json())
    .then(
      (payload: { runs: MemoryGraphMappingRun[] }) => payload.runs,
    );
}

export async function getMemoryGraphMappingRun(
  runId: string,
): Promise<MemoryGraphMappingRun> {
  return checked(
    await fetch(`/api/memory-graph/map-runs/${encodeURIComponent(runId)}`, {
      cache: "no-store",
    }),
  ).then((response) => response.json());
}

export async function createMemoryGraphEdgeCandidate(payload: {
  sourceNodeId: string;
  targetNodeId: string;
  relationType: string;
  rationale: string;
  confidence: number;
  sourceRefs: string[];
}): Promise<MemoryGraphEdge> {
  return checked(
    await fetch("/api/memory-graph/edges", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source_node_id: payload.sourceNodeId,
        target_node_id: payload.targetNodeId,
        relation_type: payload.relationType,
        rationale: payload.rationale,
        confidence: payload.confidence,
        source_refs: payload.sourceRefs,
      }),
    }),
  ).then((response) => response.json());
}

export async function reviewMemoryGraphEdge(
  edgeId: string,
  reviewState: "accepted" | "disputed" | "rejected",
  rationale: string,
  edgeVersionId: string,
): Promise<MemoryGraphEdge> {
  return checked(
    await fetch(`/api/memory-graph/edges/${encodeURIComponent(edgeId)}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        review_state: reviewState,
        rationale,
        edge_version_id: edgeVersionId,
      }),
    }),
  ).then((response) => response.json());
}

export async function reviewMemory(
  memoryId: string,
  reviewState: Memory["reviewState"],
  rationale: string,
  memoryVersionId: string,
): Promise<Memory> {
  return checked(
    await fetch(`/api/memories/${encodeURIComponent(memoryId)}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        review_state: reviewState,
        rationale,
        memory_version_id: memoryVersionId,
      }),
    }),
  ).then((response) => response.json());
}

export async function getMainPrompt(): Promise<MainPrompt> {
  return checked(await fetch("/api/main-prompt")).then((response) =>
    response.json(),
  );
}

export async function updateMainPrompt(
  content: string,
  rationale: string,
): Promise<MainPrompt> {
  return checked(
    await fetch("/api/main-prompt", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content, rationale }),
    }),
  ).then((response) => response.json());
}

export async function memoryAction(
  memoryId: string,
  action: "soft-delete" | "restore",
) {
  return checked(
    await fetch(`/api/memories/${memoryId}/${action}`, { method: "POST" }),
  );
}

export async function purgeMemory(memoryId: string) {
  return checked(
    await fetch(`/api/memories/${encodeURIComponent(memoryId)}`, {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirm_memory_id: memoryId }),
    }),
  );
}

export async function purgeMemoryTrash() {
  return checked(
    await fetch("/api/memory-trash", {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirmation: "PURGE ALL TRASHED MEMORIES" }),
    }),
  ).then((response) => response.json());
}

export async function getHistory(): Promise<HistoricalSource[]> {
  return checked(await fetch("/api/history")).then((response) => response.json());
}

export async function importHistory(file: File, title?: string) {
  const form = new FormData();
  form.append("file", file);
  if (title) form.append("title", title);
  return checked(
    await fetch("/api/history/import", { method: "POST", body: form }),
  ).then((response) => response.json());
}

export async function historyAction(
  sourceId: string,
  action: "soft-delete" | "restore",
) {
  return checked(
    await fetch(`/api/history/${sourceId}/${action}`, { method: "POST" }),
  );
}

export async function getRevisions(): Promise<Revision[]> {
  return checked(await fetch("/api/revisions")).then((response) => response.json());
}

export async function exportDataset(version: string) {
  return checked(
    await fetch(`/api/datasets/export/${encodeURIComponent(version)}`, {
      method: "POST",
    }),
  ).then((response) => response.json());
}

export async function synthesizeTurn(
  sessionId: string,
  turnId: string,
  signal?: AbortSignal,
): Promise<Blob> {
  return checked(
    await fetch("/api/voice/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, turn_id: turnId }),
      signal,
    }),
    "binary",
  ).then((response) => response.blob());
}

function recordField(
  value: unknown,
  key: string,
): Record<string, unknown> | null {
  if (
    !value ||
    typeof value !== "object" ||
    Array.isArray(value) ||
    !(key in value)
  ) {
    return null;
  }
  const field = (value as Record<string, unknown>)[key];
  return field && typeof field === "object" && !Array.isArray(field)
    ? (field as Record<string, unknown>)
    : null;
}

function stringField(value: unknown, key: string): string | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const field = (value as Record<string, unknown>)[key];
  return typeof field === "string" && field.trim() ? field : null;
}

function conversationTurnField(
  value: unknown,
  key: string,
): ConversationTurn | null {
  const field = recordField(value, key);
  return field && typeof field.id === "string"
    ? (field as ConversationTurn)
    : null;
}
