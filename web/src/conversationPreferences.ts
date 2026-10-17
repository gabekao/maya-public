export type StoredConversationBrain = "glm" | "deepseek";

export const LAST_CONVERSATION_BRAIN_STORAGE_KEY =
  "maya.public.ui.lastConversationBrain";

type PreferenceStorage = Pick<Storage, "getItem" | "setItem">;

function localStorageIfAvailable(): PreferenceStorage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

export function readLastConversationBrain(
  storage: PreferenceStorage | null = localStorageIfAvailable(),
): StoredConversationBrain {
  try {
    const stored = storage?.getItem(LAST_CONVERSATION_BRAIN_STORAGE_KEY);
    return stored === "glm" ? "glm" : "deepseek";
  } catch {
    return "deepseek";
  }
}

export function writeLastConversationBrain(
  brain: StoredConversationBrain,
  storage: PreferenceStorage | null = localStorageIfAvailable(),
): void {
  try {
    storage?.setItem(LAST_CONVERSATION_BRAIN_STORAGE_KEY, brain);
  } catch {
    // Model selection remains usable when browser storage is unavailable.
  }
}
