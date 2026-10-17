export const PAGE_IDS = [
  "conversation",
  "memory",
  "background",
  "behavior",
  "history",
  "revisions",
  "dataset",
] as const;

export type PageId = (typeof PAGE_IDS)[number];

export const DEFAULT_PAGE: PageId = "conversation";
export const LAST_PAGE_STORAGE_KEY = "maya.public.ui.lastPage";

type PageStorage = Pick<Storage, "getItem" | "setItem">;

function localStorageIfAvailable(): PageStorage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

export function isPageId(value: string | null): value is PageId {
  return PAGE_IDS.some((page) => page === value);
}

export function readLastPage(
  storage: PageStorage | null = localStorageIfAvailable(),
): PageId {
  try {
    const storedPage = storage?.getItem(LAST_PAGE_STORAGE_KEY) ?? null;
    return isPageId(storedPage) ? storedPage : DEFAULT_PAGE;
  } catch {
    return DEFAULT_PAGE;
  }
}

export function writeLastPage(
  page: PageId,
  storage: PageStorage | null = localStorageIfAvailable(),
): void {
  try {
    storage?.setItem(LAST_PAGE_STORAGE_KEY, page);
  } catch {
    // Navigation remains usable when browser storage is blocked or unavailable.
  }
}
