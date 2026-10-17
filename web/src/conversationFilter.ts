import type { ConversationSummary } from "./api";

export type ConversationStatusFilter = "all" | "resumable" | "closed";

export function filterConversations(
  conversations: ConversationSummary[],
  query: string,
  status: ConversationStatusFilter,
): ConversationSummary[] {
  const normalizedQuery = query.trim().toLocaleLowerCase();

  return conversations.filter((conversation) => {
    const matchesStatus =
      status === "all" ||
      (status === "resumable" && conversation.status === "active") ||
      (status === "closed" && conversation.status === "closed");
    if (!matchesStatus) {
      return false;
    }

    if (!normalizedQuery) {
      return true;
    }

    return [conversation.title, conversation.preview].some((value) =>
      value.toLocaleLowerCase().includes(normalizedQuery),
    );
  });
}
