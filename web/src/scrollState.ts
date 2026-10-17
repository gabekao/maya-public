export const SCROLL_BOTTOM_THRESHOLD_PX = 32;

export type ScrollMetrics = {
  scrollTop: number;
  scrollHeight: number;
  clientHeight: number;
};

export function isNearScrollBottom(
  metrics: ScrollMetrics,
  threshold = SCROLL_BOTTOM_THRESHOLD_PX,
): boolean {
  const distanceFromBottom =
    metrics.scrollHeight - Math.max(0, metrics.scrollTop) - metrics.clientHeight;
  return distanceFromBottom <= threshold;
}

export function shouldFollowLatestAfterScroll(
  metrics: ScrollMetrics,
  previousScrollTop: number,
  threshold = SCROLL_BOTTOM_THRESHOLD_PX,
): boolean {
  if (metrics.scrollTop < previousScrollTop - 1) return false;
  return isNearScrollBottom(metrics, threshold);
}
