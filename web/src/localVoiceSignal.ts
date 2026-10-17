export const LIVE_SIGNAL_SAMPLE_COUNT = 28;

export function appendLiveSignalSample(
  samples: readonly number[],
  sample: number,
): number[] {
  const level = Number.isFinite(sample)
    ? Math.min(1, Math.max(0, sample))
    : 0;
  return [
    ...samples.slice(-(LIVE_SIGNAL_SAMPLE_COUNT - 1)),
    level,
  ];
}

export function paddedLiveSignal(samples: readonly number[]): number[] {
  const bounded = samples.slice(-LIVE_SIGNAL_SAMPLE_COUNT);
  return [
    ...Array<number>(LIVE_SIGNAL_SAMPLE_COUNT - bounded.length).fill(0),
    ...bounded,
  ];
}
