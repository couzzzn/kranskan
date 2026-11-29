export function adaptFrameRate(targetFps: number, slowFrames: number, totalMs: number) {
  const consecutive = totalMs > 1000 / targetFps ? slowFrames + 1 : 0;
  return consecutive >= 3
    ? { targetFps: Math.max(1, Math.min(targetFps - 1, Math.floor(1000 / totalMs))), slowFrames: 0 }
    : { targetFps, slowFrames: consecutive };
}
