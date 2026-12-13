import type { Classification } from './classifier';
import type { Detection } from './letterbox';
import { iou } from './nms';

interface Track {
  id: number;
  box: Detection;
  hits: number;
  seenAt: number;
  classifiedAt: number;
  votes: Classification[][];
}

export interface TrackerState {
  nextId: number;
  tracks: Track[];
}

export interface TrackedSign {
  id: number;
  box: Detection;
  classes: Classification[];
  confirmed: boolean;
}

const expirationMs = 650;
const refreshMs = 350;
const matchIou = 0.35;
const reuseIou = 0.7;
const voteWindow = 3;

function smooth(votes: Classification[][], topK: number): Classification[] {
  'worklet';
  const latest = votes.at(-1) ?? [];
  if (latest[0]?.classId === -1) return latest;
  const totals: Record<number, { count: number; classification: Classification }> = {};
  for (const vote of votes) {
    for (const candidate of vote) {
      if (candidate.classId < 0) continue;
      const total = totals[candidate.classId] ?? {
        count: 0,
        classification: { ...candidate, score: 0 },
      };
      total.classification.score += candidate.score;
      total.count++;
      totals[candidate.classId] = total;
    }
  }
  return Object.values(totals)
    .sort(
      (a, b) =>
        b.classification.score - a.classification.score ||
        a.classification.classId - b.classification.classId,
    )
    .slice(0, topK)
    .map(({ classification, count }) => ({
      ...classification,
      score: classification.score / count,
    }));
}

export function* trackingSteps(
  previous: TrackerState,
  boxes: Detection[],
  now: number,
  topK: number,
  maxAgeMs = expirationMs,
): Generator<Detection, { state: TrackerState; signs: TrackedSign[] }, Classification[]> {
  const available = previous.tracks.filter((track) => now - track.seenAt < maxAgeMs);
  const tracks: Track[] = [];
  const signs: TrackedSign[] = [];
  let nextId = previous.nextId;
  for (const box of boxes) {
    let best = -1;
    let overlap = matchIou;
    for (let i = 0; i < available.length; i++) {
      const similarity = iou(box, available[i].box);
      if (similarity >= overlap) {
        best = i;
        overlap = similarity;
      }
    }
    const old = best >= 0 ? available.splice(best, 1)[0] : undefined;
    const reuse = old && overlap >= reuseIou && now - old.classifiedAt < refreshMs;
    const votes = reuse ? old.votes : [...(old?.votes ?? []), yield box].slice(-voteWindow);
    const track = {
      id: old?.id ?? nextId++,
      box,
      hits: (old?.hits ?? 0) + 1,
      seenAt: now,
      classifiedAt: reuse ? old.classifiedAt : now,
      votes,
    };
    tracks.push(track);
    signs.push({ id: track.id, box, classes: smooth(votes, topK), confirmed: track.hits >= 2 });
  }
  return {
    state: {
      nextId,
      tracks: [
        ...tracks,
        ...available.map((track) => (track.hits < 2 ? { ...track, hits: 0 } : track)),
      ],
    },
    signs,
  };
}

export function trackDetections(
  previous: TrackerState,
  boxes: Detection[],
  now: number,
  topK: number,
  classify: (box: Detection) => Classification[],
) {
  const steps = trackingSteps(previous, boxes, now, topK);
  let step = steps.next();
  while (!step.done) step = steps.next(classify(step.value));
  return step.value;
}

export interface DetectionCycle {
  startedAt: number;
  signs: TrackedSign[];
}

// Collects up to `limit` recognized signs, keeps their labels fixed (boxes follow the track),
// and clears them `durationMs` after the first one was captured.
export function cycleSigns(
  cycle: DetectionCycle | null,
  signs: TrackedSign[],
  now: number,
  limit: number,
  durationMs: number,
): DetectionCycle {
  const current =
    cycle && cycle.signs.length && now - cycle.startedAt < durationMs
      ? cycle
      : { startedAt: now, signs: [] };
  const shown = current.signs.map((kept) => {
    const seen = signs.find(
      (sign) => sign.id === kept.id || sign.classes[0]?.classId === kept.classes[0].classId,
    );
    return seen ? { ...kept, box: seen.box } : kept;
  });
  for (const sign of signs) {
    const best = sign.classes[0];
    if (shown.length >= limit) break;
    if (!best || best.classId < 0) continue;
    if (shown.some((kept) => kept.id === sign.id || kept.classes[0].classId === best.classId))
      continue;
    shown.push(sign);
  }
  return { startedAt: current.startedAt, signs: shown };
}
