import type { Classification } from './classifier';
import type { Detection } from './letterbox';
import { iou } from './nms';
import { signGroup } from './signs';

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
  const totals: Record<number, { count: number; classification: Classification }> = {};
  for (const vote of votes) {
    for (const candidate of vote) {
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
  maxSigns = boxes.length,
): Generator<Detection, { state: TrackerState; signs: TrackedSign[] }, Classification[]> {
  const available = previous.tracks.filter((track) => now - track.seenAt < expirationMs);
  const tracks: Track[] = [];
  const signs: TrackedSign[] = [];
  let nextId = previous.nextId;
  // Discover new boxes first; their group is unknowable before classification.
  const candidates = boxes
    .map((box) => {
      let matched: Track | undefined;
      let overlap = matchIou;
      for (const track of available) {
        const similarity = iou(box, track.box);
        if (similarity >= overlap) {
          matched = track;
          overlap = similarity;
        }
      }
      return { box, group: matched ? signGroup(smooth(matched.votes, topK)[0]?.label) : 0 };
    })
    .sort((a, b) => a.group - b.group || b.box.score - a.box.score)
    .slice(0, maxSigns);
  for (const { box } of candidates) {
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
