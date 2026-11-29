import type { TrackedSign } from './tracker';

export type SignGroup = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;

// Group order: priority, prohibitory, mandatory, special, warning, plates, information, service.
const signs: Record<string, { group: SignGroup; speech?: string }> = {
  Stop: { group: 1, speech: 'stop sign' },
  'Main Road': { group: 1, speech: 'main road sign' },
  'Limit 30': { group: 2, speech: '30 kilometers per hour' },
  'Limit 50': { group: 2, speech: '50 kilometers per hour' },
  'Limit 60': { group: 2, speech: '60 kilometers per hour' },
  'Limit 80': { group: 2, speech: '80 kilometers per hour' },
  'No Entry': { group: 2 },
  'No Left Turn': { group: 2 },
  'No Right Turn': { group: 2 },
  'No U-Turn': { group: 2 },
  'Keep Right': { group: 3 },
  'Keep Left': { group: 3 },
  'Curve Left': { group: 5 },
  'Curve Right': { group: 5 },
  Slippery: { group: 5 },
  'Traffic Lights': { group: 5 },
};

export function signGroup(label?: string): number {
  return label ? (signs[label]?.group ?? 9) : 9;
}

export function spokenSign(label: string): string | undefined {
  return signs[label]?.speech;
}

export function compareSigns(a: TrackedSign, b: TrackedSign): number {
  return (
    signGroup(a.classes[0]?.label) - signGroup(b.classes[0]?.label) || b.box.score - a.box.score
  );
}
