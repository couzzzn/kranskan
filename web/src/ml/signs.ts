import type { TrackedSign } from './tracker';

export type SignGroup = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;

// Labels look like "B-20 Stop": the Polish sign code, then its name.
const code = (label: string) => label.split(' ', 1)[0];

// Right-of-way signs come first regardless of their series.
const priority = new Set(['A-5', 'A-6a', 'A-7', 'B-20', 'B-31', 'D-1', 'D-2', 'D-5']);

// Group order: priority, prohibitory, mandatory, special, warning, plates, information, service.
const series: Record<string, SignGroup> = { B: 2, C: 3, A: 5, T: 6, D: 7 };

export function signGroup(label?: string): number {
  if (!label) return 9;
  const sign = code(label);
  return priority.has(sign) ? 1 : (series[sign.split('-')[0]] ?? 9);
}

export function spokenSign(label: string): string | undefined {
  const sign = code(label);
  if (sign === 'B-20') return 'stop sign';
  if (sign === 'D-1') return 'main road sign';
  const limit = /^B-33-(\d+)$/.exec(sign);
  return limit ? `${limit[1]} kilometers per hour` : undefined;
}

export function compareSigns(a: TrackedSign, b: TrackedSign): number {
  return (
    signGroup(a.classes[0]?.label) - signGroup(b.classes[0]?.label) || b.box.score - a.box.score
  );
}
