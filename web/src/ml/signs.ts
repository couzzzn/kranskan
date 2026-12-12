import type { TrackedSign } from './tracker';

export type SignGroup = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;

// Labels look like "B-20 Stop": the Polish sign code, then its name.
const code = (label: string) => label.split(' ', 1)[0];

// Right-of-way signs come first regardless of their series.
const priority = new Set(['A-5', 'A-6a', 'A-7', 'B-20', 'B-31', 'D-1', 'D-2', 'D-5']);

// Group order: priority, prohibitory, mandatory, special, warning, plates, information, service.
const series: Record<string, SignGroup> = { B: 2, C: 3, F: 4, A: 5, G: 5, T: 6, D: 7, E: 7 };
// App priorities split Polish informational signs into special rules, information and services.
const special = new Set([
  'D-6',
  'D-6a',
  'D-7',
  'D-8',
  'D-9',
  'D-10',
  'D-15',
  'D-16',
  'D-17',
  'D-40',
  'D-41',
  'D-42',
  'D-43',
  'D-44',
  'D-45',
  'D-46',
  'D-47',
]);
const services = new Set([
  'D-21',
  'D-21a',
  'D-22',
  'D-23',
  'D-23a',
  'D-24',
  'D-25',
  'D-26',
  'D-26a',
  'D-26b',
  'D-26c',
  'D-26d',
  'D-27',
  'D-28',
  'D-29',
  'D-30',
  'D-31',
  'D-32',
  'D-33',
  'D-34',
  'D-34a',
]);

export function signGroup(label?: string): number {
  if (!label) return 9;
  const sign = code(label);
  if (priority.has(sign)) return 1;
  if (special.has(sign)) return 4;
  if (services.has(sign)) return 8;
  return series[sign.split('-')[0]] ?? 9;
}

export function spokenSign(label: string): string | undefined {
  const sign = code(label);
  if (sign === 'B-20') return 'Stop';
  if (sign === 'A-7') return 'Ustąp pierwszeństwa';
  if (sign === 'D-1') return 'Droga z pierwszeństwem';
  const limit = /^B-33-(\d+)$/.exec(sign);
  return limit ? `${limit[1]} kilometrów na godzinę` : undefined;
}

export function signCaption(label: string): string {
  const sign = code(label);
  const limit = /^B-33-(\d+)$/.exec(sign);
  if (limit) return `Max ${limit[1]} km/h`;
  if (sign === 'B-20') return 'STOP · zatrzymaj się';
  const name = label.replace(/^[A-Z]-\S+\s+/, '').replace(/^Niebezpieczn[ye]\s+/i, '');
  return name.charAt(0).toUpperCase() + name.slice(1);
}

export function compareSigns(a: TrackedSign, b: TrackedSign): number {
  return (
    signGroup(a.classes[0]?.label) - signGroup(b.classes[0]?.label) || b.box.score - a.box.score
  );
}
