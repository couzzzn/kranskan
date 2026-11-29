import { afterEach, expect, test, vi } from 'vitest';
import { createSignSpeaker } from '../src/camera/speech';
import { compareSigns, signGroup, spokenSign } from '../src/ml/signs';
import { trackDetections, trackingSteps, type TrackedSign } from '../src/ml/tracker';
import { pipelineDefaults, runPipeline } from '../src/ml/pipeline';
import { contract, labels } from './parity-fixture';

const box = (index: number) => ({
  x1: index * 0.08,
  x2: index * 0.08 + 0.05,
  y1: 0.2,
  y2: 0.25,
  score: 1 - index * 0.02,
});
const classification = (label: string) => [{ classId: labels.indexOf(label), label, score: 0.9 }];

class Utterance {
  lang = '';
  voice: SpeechSynthesisVoice | null = null;
  onend?: () => void;
  onerror?: () => void;
  constructor(public text: string) {}
}
function speech() {
  vi.stubGlobal('SpeechSynthesisUtterance', Utterance);
  const synthesis = {
    getVoices: vi.fn(() => [] as SpeechSynthesisVoice[]),
    speak: vi.fn<(utterance: Utterance) => void>(),
    cancel: vi.fn(),
  };
  const speaker = createSignSpeaker(synthesis as unknown as SpeechSynthesis);
  return { speaker, synthesis, utterance: (i: number) => synthesis.speak.mock.calls[i][0] };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

test('every model label has a group; result order is priority, prohibitory, mandatory, warning', () => {
  expect(labels.every((label) => signGroup(label) >= 1 && signGroup(label) <= 8)).toBe(true);
  const signs: TrackedSign[] = ['Curve Left', 'Keep Right', 'Limit 50', 'Stop'].map((label, i) => ({
    id: i,
    confirmed: true,
    box: box(i),
    classes: classification(label),
  }));
  expect(signs.sort(compareSigns).map((sign) => sign.classes[0].label)).toEqual([
    'Stop',
    'Limit 50',
    'Keep Right',
    'Curve Left',
  ]);
  expect(signGroup('Unsupported sign')).toBe(9);
  expect(spokenSign('Main Road')).toBe('main road sign');
  expect(spokenSign('No Entry')).toBeUndefined();
});

test('known priority signs are processed before more confident lower groups within the crop budget', () => {
  const boxes = Array.from({ length: 10 }, (_, i) => box(i));
  const previous = trackDetections({ nextId: 1, tracks: [] }, boxes, 0, 1, (value) =>
    classification(value === boxes[9] ? 'Stop' : value === boxes[8] ? 'Limit 50' : 'Curve Left'),
  );
  const steps = trackingSteps(previous.state, boxes, 400, 1, 3);
  const processed = [];
  let step = steps.next();
  while (!step.done) {
    processed.push(step.value);
    const i = boxes.indexOf(step.value);
    step = steps.next(classification(i === 9 ? 'Stop' : i === 8 ? 'Limit 50' : 'Curve Left'));
  }
  expect(processed).toEqual([boxes[9], boxes[8], boxes[0]]);
  expect(step.value.signs).toHaveLength(3);
});

test('new detections get classified instead of being starved by known signs', () => {
  const first = box(0),
    added = box(1);
  const previous = trackDetections({ nextId: 1, tracks: [] }, [first], 0, 1, () =>
    classification('Curve Left'),
  );
  const steps = trackingSteps(previous.state, [first, added], 100, 1, 1);
  expect(steps.next().value).toEqual(added);
});

test('ten detector boxes respect the three-crop default and results follow group order', async () => {
  const spec = structuredClone(contract);
  spec.detector.output.shape = [1, 5, 10];
  const raw = new Float32Array(50);
  for (let i = 0; i < 10; i++) {
    raw[i] = 0.05 + i * 0.09;
    raw[10 + i] = 0.5;
    raw[20 + i] = 0.05;
    raw[30 + i] = 0.05;
    raw[40 + i] = 0.99 - i * 0.01;
  }
  const run = vi.fn(() => {
    const output = new Float32Array(labels.length);
    output[[6, 10, 4][run.mock.calls.length - 1]] = 1;
    return output;
  });
  const result = await runPipeline(
    { width: 1, height: 1, pixels: new Uint8Array(3) },
    spec,
    labels,
    pipelineDefaults(spec),
    () => raw,
    { variant: 'float', run },
    null,
    Date.now,
  );
  expect(result.detections).toBe(10);
  expect(run).toHaveBeenCalledTimes(3);
  expect(result.signs.map((sign) => sign.classes[0].label)).toEqual([
    'Stop',
    'Keep Right',
    'Curve Left',
  ]);
});

test('English announcements run one at a time, filter other groups and deduplicate frames', () => {
  const { speaker, synthesis, utterance } = speech();
  speaker.announce(['Limit 50', 'No Entry', 'Stop', 'Limit 50', 'Curve Left']);
  expect(synthesis.speak).toHaveBeenCalledTimes(1);
  expect(utterance(0)).toMatchObject({ text: 'stop sign', lang: 'en-US' });
  speaker.announce(['Limit 50', 'Stop']);
  utterance(0).onend?.();
  expect(synthesis.speak).toHaveBeenCalledTimes(2);
  expect(utterance(1).text).toBe('50 kilometers per hour');
  utterance(1).onend?.();
  speaker.announce(['Stop', 'Limit 50']);
  expect(synthesis.speak).toHaveBeenCalledTimes(2);
});

test('announcements use an English voice independently of UI locale and advance on errors', () => {
  const { speaker, synthesis, utterance } = speech();
  const english = { lang: 'en-GB', localService: true } as SpeechSynthesisVoice;
  synthesis.getVoices.mockReturnValue([
    { lang: 'pl-PL', localService: true } as SpeechSynthesisVoice,
    english,
  ]);
  speaker.announce(['Limit 30', 'Main Road']);
  expect(utterance(0)).toMatchObject({ text: 'main road sign', lang: 'en-GB', voice: english });
  utterance(0).onerror?.();
  expect(utterance(1).text).toBe('30 kilometers per hour');
});

test('waiting announcements follow the current scene and cancel prevents late callbacks from speaking', () => {
  vi.useFakeTimers();
  const { speaker, synthesis, utterance } = speech();
  speaker.announce(['Stop', 'Limit 50']);
  speaker.announce(['Stop', 'Limit 80']);
  utterance(0).onend?.();
  expect(utterance(1).text).toBe('80 kilometers per hour');
  utterance(1).onend?.();
  vi.advanceTimersByTime(5000);
  speaker.announce(['Stop', 'Limit 60']);
  expect(synthesis.speak).toHaveBeenCalledTimes(3);
  speaker.cancel();
  utterance(2).onend?.();
  expect(synthesis.speak).toHaveBeenCalledTimes(3);
  expect(synthesis.cancel).toHaveBeenCalledOnce();
});
