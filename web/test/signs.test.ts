import { afterEach, expect, test, vi } from 'vitest';
import { createSignSpeaker } from '../src/camera/speech';
import { compareSigns, signCaption, signGroup, spokenSign } from '../src/ml/signs';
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
const named = (code: string) => {
  const label = labels.find((item) => item.startsWith(code + ' '));
  if (!label) throw new Error(`No model label for ${code}`);
  return label;
};
const STOP = named('B-20');
const MAIN_ROAD = named('D-1');
const GIVE_WAY = named('A-7');
const NO_ENTRY = named('B-2');
const KEEP_RIGHT = named('C-9');
const CURVE_LEFT = named('A-2');
const LIMIT = (kmh: number) => named(`B-33-${kmh}`);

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
    resume: vi.fn(),
  };
  const speaker = createSignSpeaker(synthesis as unknown as SpeechSynthesis);
  return { speaker, synthesis, utterance: (i: number) => synthesis.speak.mock.calls[i][0] };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

test('every model label has a group; result order is priority, prohibitory, mandatory, warning', () => {
  expect(
    labels
      .filter((label) => label !== 'Unknown')
      .every((label) => signGroup(label) >= 1 && signGroup(label) <= 8),
  ).toBe(true);
  const signs: TrackedSign[] = [CURVE_LEFT, KEEP_RIGHT, LIMIT(50), STOP].map((label, i) => ({
    id: i,
    confirmed: true,
    box: box(i),
    classes: classification(label),
  }));
  expect(signs.sort(compareSigns).map((sign) => sign.classes[0].label)).toEqual([
    STOP,
    LIMIT(50),
    KEEP_RIGHT,
    CURVE_LEFT,
  ]);
  expect(signGroup('Unsupported sign')).toBe(9);
  expect(spokenSign(MAIN_ROAD)).toBe('Droga z pierwszeństwem');
  expect(spokenSign(NO_ENTRY)).toBeUndefined();
});

test('tracking keeps the detector candidate order instead of rescheduling by group', () => {
  const boxes = Array.from({ length: 10 }, (_, i) => box(i));
  const previous = trackDetections({ nextId: 1, tracks: [] }, boxes, 0, 1, (value) =>
    classification(value === boxes[9] ? STOP : CURVE_LEFT),
  );
  const steps = trackingSteps(previous.state, boxes.slice(0, 3), 400, 1);
  const processed = [];
  let step = steps.next();
  while (!step.done) {
    processed.push(step.value);
    step = steps.next(classification(CURVE_LEFT));
  }
  expect(processed).toEqual(boxes.slice(0, 3));
  expect(step.value.signs).toHaveLength(3);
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
    output[
      [CURVE_LEFT, KEEP_RIGHT, STOP].map((label) => labels.indexOf(label))[
        run.mock.calls.length - 1
      ]
    ] = 1;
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
  expect(result.signs.map((sign) => sign.classes[0].label)).toEqual([STOP, KEEP_RIGHT, CURVE_LEFT]);
});

test('Polish announcements run one at a time, filter other groups and deduplicate frames', () => {
  const { speaker, synthesis, utterance } = speech();
  speaker.announce([LIMIT(50), NO_ENTRY, STOP, LIMIT(50), CURVE_LEFT]);
  expect(synthesis.speak).toHaveBeenCalledTimes(1);
  expect(utterance(0)).toMatchObject({ text: 'Stop', lang: 'pl-PL' });
  speaker.announce([LIMIT(50), STOP]);
  utterance(0).onend?.();
  expect(synthesis.speak).toHaveBeenCalledTimes(2);
  expect(utterance(1).text).toBe('50 kilometrów na godzinę');
  utterance(1).onend?.();
  speaker.announce([STOP, LIMIT(50)]);
  expect(synthesis.speak).toHaveBeenCalledTimes(2);
});

test('announcements use a Polish voice independently of UI locale and advance on errors', () => {
  const { speaker, synthesis, utterance } = speech();
  const polish = { lang: 'pl-PL', localService: true } as SpeechSynthesisVoice;
  synthesis.getVoices.mockReturnValue([
    { lang: 'en-US', localService: true } as SpeechSynthesisVoice,
    polish,
  ]);
  speaker.announce([LIMIT(30), MAIN_ROAD]);
  expect(utterance(0)).toMatchObject({
    text: 'Droga z pierwszeństwem',
    lang: 'pl-PL',
    voice: polish,
  });
  utterance(0).onerror?.();
  expect(utterance(1).text).toBe('30 kilometrów na godzinę');
});

test('waiting announcements follow the current scene and cancel prevents late callbacks from speaking', () => {
  vi.useFakeTimers();
  const { speaker, synthesis, utterance } = speech();
  speaker.announce([STOP, LIMIT(50)]);
  speaker.announce([STOP, LIMIT(80)]);
  utterance(0).onend?.();
  expect(utterance(1).text).toBe('80 kilometrów na godzinę');
  utterance(1).onend?.();
  vi.advanceTimersByTime(5000);
  speaker.announce([STOP, LIMIT(60)]);
  expect(synthesis.speak).toHaveBeenCalledTimes(3);
  speaker.cancel();
  utterance(2).onend?.();
  expect(synthesis.speak).toHaveBeenCalledTimes(3);
  expect(synthesis.cancel).toHaveBeenCalledOnce();
});

test.each([1, 5])(
  'single signs still confirm at %i FPS without priority changing recognition',
  async (targetFps) => {
    const spec = structuredClone(contract);
    spec.detector.output.shape = [1, 5, 1];
    const raw = new Float32Array([0.5, 0.5, 0.25, 0.25, 0.9]);
    const output = new Float32Array(labels.length);
    output[labels.indexOf(STOP)] = 0.95;
    const frame = { width: 1, height: 1, pixels: new Uint8Array(3) };
    const options = { ...pipelineDefaults(spec), targetFps };
    const classifier = { variant: 'float' as const, run: () => output };
    const first = await runPipeline(
      frame,
      spec,
      labels,
      options,
      () => raw,
      classifier,
      { nextId: 1, tracks: [] },
      () => 0,
    );
    const second = await runPipeline(
      frame,
      spec,
      labels,
      options,
      () => raw,
      classifier,
      first.tracker,
      () => 1000 / targetFps,
    );
    expect(second.signs).toHaveLength(1);
    expect(second.signs[0]).toMatchObject({
      id: first.signs[0].id,
      confirmed: true,
      classes: [{ label: STOP }],
    });
  },
);

test('uncertain detections remain visible as Unknown and known votes cannot hide them', async () => {
  const spec = structuredClone(contract);
  spec.detector.output.shape = [1, 5, 1];
  const frame = { width: 1, height: 1, pixels: new Uint8Array(3) };
  const raw = new Float32Array([0.5, 0.5, 0.25, 0.25, 0.9]);
  const output = new Float32Array(labels.length);
  output[labels.indexOf(STOP)] = 0.99;
  const options = pipelineDefaults(spec);
  const classifier = { variant: 'float' as const, run: () => output };
  const first = await runPipeline(
    frame,
    spec,
    labels,
    options,
    () => raw,
    classifier,
    { nextId: 1, tracks: [] },
    () => 0,
  );
  output.fill(0.01);
  output[labels.indexOf(NO_ENTRY)] = options.classificationThreshold * 0.75;
  const unknown = await runPipeline(
    frame,
    spec,
    labels,
    options,
    () => raw,
    classifier,
    first.tracker,
    () => 400,
  );
  expect(unknown.signs[0]).toMatchObject({
    confirmed: true,
    classes: [{ classId: -1, label: 'Unknown' }],
  });
  output.fill(0.01);
  output[labels.indexOf(STOP)] = 0.99;
  const known = await runPipeline(
    frame,
    spec,
    labels,
    options,
    () => raw,
    classifier,
    unknown.tracker,
    () => 800,
  );
  expect(known.signs[0].classes[0].label).toBe(STOP);
});

test('voice activation speaks synchronously, resumes Safari and then drains sign announcements', () => {
  const { speaker, synthesis, utterance } = speech();
  speaker.activate();
  expect(synthesis.resume).toHaveBeenCalledOnce();
  expect(utterance(0)).toMatchObject({ text: 'Głos włączony', lang: 'pl-PL' });
  speaker.announce([STOP, LIMIT(50)]);
  expect(synthesis.speak).toHaveBeenCalledTimes(1);
  utterance(0).onend?.();
  expect(utterance(1).text).toBe('Stop');
  utterance(1).onend?.();
  expect(utterance(2).text).toBe('50 kilometrów na godzinę');
});

test('activating again releases a silently blocked utterance', () => {
  const { speaker, utterance, synthesis } = speech();
  speaker.announce([STOP]);
  speaker.activate();
  speaker.announce([LIMIT(30)]);
  utterance(0).onend?.();
  expect(synthesis.speak).toHaveBeenCalledTimes(2);
  utterance(1).onend?.();
  expect(utterance(2).text).toBe('30 kilometrów na godzinę');
});

test('all eight application groups follow the requested order', () => {
  const representatives = [
    GIVE_WAY,
    NO_ENTRY,
    KEEP_RIGHT,
    named('D-42'),
    CURVE_LEFT,
    'T-1 Odległość',
    named('D-18'),
    'D-23 Stacja paliwowa',
  ];
  expect(representatives.map(signGroup)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  const signs: TrackedSign[] = representatives
    .map((label, index) => ({
      id: index,
      box: box(index),
      confirmed: true,
      classes: classification(label),
    }))
    .reverse();
  expect(signs.sort(compareSigns).map((sign) => sign.classes[0].label)).toEqual(representatives);
});

test('only Stop, yield, main road and numeric speed limits are spoken across the entire model', () => {
  const expected = labels.filter(
    (label) => [STOP, GIVE_WAY, MAIN_ROAD].includes(label) || /^B-33-\d+ /.test(label),
  );
  expect(labels.filter((label) => spokenSign(label) !== undefined)).toEqual(expected);
  expect(spokenSign(GIVE_WAY)).toBe('Ustąp pierwszeństwa');
  expect(spokenSign(named('D-2'))).toBeUndefined();
  expect(spokenSign(named('B-34'))).toBeUndefined();
  expect(spokenSign('Unknown')).toBeUndefined();
  for (const label of labels.filter((label) => /^B-33-\d+ /.test(label))) {
    const speed = label.split(' ', 1)[0].split('-')[2];
    expect(spokenSign(label)).toBe(`${speed} kilometrów na godzinę`);
  }
});

test('yield joins priority signs before speed limits in the Polish speech queue', () => {
  const { speaker, utterance, synthesis } = speech();
  speaker.announce([LIMIT(50), GIVE_WAY, STOP, MAIN_ROAD, NO_ENTRY, KEEP_RIGHT, CURVE_LEFT]);
  expect(utterance(0).text).toBe('Ustąp pierwszeństwa');
  utterance(0).onend?.();
  expect(utterance(1).text).toBe('Stop');
  utterance(1).onend?.();
  expect(utterance(2).text).toBe('Droga z pierwszeństwem');
  utterance(2).onend?.();
  expect(utterance(3).text).toBe('50 kilometrów na godzinę');
  utterance(3).onend?.();
  expect(synthesis.speak).toHaveBeenCalledTimes(4);
});

test('a Polish voice is preferred even when only a non-local Polish voice is available', () => {
  const { speaker, utterance, synthesis } = speech();
  const polish = { lang: 'pl-PL', localService: false } as SpeechSynthesisVoice;
  synthesis.getVoices.mockReturnValue([
    { lang: 'en-US', localService: true } as SpeechSynthesisVoice,
    polish,
  ]);
  speaker.announce([STOP]);
  expect(utterance(0)).toMatchObject({ lang: 'pl-PL', voice: polish });
});

test('overlay captions explain the recognized sign without the model code', () => {
  expect(signCaption(LIMIT(50))).toBe('Max 50 km/h');
  expect(signCaption(STOP)).toBe('STOP · zatrzymaj się');
  expect(signCaption(GIVE_WAY)).toBe('Ustąp pierwszeństwa');
  expect(signCaption(CURVE_LEFT)).toBe('Zakręt w lewo');
  expect(signCaption('Unknown')).toBe('Unknown');
  expect(labels.every((label) => signCaption(label).length > 0)).toBe(true);
});
