import { Platform } from 'react-native';
import type { TensorflowModelDelegate } from 'react-native-fast-tflite';
import { create } from 'zustand';
import type { RecognitionFrame } from '../camera/useRecognition';
import { deviceModule } from '../native';
import type { Settings } from '../store/app';
import type { FrameSample, RunReport, TelemetrySample } from './metrics';

interface Session {
  settings: Settings;
  contractVersion: number;
  plannedMs: number;
  armedAt: number;
  startTime: number | null;
  frames: FrameSample[];
  telemetry: TelemetrySample[];
  timer?: ReturnType<typeof setTimeout>;
  sampler?: ReturnType<typeof setInterval>;
}

interface BenchmarkState {
  phase: 'idle' | 'waiting' | 'running';
  report: RunReport | null;
  elapsedMs: number;
  frameCount: number;
  plannedMs: number;
}

export const useBenchmark = create<BenchmarkState>(() => ({
  phase: 'idle',
  report: null,
  elapsedMs: 0,
  frameCount: 0,
  plannedMs: 0,
}));

let session: Session | null = null;

async function sample(current: Session) {
  if (current.startTime === null) return;
  const elapsedMs = Math.max(0, Date.now() - current.startTime);
  try {
    const telemetry = await deviceModule.sample();
    if (session === current) current.telemetry.push({ elapsedMs, ...telemetry });
  } catch {
    // A missing native reading should not interrupt a timed run.
  }
}

export function beginBenchmark(plannedMs: number, settings: Settings, contractVersion: number) {
  if (session) return;
  const current: Session = {
    settings,
    contractVersion,
    plannedMs,
    armedAt: Date.now(),
    startTime: null,
    frames: [],
    telemetry: [],
  };
  session = current;
  useBenchmark.setState({ phase: 'waiting', report: null, elapsedMs: 0, frameCount: 0, plannedMs });
  current.timer = setTimeout(() => finishBenchmark('interrupted'), 20_000);
}

export function captureBenchmark(frame: RecognitionFrame, delegate: TensorflowModelDelegate) {
  const current = session;
  if (!current || frame.capturedAt < current.armedAt) return;

  if (current.startTime === null) {
    current.startTime = frame.capturedAt;
    clearTimeout(current.timer);
    current.timer = setTimeout(() => finishBenchmark('complete'), current.plannedMs);
    current.sampler = setInterval(() => {
      const elapsedMs = Math.min(current.plannedMs, Date.now() - (current.startTime ?? Date.now()));
      useBenchmark.setState({ elapsedMs, frameCount: current.frames.length });
      void sample(current);
    }, 1_000);
    useBenchmark.setState({ phase: 'running' });
    void sample(current);
    return;
  }

  const elapsedMs = frame.capturedAt - current.startTime;
  if (elapsedMs > current.plannedMs) return;
  current.frames.push({ ...frame.times, elapsedMs, detections: frame.detections, delegate });
}

export function finishBenchmark(status: RunReport['status']) {
  const current = session;
  if (!current) return;
  session = null;
  clearTimeout(current.timer);
  clearInterval(current.sampler);
  const start = current.startTime ?? current.armedAt;
  const durationMs =
    status === 'complete'
      ? current.plannedMs
      : current.startTime === null
        ? 0
        : Math.min(current.plannedMs, Math.max(0, Date.now() - start));
  useBenchmark.setState({
    phase: 'idle',
    elapsedMs: durationMs,
    frameCount: current.frames.length,
    report: {
      schemaVersion: 1,
      status,
      durationMs,
      startedAt: new Date(start).toISOString(),
      plannedMs: current.plannedMs,
      platform: Platform.OS,
      platformVersion: String(Platform.Version),
      contractVersion: current.contractVersion,
      settings: current.settings,
      frames: current.frames,
      telemetry: [...current.telemetry].sort((a, b) => a.elapsedMs - b.elapsedMs),
    },
  });
}
