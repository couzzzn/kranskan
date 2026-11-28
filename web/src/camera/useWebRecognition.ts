import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { captureBenchmark, finishBenchmark } from '../benchmark/session';
import type { Size } from '../ml/letterbox';
import {
  loadModelSessions,
  type ModelAssets,
  type ModelSessions,
  type Provider,
} from '../ml/models';
import type { RgbImage } from '../ml/pixels';
import { runPipeline, type PipelineResult } from '../ml/pipeline';
import type { TrackerState } from '../ml/tracker';
import { useStore, type Settings } from '../store/app';

export interface RecognitionFrame extends Omit<PipelineResult, 'tracker'> {
  frame: Size;
  provider: Provider;
  capturedAt: number;
}

export type CameraIssue = 'permission' | 'noCamera' | 'cameraFailure' | 'insecure' | 'modelFailure';
export type Facing = 'environment' | 'user';

function readRgb(
  source: HTMLVideoElement | HTMLImageElement,
  canvas: HTMLCanvasElement,
): RgbImage | null {
  const video = source instanceof HTMLVideoElement;
  const width = video ? source.videoWidth : source.naturalWidth;
  const height = video ? source.videoHeight : source.naturalHeight;
  if (!width || !height) return null;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) return null;
  context.drawImage(source, 0, 0, width, height);
  const rgba = context.getImageData(0, 0, width, height).data;
  const pixels = new Uint8Array(width * height * 3);
  for (let input = 0, output = 0; input < rgba.length; input += 4, output += 3) {
    pixels[output] = rgba[input];
    pixels[output + 1] = rgba[input + 1];
    pixels[output + 2] = rgba[input + 2];
  }
  return { width, height, pixels };
}

function wake() {
  return navigator.wakeLock?.request('screen').catch(() => undefined);
}

function announce(labels: string[], language: Settings['language']) {
  const synthesis = window.speechSynthesis;
  if (!synthesis || !labels.length) return;
  const lang = language === 'system' ? navigator.language : language;
  const voice = synthesis
    .getVoices()
    .find(
      (item) =>
        item.localService && item.lang.toLowerCase().startsWith(lang.slice(0, 2).toLowerCase()),
    );
  if (!voice) return;
  const utterance = new SpeechSynthesisUtterance(labels.join(', '));
  utterance.voice = voice;
  utterance.lang = voice.lang;
  synthesis.speak(utterance);
}

interface Engine {
  promise: Promise<ModelSessions>;
  inference?: Promise<PipelineResult>;
}

function releaseEngine(engine: Engine | null) {
  if (!engine) return;
  void engine.promise.then(
    async (loaded) => {
      await engine.inference?.catch(() => undefined);
      await loaded.release();
    },
    () => undefined,
  );
}

export function useWebRecognition(
  video: RefObject<HTMLVideoElement | null>,
  assets: ModelAssets | null,
  enabled: boolean,
  facing: Facing,
) {
  const [visible, setVisible] = useState(!document.hidden);
  const [frame, setFrame] = useState<RecognitionFrame | null>(null);
  const [active, setActive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [issue, setIssue] = useState<CameraIssue | null>(null);
  const [mirrored, setMirrored] = useState(false);
  const [torchSupported, setTorchSupported] = useState(false);
  const [torch, setTorch] = useState(false);
  const variant = useStore((state) => state.settings?.variant ?? 'float');
  const preferred = useStore((state) => state.settings?.provider ?? 'webgpu');

  const stream = useRef<MediaStream | null>(null);
  const reading = useRef(false);
  const completed = useRef<Promise<void>>(Promise.resolve());
  const tracker = useRef<TrackerState>({ nextId: 1, tracks: [] });
  const canvas = useRef<HTMLCanvasElement | null>(null);
  const engine = useRef<Engine | null>(null);
  const generation = useRef(0);

  useEffect(() => {
    const changed = () => {
      setVisible(!document.hidden);
      if (document.hidden) finishBenchmark('interrupted');
    };
    document.addEventListener('visibilitychange', changed);
    return () => document.removeEventListener('visibilitychange', changed);
  }, []);

  useEffect(() => {
    tracker.current = { nextId: 1, tracks: [] };
    setFrame(null);
    setLoading(false);
    return () => {
      generation.current++;
      releaseEngine(engine.current);
      engine.current = null;
    };
  }, [assets, variant, preferred]);

  const analyze = useCallback(
    async (
      source: HTMLVideoElement | HTMLImageElement,
      live: boolean,
      current: () => boolean = () => true,
    ) => {
      if (reading.current) {
        if (live) return;
        await completed.current;
      }
      const settings = useStore.getState().settings;
      if (!settings || !assets?.files || reading.current || !current()) return;
      reading.current = true;
      let complete!: () => void;
      completed.current = new Promise<void>((resolve) => {
        complete = resolve;
      });
      const revision = generation.current;
      const media = stream.current;
      const relevant = () =>
        current() &&
        revision === generation.current &&
        !document.hidden &&
        (!live || stream.current === media);
      let pending = engine.current;

      try {
        const started = performance.now();
        const unpacked = readRgb(source, (canvas.current ??= document.createElement('canvas')));
        if (!unpacked) return;
        const resizedAt = performance.now();
        if (!pending) {
          setLoading(true);
          pending = {
            promise: loadModelSessions(assets, settings.variant, settings.provider),
          };
          engine.current = pending;
        }
        const run = (entry: Engine, session: ModelSessions) => {
          entry.inference = runPipeline(
            unpacked,
            assets.contract,
            assets.labels,
            settings,
            session.detect,
            session.classifier,
            live ? tracker.current : null,
            () => performance.now(),
          );
          return entry.inference;
        };
        let session = await pending.promise;
        if (!relevant()) return;
        let processed: PipelineResult;
        try {
          processed = await run(pending, session);
        } catch (error) {
          if (session.provider !== 'webgpu' || !relevant()) throw error;
          releaseEngine(pending);
          pending = { promise: loadModelSessions(assets, settings.variant, 'wasm') };
          engine.current = pending;
          session = await pending.promise;
          if (!relevant()) return;
          processed = await run(pending, session);
        }
        if (!relevant()) return;
        const { tracker: next, ...result } = processed;
        if (live && next) tracker.current = next;
        const conversion = resizedAt - started;
        result.times.resizeMs += conversion;
        result.times.totalMs += conversion;
        const output = {
          ...result,
          signs: result.signs.filter((sign) => sign.confirmed && sign.classes.length),
          frame: { width: unpacked.width, height: unpacked.height },
          provider: session.provider,
          capturedAt: Date.now(),
        };
        setFrame(output);
        const fresh = useStore.getState().record(output);
        if (live) captureBenchmark(output, session.provider);
        if (settings.speech)
          announce(
            fresh.map(({ label }) => label),
            settings.language,
          );
      } catch {
        if (pending && engine.current === pending) {
          engine.current = null;
          releaseEngine(pending);
        }
        if (!relevant()) return;
        setIssue('modelFailure');
        finishBenchmark('interrupted');
        throw new Error('Recognition failed');
      } finally {
        reading.current = false;
        complete();
        if (revision === generation.current) setLoading(false);
      }
    },
    [assets],
  );

  useEffect(() => {
    const element = video.current;
    if (!enabled || !visible || !element) return;
    let ended = false;
    let failed = false;
    let handle: number | undefined;
    let last = -Infinity;
    let lock: WakeLockSentinel | undefined;

    const viaVideo = typeof element.requestVideoFrameCallback === 'function';
    function next() {
      if (ended || failed || !assets?.files) return;
      handle = viaVideo ? element!.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
    }
    function tick(now: number) {
      const fps = useStore.getState().settings?.targetFps ?? 12;
      if (!reading.current && now - last >= 1000 / fps) {
        last = now;
        void analyze(element!, true).catch(() => {
          failed = true;
        });
      }
      next();
    }
    async function open() {
      if (!navigator.mediaDevices?.getUserMedia) {
        setIssue('insecure');
        return;
      }
      try {
        setIssue(null);
        setFrame(null);
        tracker.current = { nextId: 1, tracks: [] };
        const media = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        if (ended) {
          media.getTracks().forEach((track) => track.stop());
          return;
        }
        stream.current = media;
        const track = media.getVideoTracks()[0];
        setMirrored((track.getSettings().facingMode ?? facing) === 'user');
        setTorchSupported(
          Boolean((track.getCapabilities?.() as { torch?: boolean } | undefined)?.torch),
        );
        setTorch(false);
        element!.srcObject = media;
        await element!.play();
        if (ended) return;
        setActive(true);
        if (assets?.files) {
          void wake()?.then((value) => {
            if (ended) void value?.release();
            else lock = value;
          });
          next();
        }
      } catch (error) {
        if (ended) return;
        stream.current?.getTracks().forEach((track) => track.stop());
        stream.current = null;
        const name = error instanceof DOMException ? error.name : '';
        setIssue(
          name === 'NotAllowedError' || name === 'SecurityError'
            ? 'permission'
            : name === 'NotFoundError' || name === 'OverconstrainedError'
              ? 'noCamera'
              : 'cameraFailure',
        );
        finishBenchmark('interrupted');
      }
    }
    void open();
    return () => {
      ended = true;
      if (handle !== undefined) {
        if (viaVideo) element.cancelVideoFrameCallback(handle);
        else cancelAnimationFrame(handle);
      }
      stream.current?.getTracks().forEach((track) => track.stop());
      stream.current = null;
      element.srcObject = null;
      void lock?.release().catch(() => undefined);
      setActive(false);
      setTorchSupported(false);
      setTorch(false);
      if (useStore.getState().settings?.speech) window.speechSynthesis?.cancel();
    };
  }, [enabled, visible, video, facing, assets, analyze]);

  async function toggleTorch() {
    const track = stream.current?.getVideoTracks()[0];
    if (!track) return;
    const constraint: MediaTrackConstraintSet & { torch: boolean } = { torch: !torch };
    try {
      await track.applyConstraints({ advanced: [constraint] });
      setTorch(!torch);
    } catch {
      setTorchSupported(false);
    }
  }

  return {
    frame,
    active,
    loading,
    issue,
    mirrored,
    torch,
    torchSupported,
    toggleTorch,
    analyze,
    setIssue,
    setFrame,
  };
}
