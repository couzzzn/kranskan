import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { captureBenchmark, finishBenchmark } from '../benchmark/session';
import type { ModelAssets } from '../ml/models';
import { adaptFrameRate } from './frameRate';
import { RecognitionClient } from './recognitionClient';
import type { WorkerResult } from './workerProtocol';
import { useStore, type Settings } from '../store/app';

export interface RecognitionFrame extends WorkerResult {
  capturedAt: number;
}

export type CameraIssue =
  'permission' | 'noCamera' | 'cameraFailure' | 'insecure' | 'modelFailure' | 'cameraInterrupted';
export type Facing = 'environment' | 'user';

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

export function useWebRecognition(
  video: RefObject<HTMLVideoElement | null>,
  assets: ModelAssets | null,
  enabled: boolean,
  facing: Facing,
) {
  const [restart, setRestart] = useState(0);
  const [aspectRatio, setAspectRatio] = useState(16 / 9);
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
  const resetTracker = useRef(true);
  const slowFrames = useRef(0);
  const engine = useRef<RecognitionClient | null>(null);
  const generation = useRef(0);

  useEffect(() => {
    const changed = () => {
      setVisible(!document.hidden);
      if (document.hidden) {
        if (stream.current) setIssue('cameraInterrupted');
        finishBenchmark('interrupted');
      }
    };
    const restored = () => {
      setVisible(!document.hidden);
      setRestart((value) => value + 1);
    };
    document.addEventListener('visibilitychange', changed);
    window.addEventListener('pageshow', restored);
    return () => {
      document.removeEventListener('visibilitychange', changed);
      window.removeEventListener('pageshow', restored);
    };
  }, []);

  useEffect(() => {
    resetTracker.current = true;
    setFrame(null);
    setLoading(false);
    return () => {
      generation.current++;
      engine.current?.close();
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
        if (!pending) {
          setLoading(true);
          pending = new RecognitionClient(assets, settings, settings.provider);
          engine.current = pending;
        }
        await pending.ready;
        if (!relevant()) return;
        const started = performance.now();
        const bitmap = await createImageBitmap(source);
        if (!relevant()) {
          bitmap.close();
          return;
        }
        const conversion = performance.now() - started;
        const reset = resetTracker.current;
        resetTracker.current = false;
        const result = await pending.analyze(bitmap, settings, live, reset);
        if (!relevant()) return;
        result.times.totalMs += conversion;
        if (live) {
          const rate = adaptFrameRate(settings.targetFps, slowFrames.current, result.times.totalMs);
          slowFrames.current = rate.slowFrames;
          if (rate.targetFps !== settings.targetFps)
            useStore.getState().setSettings({ targetFps: rate.targetFps });
        }
        const output: RecognitionFrame = {
          ...result,
          signs: result.signs.filter((sign) => sign.confirmed && sign.classes.length),
          capturedAt: Date.now(),
        };
        setFrame(output);
        const fresh = useStore.getState().record(output);
        if (live) captureBenchmark(output, result.provider);
        if (settings.speech)
          announce(
            fresh.map(({ label }) => label),
            settings.language,
          );
      } catch {
        if (pending && engine.current === pending) {
          engine.current = null;
          pending.close();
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
    slowFrames.current = 0;
    let lock: WakeLockSentinel | undefined;
    let retry: ReturnType<typeof setTimeout> | undefined;

    const resized = () => setAspectRatio(element.videoWidth / element.videoHeight || 16 / 9);
    element.addEventListener('resize', resized);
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
        if (useStore.getState().settings) setLoading(true);
        setFrame(null);
        resetTracker.current = true;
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
        track.onended = () => {
          if (ended) return;
          failed = true;
          media.getTracks().forEach((track) => {
            track.onended = null;
            track.stop();
          });
          stream.current = null;
          element!.srcObject = null;
          engine.current?.close();
          engine.current = null;
          setActive(false);
          setFrame(null);
          setIssue('cameraInterrupted');
          finishBenchmark('interrupted');
          retry = setTimeout(() => setRestart((value) => value + 1), 500);
        };
        setMirrored((track.getSettings().facingMode ?? facing) === 'user');
        setTorchSupported(
          Boolean((track.getCapabilities?.() as { torch?: boolean } | undefined)?.torch),
        );
        setTorch(false);
        element!.srcObject = media;
        await element!.play();
        if (ended || failed) return;
        setAspectRatio(element!.videoWidth / element!.videoHeight || 16 / 9);
        setIssue(null);
        setLoading(false);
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
        stream.current?.getTracks().forEach((track) => {
          track.onended = null;
          track.stop();
        });
        stream.current = null;
        const name = error instanceof DOMException ? error.name : '';
        setIssue(
          name === 'NotAllowedError' || name === 'SecurityError'
            ? 'permission'
            : name === 'NotFoundError' || name === 'OverconstrainedError'
              ? 'noCamera'
              : 'cameraFailure',
        );
        setLoading(false);
        finishBenchmark('interrupted');
      }
    }
    void open();
    return () => {
      ended = true;
      element.removeEventListener('resize', resized);
      generation.current++;
      clearTimeout(retry);
      resetTracker.current = true;
      engine.current?.close();
      engine.current = null;
      if (handle !== undefined) {
        if (viaVideo) element.cancelVideoFrameCallback(handle);
        else cancelAnimationFrame(handle);
      }
      stream.current?.getTracks().forEach((track) => {
        track.onended = null;
        track.stop();
      });
      stream.current = null;
      element.srcObject = null;
      void lock?.release().catch(() => undefined);
      setActive(false);
      setTorchSupported(false);
      setTorch(false);
      if (useStore.getState().settings?.speech) window.speechSynthesis?.cancel();
    };
  }, [enabled, visible, video, facing, assets, analyze, restart]);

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
    aspectRatio,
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
