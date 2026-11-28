import { useCallback, useMemo } from 'react';
import { runAsync, useFrameProcessor, type Orientation } from 'react-native-vision-camera';
import { Worklets } from 'react-native-worklets-core';
import { useResizePlugin } from 'vision-camera-resize-plugin';
import type { ModelBundle, LoadedModels } from '../ml/models';
import type { PipelineOptions, StageTimes } from '../ml/pipeline';
import { runPipeline } from '../ml/pipeline';
import type { TrackerState, TrackedSign } from '../ml/tracker';
import { orientedSize, uprightRotation } from './geometry';
import type { Size } from '../ml/letterbox';

export interface RecognitionFrame {
  signs: TrackedSign[];
  frame: Size;
  detections: number;
  times: StageTimes;
  capturedAt: number;
  previewOrientation: Orientation;
}

export function useRecognition(
  bundle: ModelBundle,
  models: LoadedModels,
  options: PipelineOptions,
  fps: number,
  active: boolean,
  onResult: (frame: RecognitionFrame) => void,
  onError: (error: string) => void,
) {
  const { resize } = useResizePlugin();
  const publish = useMemo(() => Worklets.createRunOnJS(onResult), [onResult]);
  const fail = useMemo(() => Worklets.createRunOnJS(onError), [onError]);
  const tracker = useMemo(
    () => Worklets.createSharedValue<TrackerState>({ nextId: 1, tracks: [] }),
    [],
  );
  const lastStart = useMemo(() => Worklets.createSharedValue(0), []);
  const failed = useMemo(() => Worklets.createSharedValue(false), []);
  const preview = useMemo(() => Worklets.createSharedValue<Orientation>('portrait'), []);
  const onPreviewOrientationChanged = useCallback(
    (value: Orientation) => {
      preview.value = value;
    },
    [preview],
  );
  const orientation = useMemo(() => Worklets.createSharedValue(''), []);
  const { detector, classifier } = models;
  const { contract, labels } = bundle;

  const processor = useFrameProcessor(
    (frame) => {
      'worklet';
      if (!active || failed.value) return;
      runAsync(frame, () => {
        'worklet';
        const startedAt = performance.now();
        // Allow for camera timestamp jitter around a 30 FPS stream.
        if (startedAt - lastStart.value < 1000 / fps - 3) return;
        lastStart.value = startedAt;

        try {
          const previewOrientation = preview.value;
          const rotation = uprightRotation(frame.orientation, previewOrientation);
          const dimensions = orientedSize(frame.width, frame.height, rotation);
          const orientationKey = `${rotation}/${dimensions.width}/${dimensions.height}/${frame.isMirrored}`;
          if (orientation.value !== orientationKey) {
            orientation.value = orientationKey;
            tracker.value = { nextId: tracker.value.nextId, tracks: [] };
          }
          const pixels = resize(frame, {
            rotation,
            mirror: frame.isMirrored,
            pixelFormat: 'rgb',
            dataType: 'uint8',
          });
          const result = runPipeline(
            { ...dimensions, pixels },
            contract,
            labels,
            options,
            (input) => detector.runSync([input])[0] as Float32Array,
            options.variant === 'int8'
              ? { variant: 'int8', run: (input) => classifier.runSync([input])[0] as Int8Array }
              : {
                  variant: 'float',
                  run: (input) => classifier.runSync([input])[0] as Float32Array,
                },
            tracker.value,
            () => performance.now(),
            startedAt,
          );
          if (result.tracker) tracker.value = result.tracker;
          void publish({
            signs: result.signs.filter((sign) => sign.confirmed && sign.classes.length > 0),
            frame: dimensions,
            detections: result.detections,
            times: result.times,
            capturedAt: Date.now(),
            previewOrientation,
          });
        } catch (error) {
          failed.value = true;
          // JSI can throw native errors from either the resizer or the selected delegate.
          void fail(error instanceof Error ? error.message : String(error));
        }
      });
    },
    [
      active,
      failed,
      fps,
      lastStart,
      tracker,
      orientation,
      preview,
      resize,
      contract,
      labels,
      options,
      detector,
      classifier,
      publish,
      fail,
    ],
  );
  return { processor, onPreviewOrientationChanged };
}
