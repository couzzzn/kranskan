import Ionicons from '@expo/vector-icons/Ionicons';
import { useIsFocused } from '@react-navigation/native';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  AppState,
  Linking,
  Modal,
  PermissionsAndroid,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { useSharedValue } from 'react-native-reanimated';
import { SafeAreaView } from 'react-native-safe-area-context';
import {
  Camera,
  useCameraDevice,
  useCameraFormat,
  type CameraDevice,
  type CameraPermissionStatus,
  type Orientation,
} from 'react-native-vision-camera';
import { captureBenchmark, finishBenchmark, useBenchmark } from '../benchmark/session';
import { useRecognition, type RecognitionFrame } from '../camera/useRecognition';
import { useLocale } from '../i18n';
import type { Size } from '../ml/letterbox';
import { delegateOrder, loadModels, type LoadedModels, type ModelBundle } from '../ml/models';
import type { Routes } from '../navigation';
import { useSettings, useStore, type HistoryItem } from '../store/app';
import { Action, EmptyState, styles } from '../ui/components';
import { SignOverlay } from '../ui/SignOverlay';
import { colors } from '../ui/theme';

function CameraFeed({
  device,
  active,
  torch,
  size,
  bundle,
  models,
  onError,
}: {
  device: CameraDevice;
  active: boolean;
  torch: boolean;
  size: Size;
  bundle: ModelBundle;
  models: LoadedModels;
  onError: (message: string, delegate: boolean) => void;
}) {
  const { t } = useLocale();
  const settings = useSettings();
  const result = useSharedValue<RecognitionFrame | null>(null);
  const lastUpdate = useRef(0);
  const accepting = useRef(false);
  const display = useRef<Orientation>('portrait');
  const liveTimes = useRef<number[]>([]);
  const [debug, setDebug] = useState<{ fps: number; ms: number; count: number } | null>(null);
  const format = useCameraFormat(device, [
    { videoResolution: { width: 1280, height: 720 } },
    { fps: 30 },
  ]);

  useEffect(() => {
    accepting.current = active;
    if (!active) {
      result.value = null;
      liveTimes.current = [];
      lastUpdate.current = 0;
      setDebug(null);
    }
    return () => {
      accepting.current = false;
    };
  }, [active, result]);

  const onResult = useCallback(
    (frame: RecognitionFrame) => {
      if (!accepting.current || AppState.currentState !== 'active') return;
      if (frame.previewOrientation !== display.current) return;
      result.value = frame;
      captureBenchmark(frame, models.delegate);
      if (settings.debug) {
        liveTimes.current = [
          ...liveTimes.current.filter((at) => frame.capturedAt - at <= 2_000),
          frame.capturedAt,
        ];
      }
      if (frame.capturedAt - lastUpdate.current >= 200) {
        lastUpdate.current = frame.capturedAt;
        useStore.getState().record(frame);
        if (settings.debug) {
          const elapsed = frame.capturedAt - liveTimes.current[0];
          setDebug({
            fps: elapsed > 0 ? ((liveTimes.current.length - 1) * 1000) / elapsed : 0,
            ms: frame.times.totalMs,
            count: frame.detections,
          });
        }
      }
    },
    [models.delegate, result, settings.debug],
  );

  const onInferenceError = useCallback(
    (error: string) => {
      if (accepting.current) onError(error, true);
    },
    [onError],
  );
  const { processor, onPreviewOrientationChanged } = useRecognition(
    bundle,
    models,
    settings,
    settings.targetFps,
    active,
    onResult,
    onInferenceError,
  );
  const fps = format ? Math.min(format.maxFps, Math.max(30, format.minFps)) : undefined;

  return (
    <>
      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        format={format}
        fps={fps}
        isActive={active}
        torch={torch && active && device.hasTorch ? 'on' : 'off'}
        frameProcessor={processor}
        onPreviewOrientationChanged={(orientation) => {
          display.current = orientation;
          result.value = null;
          onPreviewOrientationChanged(orientation);
        }}
        isMirrored={false}
        outputOrientation="preview"
        pixelFormat="yuv"
        enableBufferCompression={false}
        resizeMode="cover"
        androidPreviewViewType="texture-view"
        onError={(error) => onError(`${error.code}: ${error.message}`, false)}
      />
      <SignOverlay result={result} size={size} mirrored={device.position === 'front'} />
      {settings.debug && debug && active && (
        <View pointerEvents="none" style={local.debugBadge}>
          <Text style={local.debugText}>
            {debug.fps.toFixed(1)} FPS · {debug.ms.toFixed(1)} ms · {t.detected} {debug.count}
          </Text>
          <Text style={local.debugText}>
            {t.delegateUsed} · {models.delegate === 'default' ? t.cpu : models.delegate}
          </Text>
        </View>
      )}
    </>
  );
}

function CameraSession({
  device,
  active,
  torch,
  size,
  bundle,
}: {
  device: CameraDevice;
  active: boolean;
  torch: boolean;
  size: Size;
  bundle: ModelBundle;
}) {
  const { t } = useLocale();
  const { delegate, variant } = useSettings();
  const order = useMemo(() => delegateOrder(delegate), [delegate]);
  const [attempt, setAttempt] = useState(0);
  const [models, setModels] = useState<LoadedModels | null>(null);
  const [error, setError] = useState<{
    title: 'modelFailure' | 'cameraFailure' | 'captureError';
    detail: string;
  } | null>(null);
  const [retry, setRetry] = useState(0);
  const selected = order[attempt];

  useEffect(() => {
    let current = true;
    loadModels(bundle, variant, selected).then(
      (loaded) => {
        if (current) setModels(loaded);
      },
      (failure: unknown) => {
        if (!current) return;
        if (attempt + 1 < order.length) setAttempt(attempt + 1);
        else {
          finishBenchmark('interrupted');
          setError({ title: 'modelFailure', detail: String(failure) });
        }
      },
    );
    return () => {
      current = false;
    };
  }, [attempt, bundle, order, retry, selected, variant]);

  const onError = useCallback(
    (detail: string, inference: boolean) => {
      if (inference && attempt + 1 < order.length) {
        setModels(null);
        setAttempt(attempt + 1);
        return;
      }
      finishBenchmark('interrupted');
      setError({ title: inference ? 'captureError' : 'cameraFailure', detail });
    },
    [attempt, order.length],
  );

  if (error) {
    return (
      <Centered>
        <EmptyState icon="warning-outline" title={t[error.title]} detail={error.detail}>
          <Action
            label={t.retry}
            icon="refresh"
            primary
            onPress={() => {
              setError(null);
              setModels(null);
              setAttempt(0);
              setRetry((n) => n + 1);
            }}
          />
        </EmptyState>
      </Centered>
    );
  }
  if (!models)
    return (
      <Centered>
        <ActivityIndicator color={colors.accent} />
        <Text style={styles.muted}>{t.preparation}</Text>
      </Centered>
    );

  return (
    <CameraFeed
      key={`${selected}-${device.id}`}
      {...{ device, active, torch, size, bundle, models, onError }}
    />
  );
}

function Centered({ children }: { children: React.ReactNode }) {
  return (
    <View pointerEvents="box-none" style={local.center}>
      {children}
    </View>
  );
}

interface CameraScreenProps extends NativeStackScreenProps<Routes, 'Camera'> {
  bundle: ModelBundle;
}

export function CameraScreen({ navigation, bundle }: CameraScreenProps) {
  const { t } = useLocale();
  const focused = useIsFocused();
  const paused = useStore((state) => state.paused);
  const settings = useSettings();
  const setPaused = useStore((state) => state.setPaused);
  const recent = useStore((state) => state.recent);
  const benchmarkPhase = useBenchmark((state) => state.phase);
  const reportReady = useBenchmark((state) => state.report !== null);
  const [foreground, setForeground] = useState(AppState.currentState === 'active');
  const [permission, setPermission] = useState<CameraPermissionStatus>(
    Camera.getCameraPermissionStatus,
  );
  const [blocked, setBlocked] = useState(false);
  const [requesting, setRequesting] = useState(false);
  const [position, setPosition] = useState<'back' | 'front'>('back');
  const [torch, setTorch] = useState(false);
  const [expanded, setExpanded] = useState(true);
  const [selectedSign, setSelectedSign] = useState<HistoryItem | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const back = useCameraDevice('back');
  const front = useCameraDevice('front');
  const device = (position === 'back' ? back : front) ?? back ?? front;
  const canRequest = permission === 'not-determined' || (Platform.OS === 'android' && !blocked);
  const ready = !!device && permission === 'granted';
  const active = ready && focused && foreground && !paused;
  const wasActive = useRef(false);

  useEffect(() => {
    const subscription = AppState.addEventListener('change', (state) => {
      setForeground(state === 'active');
      if (state === 'active') setPermission(Camera.getCameraPermissionStatus());
    });
    return () => subscription.remove();
  }, []);

  useEffect(() => {
    if (wasActive.current && !active) finishBenchmark('interrupted');
    wasActive.current = active;
  }, [active]);

  const requestPermission = async () => {
    setRequesting(true);
    try {
      if (Platform.OS === 'android') {
        // CameraX reports a denied status before the first prompt as well as after a permanent denial.
        const result = await PermissionsAndroid.request(PermissionsAndroid.PERMISSIONS.CAMERA);
        setBlocked(result === PermissionsAndroid.RESULTS.NEVER_ASK_AGAIN);
      } else {
        await Camera.requestCameraPermission();
      }
    } finally {
      setPermission(Camera.getCameraPermissionStatus());
      setRequesting(false);
    }
  };

  const openBenchmark = () => {
    if (benchmarkPhase !== 'idle') finishBenchmark('stopped');
    navigation.navigate('Benchmark');
  };

  return (
    <View style={local.root} onLayout={({ nativeEvent }) => setSize(nativeEvent.layout)}>
      {permission !== 'granted' ? (
        <Centered>
          <EmptyState
            icon="camera-outline"
            title={t.permissionTitle}
            detail={canRequest ? t.permissionDetail : t.blockedDetail}
          >
            {canRequest && (
              <Action
                label={t.allowCamera}
                icon="camera-outline"
                primary
                disabled={requesting}
                onPress={() => void requestPermission().catch(() => undefined)}
              />
            )}
            {(!canRequest || permission === 'denied') && (
              <Action
                label={t.openSettings}
                icon="settings-outline"
                primary={!canRequest}
                onPress={() => void Linking.openSettings().catch(() => undefined)}
              />
            )}
          </EmptyState>
        </Centered>
      ) : device ? (
        <CameraSession
          key={`${settings.delegate}-${settings.variant}`}
          {...{ device, active, torch, size, bundle }}
        />
      ) : (
        <Centered>
          <EmptyState icon="videocam-off-outline" title={t.noCamera} detail={t.noCameraDetail} />
        </Centered>
      )}
      <SafeAreaView pointerEvents="box-none" edges={['top', 'left', 'right']} style={local.top}>
        <View style={local.header} pointerEvents="box-none">
          <View style={local.brand}>
            <Ionicons name="scan" size={27} color={colors.accent} />
            <Text accessibilityRole="header" style={local.wordmark}>
              Kranskan
            </Text>
          </View>
          <View style={local.inline}>
            <Action
              label={t.history}
              icon="time-outline"
              compact
              onPress={() => navigation.navigate('History')}
            />
            <Action
              label={t.benchmark}
              icon="speedometer-outline"
              compact
              onPress={openBenchmark}
            />
            <Action
              label={t.settings}
              icon="settings-outline"
              compact
              onPress={() => navigation.navigate('Settings')}
            />
          </View>
        </View>
        <View style={local.statusLine} pointerEvents="box-none">
          <View style={local.status}>
            <View style={local.statusDot} />
            <Text style={local.statusText}>{t.onDevice}</Text>
          </View>
          {ready && paused && (
            <View style={local.status}>
              <Text style={local.statusText}>{t.paused}</Text>
            </View>
          )}
          {(benchmarkPhase !== 'idle' || reportReady) && (
            <Action
              label={benchmarkPhase !== 'idle' ? t.running : t.viewReport}
              onPress={openBenchmark}
              icon="pulse-outline"
            />
          )}
        </View>
      </SafeAreaView>
      {ready && (
        <SafeAreaView edges={['bottom', 'left', 'right']} style={local.bottom}>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel={expanded ? t.collapse : t.expand}
            accessibilityState={{ expanded }}
            onPress={() => setExpanded(!expanded)}
            style={local.sheetHeader}
          >
            <View style={local.handle} />
            <View style={local.sheetTitleRow}>
              <Text accessibilityRole="header" style={local.sheetTitle}>
                {t.recent}
              </Text>
              <Ionicons
                name={expanded ? 'chevron-down' : 'chevron-up'}
                size={20}
                color={colors.muted}
              />
            </View>
          </Pressable>
          {expanded &&
            (recent.length > 0 ? (
              <ScrollView
                horizontal
                showsHorizontalScrollIndicator={false}
                contentContainerStyle={local.chips}
              >
                {recent.map((item) => (
                  <Pressable
                    key={item.classId}
                    style={local.chip}
                    accessibilityRole="button"
                    accessibilityLabel={`${t.details} · ${item.label}`}
                    onPress={() => setSelectedSign(item)}
                  >
                    <Ionicons name="scan-outline" size={17} color={colors.accent} />
                    <Text style={styles.ink}>{item.label}</Text>
                    <Text style={styles.metric}>{Math.round(item.score * 100)}%</Text>
                  </Pressable>
                ))}
              </ScrollView>
            ) : (
              <Text style={[styles.muted, local.waiting]}>{ready ? t.noSigns : t.waiting}</Text>
            ))}
          <View style={local.controls}>
            <Action
              label={t.torch}
              icon={torch ? 'flash' : 'flash-outline'}
              compact
              selected={torch}
              disabled={!ready || !device?.hasTorch || paused}
              onPress={() => setTorch(!torch)}
            />
            <Action
              label={paused ? t.resume : t.pause}
              icon={paused ? 'play' : 'pause'}
              primary
              style={local.mainControl}
              disabled={!ready}
              onPress={() => setPaused(!paused)}
            />
            <Action
              label={t.flip}
              icon="camera-reverse-outline"
              compact
              disabled={!ready || !back || !front}
              onPress={() => {
                setTorch(false);
                setPosition(device?.position === 'front' ? 'back' : 'front');
              }}
            />
          </View>
        </SafeAreaView>
      )}
      <Modal
        visible={selectedSign !== null}
        transparent
        animationType="fade"
        onRequestClose={() => setSelectedSign(null)}
      >
        <View style={local.scrim}>
          {selectedSign && (
            <View accessibilityViewIsModal style={local.details}>
              <Text accessibilityRole="header" style={local.sheetTitle}>
                {t.details}
              </Text>
              <ScrollView style={local.detailScroll}>
                {[selectedSign, ...selectedSign.alternatives].map((candidate) => (
                  <View key={candidate.classId} style={styles.valueRow}>
                    <Text style={[styles.ink, styles.valueLabel]}>{candidate.label}</Text>
                    <Text style={styles.metric}>{Math.round(candidate.score * 100)}%</Text>
                  </View>
                ))}
              </ScrollView>
              <Action label={t.close} onPress={() => setSelectedSign(null)} primary />
            </View>
          )}
        </View>
      </Modal>
    </View>
  );
}

const local = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.black },
  scrim: { flex: 1, backgroundColor: '#000000B5', justifyContent: 'center', padding: 20 },
  details: { ...styles.panel, maxHeight: '75%', width: '100%', maxWidth: 420, alignSelf: 'center' },
  detailScroll: { flexGrow: 0 },
  top: { position: 'absolute', top: 0, left: 0, right: 0 },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 15,
    paddingVertical: 9,
    gap: 8,
    backgroundColor: '#0D141DE6',
  },
  brand: { flex: 1, flexDirection: 'row', alignItems: 'center', gap: 8 },
  wordmark: {
    color: colors.ink,
    fontSize: 24,
    letterSpacing: -0.8,
    fontWeight: '900',
    flexShrink: 1,
  },
  inline: { flexDirection: 'row', gap: 5 },
  statusLine: { padding: 15, flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap', gap: 7 },
  status: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 7,
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 20,
    backgroundColor: '#0C1520EC',
    borderWidth: 1,
    borderColor: colors.border,
  },
  statusDot: { width: 7, height: 7, borderRadius: 8, backgroundColor: colors.accent },
  statusText: { color: colors.ink, fontSize: 11, fontWeight: '800', letterSpacing: 0.45 },
  center: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingTop: 80,
    paddingBottom: 30,
    gap: 9,
  },
  bottom: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    backgroundColor: colors.background,
    borderTopLeftRadius: 22,
    borderTopRightRadius: 22,
    borderWidth: 1,
    borderColor: colors.border,
  },
  handle: {
    width: 32,
    height: 4,
    backgroundColor: colors.border,
    borderRadius: 3,
    alignSelf: 'center',
  },
  sheetHeader: { paddingHorizontal: 17, paddingTop: 8, paddingBottom: 9, gap: 8 },
  sheetTitleRow: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  sheetTitle: { color: colors.ink, fontSize: 17, fontWeight: '800' },
  chips: { paddingHorizontal: 17, paddingBottom: 5, gap: 7 },
  chip: {
    backgroundColor: colors.raised,
    flexDirection: 'row',
    alignItems: 'center',
    borderRadius: 10,
    padding: 9,
    gap: 7,
  },
  waiting: { paddingHorizontal: 17, paddingBottom: 4 },
  controls: {
    flexDirection: 'row',
    paddingHorizontal: 17,
    paddingTop: 6,
    paddingBottom: 10,
    gap: 8,
  },
  mainControl: { flex: 1 },
  debugBadge: {
    position: 'absolute',
    right: 10,
    top: '27%',
    padding: 8,
    borderRadius: 8,
    backgroundColor: '#0D141DED',
  },
  debugText: {
    color: colors.accent,
    fontSize: 12,
    fontWeight: '700',
    fontVariant: ['tabular-nums'],
  },
});
