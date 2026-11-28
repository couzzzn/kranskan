import type { TensorflowModelDelegate } from 'react-native-fast-tflite';
import type { StageTimes } from '../ml/pipeline';
import type { DeviceTelemetry } from '../native';
import type { Settings } from '../store/app';

export interface FrameSample extends StageTimes {
  elapsedMs: number;
  detections: number;
  delegate: TensorflowModelDelegate;
}

export interface TelemetrySample extends DeviceTelemetry {
  elapsedMs: number;
}

export interface RunReport {
  schemaVersion: 1;
  startedAt: string;
  durationMs: number;
  plannedMs: number;
  status: 'complete' | 'stopped' | 'interrupted';
  platform: string;
  platformVersion: string;
  contractVersion: number;
  settings: Settings;
  frames: FrameSample[];
  telemetry: TelemetrySample[];
}

export const stageKeys = ['resizeMs', 'detectorMs', 'decodeMs', 'classifierMs', 'totalMs'] as const;

function quantile(sorted: number[], p: number): number | null {
  if (sorted.length === 0) return null;
  return sorted[Math.max(0, Math.ceil(p * sorted.length) - 1)];
}

export function summarize(report: RunReport) {
  const { frames, durationMs } = report;
  const stages = stageKeys.map((stage) => {
    const sorted = frames.map((frame) => frame[stage]).sort((a, b) => a - b);
    return { stage, p50Ms: quantile(sorted, 0.5), p95Ms: quantile(sorted, 0.95) };
  });
  return {
    frames: frames.length,
    fps: durationMs > 0 ? frames.length / (durationMs / 1000) : null,
    detectionsPerFrame: frames.length
      ? frames.reduce((total, frame) => total + frame.detections, 0) / frames.length
      : null,
    delegates: [...new Set(frames.map((frame) => frame.delegate))],
    stages,
  };
}

const csvHeaders = [
  'record',
  'elapsed_ms',
  'duration_ms',
  'planned_ms',
  'status',
  'started_at',
  'platform',
  'platform_version',
  'contract_version',
  'classifier',
  'target_fps',
  'requested_delegate',
  'active_delegate',
  'fps',
  'frames',
  'detections',
  'detections_per_frame',
  'resize_ms',
  'detector_ms',
  'decode_ms',
  'classifier_ms',
  'total_ms',
  'stage',
  'p50_ms',
  'p95_ms',
  'memory_bytes',
  'memory_kind',
  'battery_level',
  'battery_temperature_c',
  'thermal_state',
] as const;

type CsvRow = Partial<Record<(typeof csvHeaders)[number], string | number | null>>;

function csvValue(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return '';
  return typeof value === 'number' ? String(value) : '"' + value.replace(/"/g, '""') + '"';
}

export function reportCsv(report: RunReport): string {
  const summary = summarize(report);
  const rows: CsvRow[] = [
    {
      record: 'summary',
      duration_ms: report.durationMs,
      planned_ms: report.plannedMs,
      status: report.status,
      started_at: report.startedAt,
      platform: report.platform,
      platform_version: report.platformVersion,
      contract_version: report.contractVersion,
      classifier: report.settings.variant,
      target_fps: report.settings.targetFps,
      requested_delegate: report.settings.delegate,
      active_delegate: summary.delegates.join('/'),
      frames: summary.frames,
      fps: summary.fps,
      detections_per_frame: summary.detectionsPerFrame,
    },
    ...summary.stages.map(({ stage, p50Ms, p95Ms }) => ({
      record: 'latency',
      stage,
      p50_ms: p50Ms,
      p95_ms: p95Ms,
    })),
    ...report.frames.map((frame) => ({
      record: 'frame',
      elapsed_ms: frame.elapsedMs,
      active_delegate: frame.delegate,
      detections: frame.detections,
      resize_ms: frame.resizeMs,
      detector_ms: frame.detectorMs,
      decode_ms: frame.decodeMs,
      classifier_ms: frame.classifierMs,
      total_ms: frame.totalMs,
    })),
    ...report.telemetry.map((device) => ({
      record: 'device',
      elapsed_ms: device.elapsedMs,
      memory_bytes: device.memoryBytes,
      memory_kind: device.memoryKind,
      battery_level: device.batteryLevel,
      battery_temperature_c: device.batteryTemperatureC,
      thermal_state: device.thermalState,
    })),
  ];
  return (
    [
      csvHeaders.join(','),
      ...rows.map((row) => csvHeaders.map((key) => csvValue(row[key])).join(',')),
    ].join('\r\n') + '\r\n'
  );
}
