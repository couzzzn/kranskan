import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { useMemo, useState } from 'react';
import { ScrollView, StyleSheet, Text, View } from 'react-native';
import { exportBenchmark } from '../benchmark/export';
import { stageKeys, summarize } from '../benchmark/metrics';
import { beginBenchmark, finishBenchmark, useBenchmark } from '../benchmark/session';
import { useLocale } from '../i18n';
import type { Routes } from '../navigation';
import { useSettings, useStore } from '../store/app';
import { Action, Intro, Screen, Section, ValueRow, styles } from '../ui/components';
import { colors } from '../ui/theme';

const stageLabels = {
  resizeMs: 'resize',
  detectorMs: 'detector',
  decodeMs: 'decode',
  classifierMs: 'classify',
  totalMs: 'total',
} as const satisfies Record<(typeof stageKeys)[number], string>;

export function BenchmarkScreen({
  navigation,
  contractVersion,
}: NativeStackScreenProps<Routes, 'Benchmark'> & {
  contractVersion: number;
}) {
  const { language, t } = useLocale();
  const settings = useSettings();
  const { phase, report, elapsedMs, frameCount, plannedMs } = useBenchmark();
  const [duration, setDuration] = useState(30);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState(false);
  const [showSamples, setShowSamples] = useState(false);
  const summary = useMemo(() => (report ? summarize(report) : null), [report]);
  const latest = report?.telemetry.at(-1);
  const formatter = new Intl.NumberFormat(language, { maximumFractionDigits: 1 });
  const number = (value: number | null | undefined, unit = '') =>
    value == null ? t.noData : formatter.format(value) + unit;

  const start = () => {
    setError(false);
    setShowSamples(false);
    useStore.getState().setPaused(false);
    beginBenchmark(duration * 1_000, settings, contractVersion);
    navigation.popTo('Camera');
  };

  const exportReport = async (format: 'json' | 'csv') => {
    if (!report) return;
    setError(false);
    setExporting(true);
    try {
      await exportBenchmark(report, format);
    } catch {
      setError(true);
    } finally {
      setExporting(false);
    }
  };

  return (
    <Screen>
      <ScrollView contentContainerStyle={styles.content}>
        <Intro title={t.benchmarkTitle} detail={t.benchmarkDetail} />
        <Section label={t.duration}>
          <View style={styles.inline}>
            {[15, 30, 60, 120].map((seconds) => (
              <Action
                key={seconds}
                label={`${seconds} s`}
                selected={duration === seconds}
                disabled={phase !== 'idle'}
                onPress={() => setDuration(seconds)}
              />
            ))}
          </View>
          {phase === 'idle' ? (
            <Action primary icon="play" label={t.start} onPress={start} />
          ) : (
            <>
              <ValueRow
                label={t.running}
                value={`${Math.floor(elapsedMs / 1000)} / ${plannedMs / 1000} s`}
              />
              <ValueRow label={t.frames} value={String(frameCount)} />
              <Action label={t.stop} icon="stop" onPress={() => finishBenchmark('stopped')} />
            </>
          )}
        </Section>
        {report && summary ? (
          <>
            <View style={local.hero}>
              <Text style={local.heroLabel}>{t.measuredFps}</Text>
              <Text style={local.heroNumber}>{number(summary.fps)}</Text>
              <Text style={styles.muted}>
                {t.reportTarget} {report.settings.targetFps} {t.fpsUnit}
              </Text>
            </View>
            <Section
              label={
                report.status === 'interrupted'
                  ? t.reportInterrupted
                  : report.status === 'complete'
                    ? t.reportCompleted
                    : t.benchmark
              }
            >
              {report.status === 'interrupted' && (
                <Text style={styles.muted}>{t.interruptedDetail}</Text>
              )}
              <ValueRow label={t.time} value={number(report.durationMs / 1_000, ' s')} />
              <ValueRow label={t.frames} value={String(summary.frames)} />
              <ValueRow label={t.detections} value={number(summary.detectionsPerFrame)} />
              <ValueRow
                label={t.delegateUsed}
                value={
                  summary.delegates
                    .map((delegate) => (delegate === 'default' ? t.cpu : delegate))
                    .join(' / ') || t.noData
                }
              />
            </Section>
            <Section label={t.stages}>
              <View style={local.tableRow}>
                <Text style={styles.muted}>{t.stage}</Text>
                <Text style={local.columnHead}>p50</Text>
                <Text style={local.columnHead}>p95</Text>
              </View>
              {summary.stages.map(({ stage, p50Ms, p95Ms }) => (
                <View key={stage} style={local.tableRow}>
                  <Text style={[styles.ink, styles.valueLabel]}>{t[stageLabels[stage]]}</Text>
                  <Text style={local.column}>{number(p50Ms, ' ms')}</Text>
                  <Text style={local.column}>{number(p95Ms, ' ms')}</Text>
                </View>
              ))}
            </Section>
            <Section label={t.telemetry}>
              <ValueRow
                label={t.memory}
                value={
                  latest?.memoryBytes == null
                    ? t.noData
                    : number(latest.memoryBytes / 1048576, ' MiB')
                }
              />
              <ValueRow
                label={t.battery}
                value={
                  latest?.batteryLevel == null ? t.noData : number(latest.batteryLevel * 100, '%')
                }
              />
              <ValueRow label={t.batteryTemp} value={number(latest?.batteryTemperatureC, ' °C')} />
              <ValueRow label={t.thermal} value={latest?.thermalState ?? t.noData} />
              {report.telemetry.length > 0 && (
                <Action
                  label={t.samples}
                  icon={showSamples ? 'chevron-up' : 'chevron-down'}
                  selected={showSamples}
                  onPress={() => setShowSamples(!showSamples)}
                />
              )}
              {showSamples &&
                report.telemetry.map((sample, index) => (
                  <View key={index} style={local.tableRow}>
                    <Text style={[styles.ink, styles.valueLabel]}>
                      {number(sample.elapsedMs / 1_000, ' s')}
                    </Text>
                    <Text style={local.column}>
                      {sample.batteryLevel == null
                        ? t.noData
                        : number(sample.batteryLevel * 100, '%')}
                    </Text>
                    <Text style={local.column}>{number(sample.batteryTemperatureC, ' °C')}</Text>
                  </View>
                ))}
            </Section>
            <Section label={t.export}>
              <View style={styles.inline}>
                <Action
                  label="JSON"
                  icon="share-outline"
                  disabled={exporting}
                  onPress={() => void exportReport('json')}
                />
                <Action
                  label="CSV"
                  icon="share-outline"
                  disabled={exporting}
                  onPress={() => void exportReport('csv')}
                />
              </View>
              {error && (
                <Text accessibilityRole="alert" style={local.error}>
                  {t.exportError}
                </Text>
              )}
            </Section>
          </>
        ) : (
          <Text style={styles.muted}>{phase === 'idle' ? t.noRun : t.waitingForFrames}</Text>
        )}
      </ScrollView>
    </Screen>
  );
}

const local = StyleSheet.create({
  hero: {
    borderWidth: 1,
    borderColor: colors.border,
    borderRadius: 15,
    padding: 16,
    backgroundColor: colors.accentDark,
  },
  heroLabel: { color: colors.ink, fontSize: 15, fontWeight: '700' },
  heroNumber: {
    color: colors.accent,
    fontSize: 43,
    fontWeight: '900',
    fontVariant: ['tabular-nums'],
  },
  tableRow: { flexDirection: 'row', alignItems: 'center', gap: 7, minHeight: 27 },
  columnHead: { color: colors.muted, textAlign: 'right', minWidth: 76, marginLeft: 'auto' },
  column: {
    color: colors.accent,
    textAlign: 'right',
    minWidth: 76,
    fontVariant: ['tabular-nums'],
    fontWeight: '700',
  },
  error: { color: colors.danger, fontSize: 14 },
});
