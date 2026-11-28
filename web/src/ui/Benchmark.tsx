import { Download, Play, Share2 } from 'lucide-react';
import { useState } from 'react';
import { canShareBenchmark, exportBenchmark, shareBenchmark } from '../benchmark/export';
import { summarize } from '../benchmark/metrics';
import { finishBenchmark, useBenchmark } from '../benchmark/session';
import { providerName, useLocale } from '../i18n';

export function Benchmark({
  available,
  begin,
}: {
  available: boolean;
  begin: (duration: number) => void;
}) {
  const { language, t } = useLocale();
  const { phase, report, elapsedMs, plannedMs } = useBenchmark();
  const [duration, setDuration] = useState(30);
  const [error, setError] = useState(false);
  const number = new Intl.NumberFormat(language, { maximumFractionDigits: 1 });
  const format = (value: number | null | undefined, unit = '') =>
    value == null ? t.unavailable : `${number.format(value)}${unit}`;
  const summary = report ? summarize(report) : null;
  const device = report?.telemetry.at(-1);
  const stageNames = {
    resizeMs: t.resize,
    detectorMs: t.detector,
    decodeMs: t.decode,
    classifierMs: t.classify,
    totalMs: t.total,
  };

  return (
    <div className="benchmark">
      <section className="panel">
        <div className="panel-heading">
          <h2>{t.benchmark}</h2>
        </div>
        <div className="setting-body">
          <div className="setting-row">
            <label htmlFor="duration">{t.duration}</label>
            <select
              id="duration"
              disabled={phase !== 'idle'}
              value={duration}
              onChange={(event) => setDuration(Number(event.target.value))}
            >
              {[15, 30, 60, 120].map((seconds) => (
                <option key={seconds} value={seconds}>
                  {seconds} s
                </option>
              ))}
            </select>
          </div>
          {phase === 'idle' ? (
            <button
              className="button primary"
              type="button"
              disabled={!available}
              onClick={() => begin(duration * 1000)}
            >
              <Play size={17} aria-hidden="true" /> {t.begin}
            </button>
          ) : (
            <button className="button" type="button" onClick={() => finishBenchmark('stopped')}>
              {t.stop}
            </button>
          )}
          {!available && <p className="muted">{t.pending}</p>}
          {phase !== 'idle' && (
            <p className="muted">
              {phase === 'waiting'
                ? t.waitingFrames
                : `${t.running} · ${Math.round(elapsedMs / 1000)}/${plannedMs / 1000} s`}
            </p>
          )}
          {!report && phase === 'idle' && available && <p className="muted">{t.emptyReport}</p>}
        </div>
      </section>
      {report && summary && (
        <>
          <section className="panel">
            <div className="panel-heading">
              <h2>{t[report.status]}</h2>
            </div>
            <dl className="details-list">
              <div>
                <dt>{t.measuredFps}</dt>
                <dd>{format(summary.fps)}</dd>
              </div>
              <div>
                <dt>{t.frames}</dt>
                <dd>{summary.frames}</dd>
              </div>
              <div>
                <dt>{t.averageDetections}</dt>
                <dd>{format(summary.detectionsPerFrame)}</dd>
              </div>
              <div>
                <dt>{t.activeProvider}</dt>
                <dd>
                  {summary.providers.map((name) => providerName[name]).join(' / ') || t.unavailable}
                </dd>
              </div>
            </dl>
          </section>
          <section className="panel">
            <div className="panel-heading">
              <h2>{t.stages}</h2>
            </div>
            <table>
              <thead>
                <tr>
                  <th scope="col">{t.stage}</th>
                  <th scope="col">p50</th>
                  <th scope="col">p95</th>
                </tr>
              </thead>
              <tbody>
                {summary.stages.map(({ stage, p50Ms, p95Ms }) => (
                  <tr key={stage}>
                    <th scope="row">{stageNames[stage]}</th>
                    <td>{format(p50Ms, ' ms')}</td>
                    <td>{format(p95Ms, ' ms')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
          <section className="panel">
            <div className="panel-heading">
              <h2>{t.telemetry}</h2>
            </div>
            <dl className="details-list">
              <div>
                <dt>{t.memory}</dt>
                <dd>
                  {format(
                    device?.memoryBytes == null ? null : device.memoryBytes / 1048576,
                    ' MiB',
                  )}
                </dd>
              </div>
              <div>
                <dt>{t.battery}</dt>
                <dd>
                  {format(device?.batteryLevel == null ? null : device.batteryLevel * 100, '%')}
                </dd>
              </div>
              <div>
                <dt>{t.temperature}</dt>
                <dd>{t.unavailable}</dd>
              </div>
              <div>
                <dt>{t.thermal}</dt>
                <dd>{t.unavailable}</dd>
              </div>
            </dl>
            <div className="toolbar">
              {(['json', 'csv'] as const).map((format) => (
                <button
                  key={format}
                  className="button"
                  type="button"
                  onClick={() => exportBenchmark(report, format)}
                >
                  <Download size={16} aria-hidden="true" /> {t.download} {format.toUpperCase()}
                </button>
              ))}
              {canShareBenchmark() && (
                <button
                  className="button"
                  type="button"
                  onClick={() => {
                    setError(false);
                    void shareBenchmark(report).catch((failure: unknown) => {
                      if (!(failure instanceof DOMException && failure.name === 'AbortError'))
                        setError(true);
                    });
                  }}
                >
                  <Share2 size={16} aria-hidden="true" /> {t.share}
                </button>
              )}
            </div>
            {error && (
              <p className="error" role="alert">
                {t.exportError}
              </p>
            )}
          </section>
        </>
      )}
    </div>
  );
}
