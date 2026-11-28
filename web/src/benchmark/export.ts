import { reportCsv, summarize, type RunReport } from './metrics';

export function reportFile(report: RunReport, format: 'json' | 'csv') {
  const contents =
    format === 'csv'
      ? reportCsv(report)
      : JSON.stringify({ ...report, summary: summarize(report) }, null, 2);
  return new File(
    [contents],
    `kranskan-benchmark-${report.startedAt.replace(/[:.]/g, '-')}.${format}`,
    {
      type: format === 'json' ? 'application/json' : 'text/csv',
    },
  );
}

export function exportBenchmark(report: RunReport, format: 'json' | 'csv') {
  const file = reportFile(report, format);
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = file.name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export function canShareBenchmark() {
  return (
    typeof navigator.share === 'function' &&
    typeof navigator.canShare === 'function' &&
    navigator.canShare({
      files: [new File(['{}'], 'benchmark.json', { type: 'application/json' })],
    })
  );
}

export async function shareBenchmark(report: RunReport) {
  await navigator.share({ files: [reportFile(report, 'json')] });
}
