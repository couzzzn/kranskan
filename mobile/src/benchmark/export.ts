import { cacheDirectory, writeAsStringAsync } from 'expo-file-system';
import { isAvailableAsync, shareAsync } from 'expo-sharing';
import { reportCsv, summarize, type RunReport } from './metrics';

export async function exportBenchmark(report: RunReport, format: 'json' | 'csv') {
  if (!cacheDirectory || !(await isAvailableAsync()))
    throw new Error('File sharing is unavailable.');
  const stamp = report.startedAt.replace(/[:.]/g, '-');
  const uri = `${cacheDirectory}kranskan-benchmark-${stamp}.${format}`;
  const data =
    format === 'csv'
      ? reportCsv(report)
      : JSON.stringify({ ...report, summary: summarize(report) }, null, 2);
  await writeAsStringAsync(uri, data);
  await shareAsync(uri, {
    mimeType: format === 'csv' ? 'text/csv' : 'application/json',
    UTI: format === 'csv' ? 'public.comma-separated-values-text' : 'public.json',
  });
}
