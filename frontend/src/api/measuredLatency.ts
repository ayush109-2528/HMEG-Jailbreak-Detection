import benchmark from '../data/current-english-latency.json';
// Attach only to the exact evaluated artifact and experiment; never other tracks or thresholds.
export function withMeasuredLatency(row: any) {
  if (row.model_version !== benchmark.model_version || row.experiment_id !== benchmark.experiment_id || row.model_type !== 'hmeg') return row;
  return {...row, ...benchmark.results.hmeg, latency_provenance: benchmark.scope,
    latency_measured_at: benchmark.measurement_date, latency_sampling: benchmark.sampling};
}
