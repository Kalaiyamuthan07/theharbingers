export interface ColumnMapping {
  raw_column: string;
  canonical_name: string | null;
  confidence: number;
  detected_unit: string;
  unit_confidence: number;
  needs_confirmation: boolean;
  reason: string;
}

export interface UploadResponse {
  source_file: string;
  kind: string;
  mappings: ColumnMapping[];
  low_confidence_columns: string[];
  needs_human_confirmation: boolean;
}

export interface StrategyKpi {
  mean_burned_ha: number;
  contained_rate: number;
  mean_containment_steps: number;
  mean_drops: number;
  mean_travel_m: number;
  reduction_vs_B0_pct: number;
}

export interface MissionRunResponse {
  mission_id: string;
  generated_at_utc: string;
  data_quality: Record<string, unknown>;
  prediction: {
    expected_burned_ha_6h: number;
    p10_burned_ha_6h: number;
    p90_burned_ha_6h: number;
    max_burn_prob: number;
  };
  strategy_kpis: Record<string, StrategyKpi>;
  prob_grid_downsampled: number[][];
  timestamped_log: string[];
  exports: Record<string, string>;
}

export async function uploadMissionFile(file: File): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/mission/upload", { method: "POST", body: form });
  if (!res.ok) throw new Error(`Upload failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function runMission(sourceFile: string, missionId: string): Promise<MissionRunResponse> {
  const res = await fetch("/mission/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      source_file: sourceFile,
      mission_id: missionId,
      n_ensemble: 8,
      n_seeds: 4,
      max_steps: 36
    })
  });
  if (!res.ok) throw new Error(`Mission run failed (${res.status}): ${await res.text()}`);
  return res.json();
}
