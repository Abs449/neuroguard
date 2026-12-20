export interface ModelInfo {
  model_name: string;
  file: string;
  threshold: number;
  fs: number;
  channels: string[];
  window_s: number;
  trained_on?: string;
}

export interface Recording {
  name: string;
  duration_s: number;
  seizures: [number, number][];
}

export interface PatientRecordings {
  patient: string;
  recordings: Recording[];
}

export interface DetectedEvent {
  start_t: number;
  alarm_t: number;
  end_t: number | null;
  peak_prob: number;
  top_channels: string[];
}

export interface SessionSummary {
  id: number;
  source: string;
  model: string;
  started_at: number;
  duration_s: number | null;
  n_events: number;
}

export type ServerMessage =
  | { type: "start"; session_id: number; source: string; channels: string[]; display_fs: number;
      threshold: number; seizures: [number, number][]; speed: number; loop_s: number | null }
  | { type: "eeg"; t: number; data: number[][] }
  | { type: "score"; t: number; prob: number; smoothed: number; alarm: boolean }
  | { type: "alert"; t: number; prob: number; top_channels: string[] }
  | ({ type: "event" } & DetectedEvent)
  | { type: "stop"; session_id: number; report: string };
