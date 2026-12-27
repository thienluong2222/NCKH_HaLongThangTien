// Shapes of the recognition backend's JSON (backend/app.py).

export interface HealthResponse {
  /** 'degraded' comes with HTTP 503: the detector or the question writer did not start. */
  status: 'healthy' | 'degraded';
  timestamp: string;
  services: {
    yolo_pipeline: boolean;
    bayesian_classifier: boolean;
    gemini_api_key: boolean;
  };
  history_count: number;
}

export interface FestivalInfo {
  name: string;
  total_constraints: number;
  hard_constraints: number;
  soft_constraints: number;
}

export interface FestivalsResponse {
  total: number;
  festivals: FestivalInfo[];
}

/** One rule and whether the picture met it. `params` holds raw detector labels. */
export interface ConstraintResult {
  type: string;
  params: string[];
  is_hard: boolean;
  weight: number;
  threshold?: number | null;
  satisfied: boolean;
}

export interface FestivalConstraints {
  festival: string;
  confidence: number;
  satisfied: ConstraintResult[];
  unsatisfied: ConstraintResult[];
}

export interface Top3Festival {
  festival: string;
  confidence: number;
}

/** What the backend understood from a typed answer, per detector label. */
export type AnswerReading = Record<string, { status?: boolean | null; confidence?: number }>;

/** The backend needs the visitor's help before it can decide. */
export interface ClarificationResponse {
  status: 'needs_clarification';
  request_id: string;
  history_id: string;
  question: string;
  question_id: number;
  current_turn: number;
  total_questions: number;
  target_features: string[];
  priority: 'high' | 'medium' | 'low';
  related_festivals: string[];
  candidates_preliminary: string[];
  top_3_constraints: FestivalConstraints[];
  /** Only on the first response. */
  detected_objects_count?: number;
  /** Only after an answer. */
  previous_analysis?: AnswerReading;
}

export interface FinishedResponse {
  status: 'finished';
  history_id: string;
  /** Every festival at or above the decision threshold; null or empty when none is. */
  result: string[] | null;
  message?: string;
  probabilities?: Record<string, number>;
  top_3?: Top3Festival[];
  top_3_constraints: FestivalConstraints[];
  detected_objects_count?: number;
  /** Only after an answer. */
  analysis_breakdown?: AnswerReading;
  total_turns?: number;
  skipped_at_turn?: number;
}

/** POST /analyze, /answer and /skip all reply with one of these two. */
export type AnalysisResponse = ClarificationResponse | FinishedResponse;

export interface HistoryItem {
  id: string;
  filename: string;
  status: 'processing' | 'needs_clarification' | 'finished' | 'error';
  winner: string | null;
  created_at: string;
}

export interface HistoryListResponse {
  total: number;
  limit: number;
  offset: number;
  data: HistoryItem[];
}

export interface QAItem {
  question: string;
  answer: string;
  timestamp: string;
}

export interface HistoryDetailResponse {
  id: string;
  filename: string;
  status: string;
  detected_objects: unknown[];
  qa_history: QAItem[];
  result: {
    winner: string;
    top_3: Top3Festival[];
  } | null;
  created_at: string;
  updated_at: string;
}

export interface ApiError {
  error: string;
  code: string;
  details?: unknown;
}
