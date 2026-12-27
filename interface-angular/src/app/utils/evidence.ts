import type { AnalysisResponse, AnswerReading, ConstraintResult } from '../models/api.models';

/** T_out in backend/services.py: the score a tradition needs before the backend names it. */
export const DECISION_SCORE = 82;

/** With no evidence at all every tradition scores sigmoid(0) = 50, so 50 is where the scale starts. */
export const STARTING_SCORE = 50;

/** One of the three closest traditions, with the rules it met and the rules it did not. */
export interface Candidate {
  /** Exact name used by the backend. */
  key: string;
  /** 0 to 100. Independent for each tradition: the three do not add up to 100. */
  score: number;
  found: ConstraintResult[];
  missing: ConstraintResult[];
}

export interface Ledger {
  found: ConstraintResult[];
  missingRequired: ConstraintResult[];
  missingSupporting: ConstraintResult[];
}

/** A rule as a sentence key plus the pieces that go into it. */
export interface RuleSentence {
  key: string;
  signs: string[];
  join: 'and' | 'or';
  count: number;
}

/**
 * Rounds down, so 0.8195 reads 81 and never looks as if it had reached the 82 it missed.
 * The tiny addition undoes floating-point noise such as 0.29 * 100 = 28.999….
 */
export function toScore(confidence: number): number {
  return Math.floor(confidence * 100 + 1e-9);
}

/** The score for the weights of the signs found, added up: the backend's sigmoid, on a scale to 100. */
export function scoreFor(weights: number[]): number {
  const sum = weights.reduce((total, weight) => total + weight, 0);
  return toScore(1 / (1 + Math.exp(-sum)));
}

/** Share of the way from "no evidence" (0) to a score of 100 (1). */
export function scalePosition(score: number): number {
  return Math.min(1, Math.max(0, (score - STARTING_SCORE) / (100 - STARTING_SCORE)));
}

export function toCandidates(response: AnalysisResponse): Candidate[] {
  return (response.top_3_constraints ?? [])
    .map((item) => ({
      key: item.festival,
      score: toScore(item.confidence),
      found: item.satisfied ?? [],
      missing: item.unsatisfied ?? [],
    }))
    .sort((a, b) => b.score - a.score);
}

export function toLedger(candidate: Candidate): Ledger {
  const byImportance = (a: ConstraintResult, b: ConstraintResult) =>
    Number(b.is_hard) - Number(a.is_hard) || b.weight - a.weight;
  const missing = [...candidate.missing].sort(byImportance);
  return {
    found: [...candidate.found].sort(byImportance),
    missingRequired: missing.filter((rule) => rule.is_hard),
    missingSupporting: missing.filter((rule) => !rule.is_hard),
  };
}

/** Says what a rule checks, following check_constraints() in backend/services.py. */
export function ruleSentence(rule: ConstraintResult): RuleSentence {
  const signs = rule.params;
  const count = rule.threshold ?? 1;
  switch (rule.type) {
    case 'is_presence':
      return { key: 'rule.present', signs, join: 'and', count };
    case 'is_presence_in_frame':
      return { key: 'rule.sameFrame', signs, join: 'and', count };
    case 'is_on':
      return { key: 'rule.together', signs, join: 'and', count };
    case 'confidence_min':
      return { key: 'rule.certain', signs, join: 'and', count: toScore(count) };
    case 'at_least_in_frame':
      return { key: count > 1 ? 'rule.countInFrame' : 'rule.present', signs, join: 'or', count };
    default:
      return { key: count > 1 ? 'rule.count' : 'rule.present', signs, join: 'or', count };
  }
}

/** What a visitor told us about a sign, as the backend understood it. */
export interface ConfirmedSign {
  label: string;
  present: boolean;
}

/** Adds the latest answers to the earlier ones; a sign asked about twice keeps the newer answer. */
export function mergeConfirmed(earlier: ConfirmedSign[], reading: AnswerReading | undefined): ConfirmedSign[] {
  const merged = new Map(earlier.map((sign) => [sign.label, sign]));
  for (const [label, { status }] of Object.entries(reading ?? {})) {
    if (typeof status === 'boolean') merged.set(label, { label, present: status });
  }
  return [...merged.values()];
}
