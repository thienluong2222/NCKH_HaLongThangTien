import { HttpEventType } from '@angular/common/http';
import { Injectable, computed, inject, signal } from '@angular/core';
import { Observable, Subscription } from 'rxjs';
import { AnalysisResponse } from '../models/api.models';
import {
  Candidate,
  ConfirmedSign,
  DECISION_SCORE,
  STARTING_SCORE,
  mergeConfirmed,
  toCandidates,
} from '../utils/evidence';
import { Problem, checkFile, problemFrom } from '../utils/uploads';
import { ApiService } from './api.service';
import { TranslationService } from './translation.service';

/** Where the visitor is: choosing, waiting, being asked, or reading the result. */
export type DetectionPhase = 'idle' | 'uploading' | 'analysing' | 'question' | 'finished';

export interface ClarificationQuestion {
  requestId: string;
  /** Written by the backend's language model, always in Vietnamese. */
  text: string;
  /** Detector labels the question is about, three at most. */
  signs: string[];
  turn: number;
  total: number;
}

/**
 * State of one recognition, from choosing a file to the final record.
 * It lives outside the pages, so a result survives a visit to the library and back.
 */
@Injectable({ providedIn: 'root' })
export class FestivalDetectionService {
  private readonly api = inject(ApiService);
  private readonly i18n = inject(TranslationService);
  private request?: Subscription;

  readonly file = signal<File | null>(null);
  readonly phase = signal<DetectionPhase>('idle');
  readonly uploadPercent = signal(0);
  readonly question = signal<ClarificationQuestion | null>(null);
  /** True while an answer is on its way; reading it takes the backend a few seconds. */
  readonly sending = signal(false);
  readonly problem = signal<Problem | null>(null);
  readonly server = signal<'unknown' | 'ready' | 'unavailable'>('unknown');

  /** The backend's three closest traditions, best first. */
  readonly candidates = signal<Candidate[]>([]);
  readonly confirmed = signal<ConfirmedSign[]>([]);
  /** Different kinds of things found; in a video, counted again for each frame. */
  readonly objectCount = signal(0);
  private readonly concluded = signal<string[]>([]);

  readonly busy = computed(() => this.phase() === 'uploading' || this.phase() === 'analysing');

  /**
   * The closest traditions with anything in their favour: a sign found, or points from the visitor's answers.
   * The backend always sends three, even when the others have nothing at all.
   */
  readonly contenders = computed(() =>
    this.candidates().filter((candidate) => candidate.found.length > 0 || candidate.score > STARTING_SCORE),
  );

  /** Only what the backend concluded. The best candidate is not a result until it passes the threshold. */
  readonly winners = computed(() => {
    const concluded = this.concluded();
    return this.candidates().filter((candidate) => concluded.includes(candidate.key));
  });

  /** The evidence already passes the threshold, although the backend still has questions. */
  readonly alreadyEnough = computed(() => (this.candidates()[0]?.score ?? 0) >= DECISION_SCORE);

  async checkServer(): Promise<void> {
    this.server.set('unknown');
    this.server.set((await this.api.isBackendAvailable()) ? 'ready' : 'unavailable');
  }

  chooseFile(file: File): void {
    const problem = checkFile(file);
    if (problem) {
      this.problem.set(problem);
      return;
    }
    this.reset();
    this.file.set(file);
  }

  analyse(): void {
    const file = this.file();
    if (!file || this.busy()) return;

    this.clearResult();
    this.uploadPercent.set(0);
    this.phase.set('uploading');
    this.request = this.api.analyzeMedia(file, this.i18n.currentLang()).subscribe({
      next: (event) => {
        if (event.type === HttpEventType.UploadProgress && event.total) {
          this.uploadPercent.set(Math.round((event.loaded / event.total) * 100));
          if (event.loaded >= event.total) this.phase.set('analysing');
        } else if (event.type === HttpEventType.Response && event.body) {
          this.receive(event.body);
        }
      },
      error: (error) => {
        this.phase.set('idle');
        this.fail(problemFrom(error, 'processing'));
      },
    });
  }

  /** Stops waiting. The file stays chosen, so the visitor can start again. */
  cancel(): void {
    this.request?.unsubscribe();
    this.phase.set('idle');
  }

  answer(text: string): void {
    const question = this.question();
    if (question) this.send(this.api.submitAnswer(question.requestId, text));
  }

  skip(): void {
    const question = this.question();
    if (question) this.send(this.api.skipQuestions(question.requestId));
  }

  /** Back to an empty record, ending only this visitor's session. */
  reset(): void {
    this.request?.unsubscribe();
    const open = this.question();
    // Ending the session is what removes the upload from the server; nobody waits for the reply.
    if (open) this.api.skipQuestions(open.requestId).subscribe({ error: () => undefined });
    this.clearResult();
    this.phase.set('idle');
    this.file.set(null);
  }

  private send(request: Observable<AnalysisResponse>): void {
    if (this.sending()) return;
    this.problem.set(null);
    this.sending.set(true);
    this.request = request.subscribe({
      next: (response) => {
        this.sending.set(false);
        this.receive(response);
      },
      error: (error) => {
        this.sending.set(false);
        const problem = problemFrom(error, 'answer');
        if (problem === 'session') {
          // The session is gone; the file is still here, so offer to run it again.
          this.clearResult();
          this.phase.set('idle');
        }
        this.fail(problem);
      },
    });
  }

  private receive(response: AnalysisResponse): void {
    this.server.set('ready');
    this.candidates.set(toCandidates(response));
    if (response.detected_objects_count !== undefined) this.objectCount.set(response.detected_objects_count);

    if (response.status === 'needs_clarification') {
      this.confirmed.update((signs) => mergeConfirmed(signs, response.previous_analysis));
      this.question.set({
        requestId: response.request_id,
        text: response.question,
        signs: response.target_features,
        turn: response.current_turn,
        total: response.total_questions,
      });
      this.phase.set('question');
    } else {
      this.confirmed.update((signs) => mergeConfirmed(signs, response.analysis_breakdown));
      this.question.set(null);
      this.concluded.set(response.result ?? []);
      this.phase.set('finished');
    }
  }

  private clearResult(): void {
    this.problem.set(null);
    this.sending.set(false);
    this.question.set(null);
    this.candidates.set([]);
    this.confirmed.set([]);
    this.concluded.set([]);
    this.objectCount.set(0);
  }

  private fail(problem: Problem): void {
    this.problem.set(problem);
    // 'offline' may just as well be the visitor's own connection, so it says nothing about the server.
    if (problem === 'unavailable') this.server.set('unavailable');
  }
}
