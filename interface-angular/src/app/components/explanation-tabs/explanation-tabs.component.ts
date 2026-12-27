import { ChangeDetectionStrategy, Component, ElementRef, computed, inject, input, signal, viewChildren } from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { heritageByKey, nameForKey } from '../../data/heritage';
import { signFor } from '../../data/signs';
import type { ConstraintResult } from '../../models/api.models';
import { TranslationService } from '../../services/translation.service';
import { Candidate, ConfirmedSign, DECISION_SCORE, ruleSentence, scalePosition, toLedger } from '../../utils/evidence';
import { IconComponent } from '../icon/icon.component';

interface SignRow {
  text: string;
  key: boolean;
  weight: string;
}

/** Questions still open, a tradition named, or none named. */
export type EvidenceStage = 'soFar' | 'final' | 'undecided';

const TITLES: Record<EvidenceStage, string> = {
  soFar: 'evidence.titleSoFar',
  final: 'evidence.titleFinal',
  undecided: 'evidence.titleUndecided',
};

let instances = 0;

/**
 * Why the system thinks so. Each tradition's score sits on one shared scale, and choosing a tradition
 * lists the signs behind its score.
 */
@Component({
  selector: 'app-explanation-tabs',
  standalone: true,
  imports: [TranslatePipe, IconComponent],
  templateUrl: './explanation-tabs.component.html',
  styleUrl: './explanation-tabs.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ExplanationTabsComponent {
  readonly i18n = inject(TranslationService);
  readonly id = `evidence-${++instances}`;

  /** Traditions with anything in their favour, best first. */
  readonly candidates = input.required<Candidate[]>();
  readonly confirmed = input<ConfirmedSign[]>([]);
  /** Where this evidence stands; decides the title. */
  readonly stage = input<EvidenceStage>('final');
  readonly title = computed(() => TITLES[this.stage()]);

  readonly threshold = scalePosition(DECISION_SCORE);
  private readonly chosenKey = signal<string | null>(null);
  private readonly tabs = viewChildren<ElementRef<HTMLButtonElement>>('tab');

  readonly rows = computed(() =>
    this.candidates().map((candidate) => {
      const name = heritageByKey(candidate.key)?.shortName ?? nameForKey(candidate.key);
      return {
        key: candidate.key,
        name: this.i18n.pick(name),
        score: candidate.score,
        position: scalePosition(candidate.score),
        passed: candidate.score >= DECISION_SCORE,
      };
    }),
  );

  /** The chosen tradition, or the best one until a choice is made. */
  readonly selected = computed<Candidate | undefined>(
    () => this.candidates().find((candidate) => candidate.key === this.chosenKey()) ?? this.candidates()[0],
  );

  readonly ledger = computed(() => {
    const candidate = this.selected();
    if (!candidate) return null;
    const { found, missingRequired, missingSupporting } = toLedger(candidate);
    const rows = (rules: ConstraintResult[]) => rules.map((rule) => this.toRow(rule));
    return {
      name: this.i18n.pick(nameForKey(candidate.key)),
      total: candidate.found.length + candidate.missing.length,
      found: rows(found),
      missingKey: rows(missingRequired),
      rest: rows(missingSupporting),
    };
  });

  readonly answers = computed(() =>
    this.confirmed().map(({ label, present }) => ({
      present,
      text: this.i18n.text(present ? 'evidence.youYes' : 'evidence.youNo', {
        sign: this.i18n.pick(signFor(label).name),
      }),
    })),
  );

  choose(key: string): void {
    this.chosenKey.set(key);
  }

  /** Arrow keys move between the traditions, as in any set of tabs. */
  onKeydown(event: KeyboardEvent): void {
    const keys = this.rows().map((row) => row.key);
    const current = keys.indexOf(this.selected()?.key ?? '');
    const target = {
      ArrowDown: current + 1,
      ArrowRight: current + 1,
      ArrowUp: current - 1,
      ArrowLeft: current - 1,
      Home: 0,
      End: keys.length - 1,
    }[event.key];
    if (target === undefined) return;
    event.preventDefault();
    const next = (target + keys.length) % keys.length;
    this.choose(keys[next]);
    this.tabs()[next]?.nativeElement.focus();
  }

  private toRow(rule: ConstraintResult): SignRow {
    const { key, signs, join, count } = ruleSentence(rule);
    const names = this.i18n.list(
      signs.map((label) => this.i18n.pick(signFor(label).name)),
      join,
    );
    const text = this.i18n.text(key, { signs: names, count });
    return {
      text: text.charAt(0).toLocaleUpperCase(this.i18n.currentLang()) + text.slice(1),
      key: rule.is_hard,
      weight: this.i18n.number(rule.weight),
    };
  }
}
