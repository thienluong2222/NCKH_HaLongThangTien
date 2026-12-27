import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import { TranslationService } from '../../services/translation.service';
import { DECISION_SCORE, STARTING_SCORE, scalePosition } from '../../utils/evidence';

/** A score on the scale from 50, "nothing found", to 100, with the mark at 82 from which the system decides. */
@Component({
  selector: 'app-score-ruler',
  standalone: true,
  template: `
    <div class="ruler" role="img" [attr.aria-label]="i18n.text('record.scoreValue', { score: score() })">
      <span class="score">{{ score() }}</span>
      <span class="track"><span class="fill"></span></span>
      <span class="need"></span>
      <span class="label label--start" [class.label--off]="score() === start">{{ start }}</span>
      <span class="label label--need">{{ i18n.text('landing.needed', { score: needed }) }}</span>
      <span class="label label--end">100</span>
    </div>
  `,
  styles: `
    :host { display: block; container-type: inline-size; }
    .ruler { position: relative; height: 5rem; }
    .score {
      position: absolute;
      left: 0;
      top: 0;
      font: 800 1.75rem/1.1 var(--font-display);
      transform: translateX(max(0px, var(--at) * 100cqw - 100%));
      transition: transform 620ms var(--ease-in-out);
    }
    .track { position: absolute; inset: 2.25rem 0 auto; height: 0.75rem; background: var(--line); overflow: hidden; }
    .fill {
      display: block;
      height: 100%;
      background: var(--blue);
      transform: scaleX(var(--at));
      transform-origin: 0 50%;
      transition: transform 620ms var(--ease-in-out);
    }
    .need { position: absolute; left: calc(var(--need) * 100% - 1px); top: 1.9rem; height: 1.45rem; width: 2px; background: var(--ink); }
    .label { position: absolute; top: 3.45rem; color: var(--ink-on-glow); font-size: var(--text-sm); line-height: 1.4; white-space: nowrap; }
    .label--need { left: calc(var(--need) * 100%); color: var(--ink); transform: translateX(-50%); }
    .label--end { right: 0; }
    .label--start { transition: opacity 200ms ease; }
    .label--off { opacity: 0; } /* the score itself stands there */
    @container (max-width: 19rem) { .label--end { display: none; } } /* no room beside the label in the middle */
    @container (max-width: 13rem) { /* very large text on a small screen */
      .ruler { height: 6.5rem; }
      .label--start { display: none; }
      .label--need { left: 0; transform: none; white-space: normal; }
    }
  `,
  host: { '[style.--at]': 'at()', '[style.--need]': 'need' },
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ScoreRulerComponent {
  readonly i18n = inject(TranslationService);
  readonly score = input.required<number>();
  readonly at = computed(() => scalePosition(this.score()));
  readonly need = scalePosition(DECISION_SCORE);
  readonly needed = DECISION_SCORE;
  readonly start = STARTING_SCORE;
}
