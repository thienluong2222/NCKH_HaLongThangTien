import {
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  DestroyRef,
  ElementRef,
  afterNextRender,
  computed,
  inject,
  signal,
  viewChild,
  viewChildren,
} from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { PhotoCreditComponent } from '../../../components/photo-credit/photo-credit.component';
import { PictureComponent } from '../../../components/picture/picture.component';
import { SoftPictureComponent } from '../../../components/soft-picture/soft-picture.component';
import { heritageBySlug } from '../../../data/heritage';
import { READING } from '../../../data/landing';
import { ratioOf } from '../../../data/pictures';
import { signFor } from '../../../data/signs';
import { TranslationService } from '../../../services/translation.service';
import { STARTING_SCORE, scoreFor } from '../../../utils/evidence';
import { FoundSignComponent } from '../found-sign.component';
import { ScoreRulerComponent } from '../score-ruler.component';

/** Frames, rules, score. With step 0 the picture is still untouched. */
const STEPS = ['find', 'compare', 'score'];

/**
 * How a picture is read. On wide screens the picture stays in view and fills in, step by step,
 * as the text scrolls past it. On phones everything is there from the start.
 */
@Component({
  selector: 'app-read',
  standalone: true,
  imports: [
    TranslatePipe,
    PhotoCreditComponent,
    PictureComponent,
    SoftPictureComponent,
    FoundSignComponent,
    ScoreRulerComponent,
  ],
  templateUrl: './read.component.html',
  styleUrl: './read.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ReadComponent {
  readonly i18n = inject(TranslationService);
  private readonly changes = inject(ChangeDetectorRef);
  private readonly section = viewChild.required<ElementRef<HTMLElement>>('section');
  private readonly headings = viewChildren<ElementRef<HTMLElement>>('heading');

  readonly steps = STEPS;
  readonly picture = READING.picture;
  readonly ratio = ratioOf(READING.picture);
  readonly found = READING.found.map(({ label, area }) => ({ label, area, name: signFor(label).name }));
  /** The signs of the rule under the mouse; the other frames step back. */
  readonly hovered = signal<string[] | null>(null);
  readonly step = signal(STEPS.length);
  private readonly result = scoreFor(READING.rules.map((rule) => rule.weight));
  readonly score = computed(() => (this.step() === STEPS.length ? this.result : STARTING_SCORE));
  readonly tradition = heritageBySlug(READING.slug)!;

  readonly ruleTexts = computed(() =>
    READING.rules.map(({ either, weight }) => {
      const text = this.i18n.list(
        either.map((label) => this.i18n.pick(signFor(label).name)),
        'or',
      );
      return { either, text: text.charAt(0).toUpperCase() + text.slice(1), weight: this.i18n.number(weight) };
    }),
  );

  constructor() {
    const destroyed = inject(DestroyRef);
    afterNextRender(() => {
      const wide = matchMedia('(min-width: 60rem)');
      const update = () => this.update(wide.matches);
      addEventListener('scroll', update, { passive: true });
      addEventListener('resize', update);
      destroyed.onDestroy(() => {
        removeEventListener('scroll', update);
        removeEventListener('resize', update);
      });
      update();
    });
  }

  /** The last step whose heading has risen into the lower part of the window. */
  private update(wide: boolean): void {
    let step = STEPS.length;
    if (wide) {
      const line = innerHeight * 0.74;
      const reached = this.headings().filter((heading) => heading.nativeElement.getBoundingClientRect().top < line).length;
      const begun = this.section().nativeElement.getBoundingClientRect().top < innerHeight * 0.45;
      step = Math.max(reached, begun ? 1 : 0);
    }
    if (step === this.step()) return;
    this.step.set(step);
    this.changes.detectChanges();
  }
}
