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
import { EASE_IN_OUT, prefersStillness, scrollBehavior } from '../../../utils/motion';
import { STARTING_SCORE, scoreFor } from '../../../utils/evidence';
import { FoundSignComponent } from '../found-sign.component';
import { ScoreRulerComponent } from '../score-ruler.component';

/** Frames, rules, score. With step 0 the picture is still untouched. */
const STEPS = ['find', 'compare', 'score'];

/** How long a page takes to turn. The styles use the same time. */
const TURN = 900;

/**
 * How a picture is read, in three steps. The text beside the picture turns like a page, along a slanted edge,
 * and the picture fills in with it.
 *
 * - "scroll": picture and text stay in view, and scrolling turns the page. Only where both fit the window and fill it.
 * - "hand": the same pages, turned with the buttons or a swipe. For windows that are too low or much too high.
 * - "list": all three steps below each other, for visitors who ask for less motion.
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
  private readonly track = viewChild.required<ElementRef<HTMLElement>>('track');
  private readonly pin = viewChild.required<ElementRef<HTMLElement>>('pin');
  private readonly fold = viewChild.required<ElementRef<HTMLElement>>('fold');

  readonly steps = STEPS;
  readonly picture = READING.picture;
  readonly ratio = ratioOf(READING.picture);
  readonly found = READING.found.map(({ label, area }) => ({ label, area, name: signFor(label).name }));
  /** The signs of the rule under the mouse; the other frames step back. */
  readonly hovered = signal<string[] | null>(null);
  readonly step = signal(STEPS.length);
  /** The page on top, from 0. */
  readonly turned = computed(() => Math.max(0, this.step() - 1));
  readonly mode = signal<'list' | 'hand' | 'scroll'>('list');
  /** Where a finger went down. */
  private from: { x: number; y: number } | null = null;
  private folding?: Animation;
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
      const still = matchMedia('(prefers-reduced-motion: reduce)');
      const measure = () => this.measure();
      const update = () => this.update();
      const resized = new ResizeObserver(measure);
      resized.observe(this.pin().nativeElement);
      addEventListener('resize', measure);
      addEventListener('scroll', update, { passive: true });
      still.addEventListener('change', measure);
      destroyed.onDestroy(() => {
        resized.disconnect();
        removeEventListener('resize', measure);
        removeEventListener('scroll', update);
        still.removeEventListener('change', measure);
      });
      measure();
    });
  }

  /** Turns to a page, from 0. */
  go(page: number): void {
    if (page < 0 || page >= STEPS.length) return;
    if (this.mode() !== 'scroll') {
      this.show(page + 1);
      return;
    }
    const { top, distance } = this.travel();
    const middle = (distance * (page + 0.5)) / STEPS.length;
    scrollTo({ top: scrollY + top + middle, behavior: scrollBehavior() });
  }

  press(event: PointerEvent): void {
    this.from = event.pointerType === 'touch' && event.isPrimary ? { x: event.clientX, y: event.clientY } : null;
  }

  /** A swipe to the left turns to the next page, one to the right turns back. */
  lift(event: PointerEvent): void {
    if (!this.from || this.mode() === 'list') return;
    const across = event.clientX - this.from.x;
    const down = event.clientY - this.from.y;
    this.from = null;
    if (Math.abs(across) > 40 && Math.abs(across) > 1.5 * Math.abs(down)) this.go(this.turned() - Math.sign(across));
  }

  private measure(): void {
    let mode: 'list' | 'hand' | 'scroll' = 'list';
    if (!prefersStillness()) {
      if (this.mode() === 'list') {
        this.mode.set('hand'); // the pages have to lie on top of each other before they can be measured
        this.changes.detectChanges();
      }
      const high = this.pin().nativeElement.offsetHeight;
      const head = parseFloat(getComputedStyle(this.pin().nativeElement).scrollMarginBlockStart);
      const room = document.documentElement.clientHeight - head; // does not change when a phone hides its address bar
      this.track().nativeElement.style.setProperty('--high', `${high}px`);
      mode = high + 16 <= room && room <= high * 1.8 ? 'scroll' : 'hand';
    }
    if (mode !== this.mode()) {
      this.mode.set(mode);
      this.changes.detectChanges();
    }
    this.update();
  }

  /** How far the page still has to scroll until the picture stays in place, and for how long it then stays. */
  private travel(): { top: number; distance: number } {
    const pin = this.pin().nativeElement;
    const track = this.track().nativeElement;
    const stop = parseFloat(getComputedStyle(pin).insetBlockStart) || 0;
    return { top: track.getBoundingClientRect().top - stop, distance: track.offsetHeight - pin.offsetHeight };
  }

  private update(): void {
    if (this.mode() === 'list') {
      this.show(STEPS.length);
      return;
    }
    const near = this.track().nativeElement.getBoundingClientRect().top < innerHeight * 0.5;
    if (this.mode() === 'hand') {
      // The first page comes with the scan of the picture; after that the visitor turns them.
      if (!near) this.show(0);
      else if (this.step() === 0) this.show(1);
      return;
    }
    const { top, distance } = this.travel();
    const page = Math.floor((-top / distance) * STEPS.length);
    this.show(top > 0 ? Number(near) : Math.min(STEPS.length, page + 1));
  }

  private show(step: number): void {
    const before = this.turned();
    if (step === this.step()) return;
    this.step.set(step);
    this.changes.detectChanges();
    if (this.mode() !== 'list' && this.turned() !== before) this.turn(this.turned() > before);
  }

  /** The edge of the page runs along with the cut between the two texts. */
  private turn(forward: boolean): void {
    const edge = (at: number) =>
      `polygon(calc(${at + 20}% - 5px) 0, calc(${at + 20}% + 5px) 0, calc(${at - 20}% + 5px) 100%, calc(${at - 20}% - 5px) 100%)`;
    this.folding?.cancel();
    this.folding = this.fold().nativeElement.animate(
      { clipPath: [edge(132), edge(-32)], opacity: [1, 1] },
      { duration: TURN, easing: EASE_IN_OUT, direction: forward ? 'normal' : 'reverse' },
    );
  }
}
