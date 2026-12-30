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
import { EASE_IN_OUT, prefersStillness, scrollBehavior } from '../../../utils/motion';
import { STARTING_SCORE, scoreFor } from '../../../utils/evidence';
import { FoundSignComponent } from '../found-sign.component';
import { ScoreRulerComponent } from '../score-ruler.component';

/** Frames, rules, score. With step 0 the picture is still untouched. */
const STEPS = ['find', 'compare', 'score'];

/** How long a page takes to turn. */
const TURN = 900;

/** How much faster a turn ends when the visitor already wants another page. */
const HURRY = 3;

/** A turn under way: the page that goes, the page that comes, and everything that moves for it. */
interface Turn {
  from: number;
  to: number;
  parts: Animation[];
}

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
  private readonly leaves = viewChildren<ElementRef<HTMLElement>>('leaf');

  readonly steps = STEPS;
  readonly picture = READING.picture;
  readonly ratio = ratioOf(READING.picture);
  readonly found = READING.found.map(({ label, area }) => ({ label, area, name: signFor(label).name }));
  /** The signs of the rule under the mouse; the other frames step back. */
  readonly hovered = signal<string[] | null>(null);
  readonly step = signal(STEPS.length);
  /** The page the visitor wants to see, from 0. */
  readonly turned = computed(() => Math.max(0, this.step() - 1));
  /** The page that lies open. Follows turned() as soon as the turn is over. */
  readonly open = signal(STEPS.length - 1);
  readonly mode = signal<'list' | 'hand' | 'scroll'>('list');
  /** Where a finger went down. */
  private from: { x: number; y: number } | null = null;
  private turning?: Turn;
  /** Set while a button scrolls to its page, so that the pages in between stay closed. */
  private aim?: ReturnType<typeof setTimeout>;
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
        clearTimeout(this.aim);
        this.stop();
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
    this.show(page + 1);
    this.hold();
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

  /** Until the page has stopped scrolling. */
  private hold(): void {
    clearTimeout(this.aim);
    this.aim = setTimeout(() => {
      this.aim = undefined;
      this.update();
    }, 250);
  }

  private measure(): void {
    const before = this.mode();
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
    if (before === 'list' || mode === 'list') this.settle();
  }

  /** How far the page still has to scroll until the picture stays in place, and for how long it then stays. */
  private travel(): { top: number; distance: number } {
    const pin = this.pin().nativeElement;
    const track = this.track().nativeElement;
    const stop = parseFloat(getComputedStyle(pin).insetBlockStart) || 0;
    return { top: track.getBoundingClientRect().top - stop, distance: track.offsetHeight - pin.offsetHeight };
  }

  private update(): void {
    if (this.aim !== undefined && this.mode() === 'scroll') {
      this.hold();
      return;
    }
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
    if (step === this.step()) return;
    this.step.set(step);
    this.changes.detectChanges();
    if (this.mode() !== 'list') this.turn();
  }

  /**
   * Turns to the page the visitor wants. Only ever two pages at a time, on one clock: a turn that is no longer wanted
   * runs back, and one that is overtaken ends sooner before the next begins.
   */
  private turn(): void {
    const wanted = this.turned();
    const turning = this.turning;
    if (turning) {
      if (wanted === turning.from) [turning.from, turning.to] = [turning.to, turning.from];
      const speed = (turning.to > turning.from ? 1 : -1) * (wanted === turning.to ? 1 : HURRY);
      turning.parts.forEach((part) => part.updatePlaybackRate(speed));
      return;
    }
    const from = this.open();
    if (wanted === from) return;

    // Always played as if going on: the lower page on the left of the cut, the higher one on the right.
    const leaves = this.leaves().map((leaf) => leaf.nativeElement);
    const left = leaves[Math.min(from, wanted)];
    const right = leaves[Math.max(from, wanted)];
    const timing = { duration: TURN, easing: EASE_IN_OUT, fill: 'both' } as const;
    const cut = (page: Element, shape: (at: number) => string) =>
      page.animate({ clipPath: [shape(132), shape(-32)], opacity: [1, 1] }, timing);
    const pull = (page: Element, start: string, end: string) =>
      page.firstElementChild!.animate({ transform: [`translateX(${start})`, `translateX(${end})`] }, timing);
    const parts = [
      cut(left, (at) => `polygon(-50vw 0, calc(${at + 20}% - 1.25rem) 0, calc(${at - 20}% - 1.25rem) 100%, -50vw 100%)`),
      cut(right, (at) => `polygon(calc(${at + 20}% + 1.25rem) 0, 200vw 0, 200vw 100%, calc(${at - 20}% + 1.25rem) 100%)`),
      cut(
        this.fold().nativeElement,
        (at) =>
          `polygon(calc(${at + 20}% - 5px) 0, calc(${at + 20}% + 5px) 0, calc(${at - 20}% + 5px) 100%, calc(${at - 20}% - 5px) 100%)`,
      ),
      // The text gives way a little, as if pulled along.
      pull(left, '0rem', '-2.5rem'),
      pull(right, '2.5rem', '0rem'),
    ];
    if (wanted < from) parts.forEach((part) => part.reverse());
    this.turning = { from, to: wanted, parts };
    parts[0].onfinish = () => {
      this.settle(this.turning?.to);
      this.turn();
    };
  }

  /** Lays a page open without turning. */
  private settle(page = this.turned()): void {
    this.open.set(page);
    this.changes.detectChanges();
    this.stop();
  }

  private stop(): void {
    this.turning?.parts.forEach((part) => part.cancel());
    this.turning = undefined;
  }
}
