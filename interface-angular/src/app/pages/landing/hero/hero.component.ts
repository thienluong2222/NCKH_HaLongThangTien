import {
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  DestroyRef,
  ElementRef,
  afterNextRender,
  computed,
  inject,
  output,
  signal,
  viewChild,
  viewChildren,
} from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { IconComponent } from '../../../components/icon/icon.component';
import { PhotoCreditComponent } from '../../../components/photo-credit/photo-credit.component';
import { PictureComponent } from '../../../components/picture/picture.component';
import { SCENES } from '../../../data/landing';
import { ratioOf } from '../../../data/pictures';
import { FinderComponent, Target } from '../../../motion/finder.component';
import { TranslationService } from '../../../services/translation.service';
import { EASE_IN_OUT, EASE_OUT, prefersStillness } from '../../../utils/motion';
import { FoundSignComponent } from '../found-sign.component';

/** How long a picture stays before the next one opens, in milliseconds. */
const STAY = 6800;
/** Room a label needs above or below its frame, in pixels. */
const LABEL_ROOM = 34;

const between = (low: number, value: number, high: number) => Math.min(high, Math.max(low, value));

/** The opening plays once per visit, not every time someone comes back to the page. */
let opened = false;

/**
 * The opening of the site. A sign is found in a photograph; its name then leaves the frame and
 * fills the gap in the headline: "Thấy [cây bẹo], biết chợ nổi Cái Răng."
 */
@Component({
  selector: 'app-hero',
  standalone: true,
  imports: [TranslatePipe, IconComponent, PhotoCreditComponent, FinderComponent, FoundSignComponent, PictureComponent],
  templateUrl: './hero.component.html',
  styleUrl: './hero.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class HeroComponent {
  readonly i18n = inject(TranslationService);
  private readonly changes = inject(ChangeDetectorRef);
  /** The visitor wants to choose a file. */
  readonly choose = output<void>();

  readonly scenes = SCENES;
  readonly current = signal(0);
  /** The picture that is being replaced; it stays underneath until the new one has opened. */
  readonly leaving = signal(-1);
  readonly playing = signal(!prefersStillness());
  /** Where each picture's finds are on the stage, in pixels. */
  private readonly finds = signal<(Omit<Target, 'name'> & { labelled: boolean })[][]>([]);
  /** What the finder closes on. The sign has its label already; the others get their name while the mouse is on them. */
  readonly targets = computed<Target[]>(() =>
    (this.finds()[this.current()] ?? []).map(({ labelled, ...box }, k) => ({
      ...box,
      name: labelled ? '' : this.i18n.pick(this.scenes[this.current()].areas[k].name),
    })),
  );

  private readonly stage = viewChild.required<ElementRef<HTMLElement>>('stage');
  private readonly shade = viewChild.required<ElementRef<HTMLElement>>('shade');
  private readonly banner = viewChild.required<ElementRef<HTMLElement>>('banner');
  private readonly figures = viewChildren<ElementRef<HTMLElement>>('figure');
  private readonly headlines = viewChildren<ElementRef<HTMLElement>>('headline');
  private readonly lines = viewChildren<ElementRef<HTMLElement>>('line');

  /** For each scene, the clip that leaves only its sign visible. */
  private readonly openings: string[] = [];
  private onScreen = true;
  private timer = 0;
  /** Goes up with every change, so a picture that was still loading cannot arrive late. */
  private turn = 0;

  constructor() {
    const destroyed = inject(DestroyRef);
    afterNextRender(() => {
      const resized = new ResizeObserver(() => this.place());
      const seen = new IntersectionObserver(
        ([entry]) => {
          this.onScreen = entry.isIntersecting;
          this.schedule();
        },
        { threshold: 0.35 },
      );
      const visibility = () => this.schedule();
      resized.observe(this.stage().nativeElement);
      seen.observe(this.stage().nativeElement);
      document.addEventListener('visibilitychange', visibility);
      destroyed.onDestroy(() => {
        resized.disconnect();
        seen.disconnect();
        document.removeEventListener('visibilitychange', visibility);
        clearTimeout(this.timer);
        this.turn = -1;
      });

      this.place();
      if (opened || prefersStillness() || scrollY > 40) return;
      opened = true;
      void document.fonts.ready.then(() => {
        if (this.turn === 0) this.show(0, true);
      });
    });
  }

  pick(index: number, event: MouseEvent): void {
    this.playing.set(false);
    clearTimeout(this.timer);
    // A press on the keyboard has no pointer behind it; it gets the result at once.
    if (index !== this.current()) this.show(index, event.detail > 0 && !prefersStillness());
  }

  togglePlaying(): void {
    this.playing.update((playing) => !playing);
    this.schedule();
  }

  private schedule(): void {
    clearTimeout(this.timer);
    for (const line of this.lines()) for (const running of line.nativeElement.getAnimations()) running.cancel();
    if (!this.playing() || !this.onScreen || document.hidden) return;
    this.timer = window.setTimeout(() => void this.advance(), STAY);
    if (prefersStillness()) return;
    // The line under the sign runs along until the next picture opens.
    this.lines()[this.current()].nativeElement.animate([{ transform: 'scaleX(0)' }, { transform: 'none' }], STAY);
  }

  private async advance(): Promise<void> {
    const next = (this.current() + 1) % this.scenes.length;
    const turn = this.turn;
    // Never open onto an empty picture on a slow connection.
    await this.figures()[next].nativeElement.querySelector('img')?.decode().catch(() => undefined);
    if (turn === this.turn && this.playing()) this.show(next, !prefersStillness());
  }

  /** Slides every picture so that its sign sits in the part the banner leaves free, and hides frames that would be cut. */
  private place(): void {
    const stage = this.stage().nativeElement.getBoundingClientRect();
    const overlaps = matchMedia('(min-width: 60rem)').matches;
    const from = overlaps ? this.banner().nativeElement.getBoundingClientRect().right - stage.left : 0;
    const room = stage.width - from;

    const finds = this.scenes.map((scene, index) => {
      const cover = this.figures()[index].nativeElement.querySelector<HTMLElement>('.cover')!;
      const ratio = ratioOf(scene.picture);
      const width = Math.max(stage.width, stage.height * ratio);
      const height = width / ratio;
      const areas = scene.areas.map(({ x, y, w, h }) => ({
        left: (x / 100) * width,
        top: (y / 100) * height,
        right: ((x + w) / 100) * width,
        bottom: ((y + h) / 100) * height,
      }));
      const [sign] = areas;

      // All frames in the middle if they fit, otherwise the sign alone.
      const left = Math.min(...areas.map((area) => area.left));
      const right = Math.max(...areas.map((area) => area.right));
      const middle = right - left < room - 24 ? (left + right) / 2 : (sign.left + sign.right) / 2;
      const x = between(stage.width - width, from + room / 2 - middle, 0);
      const y = between(stage.height - height, (stage.height - sign.top - sign.bottom) / 2, 0);
      Object.assign(cover.style, { width: `${width}px`, height: `${height}px`, left: `${x}px`, top: `${y}px` });

      const frames = this.signsIn(index);
      areas.forEach((area, k) => {
        const cut = area.left + x < from + 6 || area.right + x > stage.width - 6;
        frames[k].classList.toggle('cut', k > 0 && cut);
      });
      const above = sign.top + y >= LABEL_ROOM;
      const under = stage.height - sign.bottom - y;
      const below = under >= LABEL_ROOM;
      frames[0].classList.toggle('below', !above && below);
      frames[0].classList.toggle('inside', !above && !below);
      frames[0].style.setProperty('--label-top', `${Math.max(0, -sign.top - y)}px`);
      // On a small phone the label would slip under the photographer's name, which then takes the other corner.
      const credit = this.figures()[index].nativeElement.querySelector<HTMLElement>('.credit');
      const hidden = !above && below && !!credit && under < LABEL_ROOM + credit.offsetHeight;
      credit?.classList.toggle('credit--start', hidden && sign.left + x > stage.width / 2);

      const edge = (value: number) => `${Math.max(0, value)}px`;
      this.openings[index] =
        `inset(${edge(sign.top + y)} ${edge(stage.width - sign.right - x)} ` +
        `${edge(stage.height - sign.bottom - y)} ${edge(sign.left + x)})`;

      return areas.map((area, k) => ({
        left: Math.max(0, area.left + x),
        top: Math.max(0, area.top + y),
        right: Math.min(stage.width, area.right + x),
        bottom: Math.min(stage.height, area.bottom + y),
        labelled: k === 0,
      }));
    });
    this.finds.set(finds);
  }

  private show(index: number, animate: boolean): void {
    this.turn++;
    for (const part of [this.stage(), this.banner()]) {
      for (const animation of part.nativeElement.getAnimations({ subtree: true })) animation.cancel();
    }
    const previous = this.current();
    const opening = previous === index;
    this.current.set(index);
    this.leaving.set(animate && !opening ? previous : -1);
    this.changes.detectChanges(); // the new headline has to be in place before it can be measured
    if (animate) {
      if (opening) this.drawFrame(index);
      else this.openPicture(index);
      this.moveLabel(index, opening ? 650 : 0);
    }
    this.schedule();
  }

  /** The very first picture is already there; only the frame around its sign is drawn. */
  private drawFrame(index: number): void {
    const [sign, ...others] = this.signsIn(index);
    sign.animate(
      [{ clipPath: 'inset(-3rem 100% 100% -1rem)' }, { clipPath: 'inset(-3rem -12rem -1rem -1rem)' }],
      { duration: 620, delay: 250, easing: EASE_IN_OUT, fill: 'backwards' },
    );
    this.appear(others, 1500);
  }

  /** The next picture shows its sign first, over the darkened old one, and then opens to all sides. */
  private openPicture(index: number): void {
    const figure = this.figures()[index].nativeElement;
    const clipPath = this.openings[index];
    this.shade().nativeElement.animate([{ opacity: 0 }, { opacity: 0.62, offset: 0.25 }, { opacity: 0.62 }], 1500);
    figure
      .animate(
        [
          { opacity: 0, clipPath },
          { opacity: 1, clipPath, offset: 0.12 },
          { opacity: 1, clipPath, offset: 0.46, easing: EASE_IN_OUT },
          { opacity: 1, clipPath: 'inset(0px)' },
        ],
        1500,
      )
      .finished.then(
        () => {
          this.leaving.set(-1);
          this.changes.detectChanges();
        },
        () => undefined, // cancelled by the next change
      );
    const [, ...others] = this.signsIn(index);
    this.appear([figure.querySelector('.credit')!], 1400);
    this.appear(others, 1500);

    const [before, , after, name] = Array.from(this.headlines()[index].nativeElement.children);
    [before, after, name].forEach((line, k) =>
      line.animate([{ opacity: 0, transform: 'translateY(0.28em)' }, { opacity: 1, transform: 'none' }], {
        duration: 480,
        delay: [120, 900, 970][k],
        easing: EASE_OUT,
        fill: 'backwards',
      }),
    );
  }

  /** The yellow label leaves the frame and lands in the gap in the headline. */
  private moveLabel(index: number, delay: number): void {
    const target = this.headlines()[index].nativeElement.querySelector('.sign-label')!;
    const from = this.figures()[index].nativeElement.querySelector('.sign-label')!.getBoundingClientRect();
    const to = target.getBoundingClientRect();
    const transform =
      `translate(${from.left - to.left}px, ${from.top - to.top}px) ` +
      `scale(${from.width / to.width}, ${from.height / to.height})`;
    target.animate(
      [
        { opacity: 0, transform },
        { opacity: 1, transform, offset: 0.12 },
        { opacity: 1, transform, offset: 0.4, easing: EASE_IN_OUT },
        { opacity: 1, transform: 'none' },
      ],
      { duration: 1250, delay, fill: 'backwards' },
    );
    this.appear([target.nextElementSibling!], delay + 1120); // the comma
  }

  private signsIn(index: number): HTMLElement[] {
    return Array.from(this.figures()[index].nativeElement.querySelectorAll<HTMLElement>('app-found-sign'));
  }

  private appear(elements: Element[], delay: number): void {
    elements.forEach((element, k) =>
      element.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 220, delay: delay + 90 * k, fill: 'backwards' }),
    );
  }
}
