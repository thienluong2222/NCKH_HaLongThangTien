import {
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  ElementRef,
  NgZone,
  afterNextRender,
  inject,
  signal,
  viewChild,
  viewChildren,
} from '@angular/core';
import { Router, RouterLink } from '@angular/router';
import { TranslatePipe } from '@ngx-translate/core';
import { IconComponent } from '../../../components/icon/icon.component';
import { PictureComponent } from '../../../components/picture/picture.component';
import { SoftPictureComponent } from '../../../components/soft-picture/soft-picture.component';
import { HERITAGE } from '../../../data/heritage';
import { PICTURES, recordPicture } from '../../../data/pictures';
import { ArriveDirective } from '../../../motion/arrive.directive';
import { LibraryService } from '../../../services/library.service';
import { TranslationService } from '../../../services/translation.service';
import { canFollowScroll, scrollBehavior } from '../../../utils/motion';

/** The front page shows this many at most; the library has them all. */
const MOST = 12;
/** Pixels the strip moves for each pixel scrolled. Also --speed in the styles. */
const SPEED = 1.5;

/**
 * The collection as one long strip, however many records there are. On wide screens the section stays in place while
 * scrolling moves the strip sideways, and each picture opens from the diamond of the university's logo. On phones,
 * and in browsers without scroll-driven animations, it is a strip to swipe.
 */
@Component({
  selector: 'app-gallery',
  standalone: true,
  imports: [RouterLink, TranslatePipe, ArriveDirective, IconComponent, PictureComponent, SoftPictureComponent],
  templateUrl: './gallery.component.html',
  styleUrl: './gallery.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class GalleryComponent {
  readonly i18n = inject(TranslationService);
  private readonly zone = inject(NgZone);

  /** Wide and tall pictures take turns. */
  readonly items = HERITAGE.slice(0, MOST).map((entry, index) => ({
    entry,
    picture: recordPicture(entry),
    tall: index % 2 === 1,
  }));
  readonly wholeCollection = PICTURES.bandPagoda;

  /** The record whose picture travels between this strip and the page of the record. */
  readonly travelling = signal(this.cameBackFrom());

  readonly pinned = signal(false);
  /** The record that gives the background its colours. */
  readonly current = signal(0);
  /** So many pictures, from the left, are fetched before they are on screen. Browsers do not look ahead sideways. */
  readonly fetched = signal(0);
  readonly atStart = signal(true);
  readonly atEnd = signal(false);

  private readonly section = viewChild.required<ElementRef<HTMLElement>>('section');
  private readonly strip = viewChild.required<ElementRef<HTMLElement>>('strip');
  private readonly cards = viewChildren<ElementRef<HTMLElement>>('card');
  private readonly done = viewChild.required<ElementRef<HTMLElement>>('done');
  /** How far the strip can move, in pixels, and the room left of the first card. */
  private distance = 0;
  private margin = 0;
  /** The strip was dragged, so letting go is not a click on a record. */
  private dragged = false;

  constructor() {
    const destroyed = inject(DestroyRef);
    afterNextRender(() => {
      const strip = this.strip().nativeElement;
      const measure = () => this.measure();
      const update = () => this.update();
      const click = (event: Event) => {
        if (this.dragged) {
          event.preventDefault();
          event.stopPropagation();
        }
        this.dragged = false;
      };
      const resized = new ResizeObserver(measure);
      measure(); // now, because going back to this page puts the scroll position back right after this
      this.zone.runOutsideAngular(() => {
        resized.observe(this.section().nativeElement.querySelector('.pin')!);
        resized.observe(strip.firstElementChild!);
        addEventListener('scroll', update, { passive: true });
        strip.addEventListener('scroll', update, { passive: true });
        strip.addEventListener('pointerdown', (event) => this.grab(event));
        strip.addEventListener('click', click, { capture: true });
      });
      destroyed.onDestroy(() => {
        resized.disconnect();
        removeEventListener('scroll', update);
      });
    });
  }

  /**
   * Only the back button returns to the place in the strip that was left. Other links to this page lead to its top,
   * where the picture would fly off the screen.
   */
  private cameBackFrom(): string | null {
    const visit = inject(Router).getCurrentNavigation();
    const record = inject(LibraryService).opened();
    const from = visit?.previousNavigation?.finalUrl?.toString();
    return visit?.trigger === 'popstate' && from === `/heritage/${record}` ? record : null;
  }

  private measure(): void {
    // In a window taller than it is wide, the pinned section would be mostly empty. There the strip is swiped, as on phones.
    const pinned =
      canFollowScroll() && matchMedia('(min-width: 60rem) and (min-height: 42rem) and (min-aspect-ratio: 1/1)').matches;
    if (pinned !== this.pinned()) {
      this.section().nativeElement.classList.toggle('gallery--pinned', pinned); // the sizes below depend on it
      this.pinned.set(pinned);
    }
    const strip = this.strip().nativeElement;
    const list = strip.firstElementChild as HTMLElement;
    this.margin = this.cards()[0].nativeElement.offsetLeft;
    this.distance = Math.max(0, list.offsetWidth - strip.clientWidth);
    this.section().nativeElement.style.setProperty('--distance', `${this.distance}px`);
    for (const { nativeElement: card } of this.cards()) card.style.setProperty('--at', `${card.offsetLeft}px`);
    this.update();
  }

  /** Where the page has to be for the strip to start moving. */
  private start(): number {
    const section = this.section().nativeElement;
    return section.getBoundingClientRect().top + scrollY - this.pinTop();
  }

  private pinTop(): number {
    return parseFloat(getComputedStyle(this.section().nativeElement.querySelector('.pin')!).insetBlockStart) || 0;
  }

  private moved(): number {
    const offset = this.pinned() ? (scrollY - this.start()) * SPEED : this.strip().nativeElement.scrollLeft;
    return Math.min(this.distance, Math.max(0, offset));
  }

  private update(): void {
    const moved = this.moved();
    const width = this.strip().nativeElement.clientWidth;
    // A line that travels from the left edge to the right one, so the first and the last card both get their turn.
    const line = moved + this.margin + (moved / (this.distance || 1)) * (width - 2 * this.margin);
    const places = this.cards().map((card) => card.nativeElement.offsetLeft);
    const passed = places.filter((at) => at <= line + 1).length;
    this.current.set(Math.min(this.items.length, Math.max(1, passed)) - 1);
    // Once the section is near: what the strip shows, and as much again to the right of it.
    if (this.section().nativeElement.getBoundingClientRect().top < innerHeight * 2.5) {
      const ahead = places.filter((at) => at < moved + 2 * width).length;
      this.fetched.update((before) => Math.max(before, ahead));
    }
    // Where the strip follows the page, the styles move this line instead.
    this.done().nativeElement.style.transform = `scaleX(${Math.max(0.04, moved / (this.distance || 1))})`;
    this.atStart.set(moved < 2);
    this.atEnd.set(moved > this.distance - 2);
  }

  /** One card on, or one back. */
  step(direction: 1 | -1): void {
    const edge = this.moved() + this.margin;
    const places = this.cards().map((card) => card.nativeElement.offsetLeft);
    const next = direction > 0 ? places.find((at) => at > edge + 8) : places.filter((at) => at < edge - 8).pop();
    if (next !== undefined) this.moveTo(next - this.margin, scrollBehavior());
  }

  /** With the keyboard, the browser cannot bring a card into view by itself: the page has to scroll for that. */
  showFocused(event: FocusEvent): void {
    const target = event.target as HTMLElement;
    const card = target.closest<HTMLElement>('.card');
    if (!this.pinned() || !card || !target.matches(':focus-visible')) return;
    const left = card.offsetLeft - this.moved();
    if (left >= 0 && left + card.offsetWidth <= this.strip().nativeElement.clientWidth) return;
    this.moveTo(card.offsetLeft - this.margin, 'instant');
  }

  private moveTo(offset: number, behavior: ScrollBehavior): void {
    const to = Math.min(this.distance, Math.max(0, offset));
    if (this.pinned()) scrollTo({ top: this.start() + to / SPEED, behavior });
    else this.strip().nativeElement.scrollTo({ left: to, behavior });
  }

  /** The strip can be dragged with the mouse. Fingers scroll it by themselves. */
  private grab(event: PointerEvent): void {
    this.dragged = false;
    if (event.pointerType !== 'mouse' || event.button !== 0) return;
    const strip = this.strip().nativeElement;
    const from = this.moved();
    const move = ({ clientX }: PointerEvent) => {
      const by = event.clientX - clientX;
      if (!this.dragged && Math.abs(by) < 6) return;
      this.dragged = true;
      strip.classList.add('strip--held');
      this.moveTo(from + by, 'instant');
    };
    const end = () => {
      strip.classList.remove('strip--held');
      removeEventListener('pointermove', move);
      removeEventListener('pointerup', end);
      removeEventListener('pointercancel', end);
    };
    addEventListener('pointermove', move);
    addEventListener('pointerup', end);
    addEventListener('pointercancel', end);
  }
}
