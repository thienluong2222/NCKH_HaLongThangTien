import {
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  ElementRef,
  NgZone,
  afterNextRender,
  inject,
  input,
  viewChild,
  viewChildren,
} from '@angular/core';
import { prefersStillness } from '../utils/motion';

/** Something the finder locks on to, in pixels of the box the finder is in. */
export interface Target {
  left: number;
  top: number;
  right: number;
  bottom: number;
  /** Shown while the finder is on it. Empty if the picture already says it. */
  name: string;
}

/** Side of the finder while it searches. */
const SEARCHING = 92;
/** Time in which it covers most of the way to where it is going, in milliseconds. */
const LAG = 85;

/**
 * The viewfinder of the site. It follows the mouse over the box it is in, and closes on whatever was found there.
 * A toy for the mouse only: the picture says the same without it.
 */
@Component({
  selector: 'app-finder',
  standalone: true,
  template: `
    <span #corner class="corner"></span>
    <span #corner class="corner"></span>
    <span #corner class="corner"></span>
    <span #corner class="corner"></span>
    <b #name class="name sign-label"></b>
  `,
  styles: `
    :host {
      position: absolute;
      inset: 0;
      overflow: hidden;
      pointer-events: none;
      color: #fff;
      opacity: 0;
      transition: opacity var(--time-base) ease;
    }
    :host(.on) { opacity: 1; }
    :host(.locked) { color: var(--found); }
    .corner {
      position: absolute;
      left: 0;
      top: 0;
      width: 26px;
      height: 26px;
      border: 0 solid currentColor;
      filter: drop-shadow(0 0 1px rgb(13 33 56 / 70%));
    }
    .corner:nth-child(1) { border-width: 4px 0 0 4px; }
    .corner:nth-child(2) { border-width: 4px 4px 0 0; }
    .corner:nth-child(3) { border-width: 0 0 4px 4px; }
    .corner:nth-child(4) { border-width: 0 4px 4px 0; }
    .name {
      position: absolute;
      left: 0;
      top: 0;
      padding: 0.16em 0.55em 0.24em;
      font-size: 1.0625rem;
      line-height: 1.3;
      white-space: nowrap;
      opacity: 0;
      transition: opacity var(--time-fast) ease;
    }
    .name.shown { opacity: 1; }
  `,
  host: { 'aria-hidden': 'true' },
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class FinderComponent {
  readonly targets = input<Target[]>([]);
  private readonly corners = viewChildren<ElementRef<HTMLElement>>('corner');
  private readonly name = viewChild.required<ElementRef<HTMLElement>>('name');
  private readonly host: HTMLElement = inject<ElementRef<HTMLElement>>(ElementRef).nativeElement;

  /** Left, top, right and bottom: where it is and where it is going. */
  private at: number[] = [];
  private aim: number[] = [];
  private frame = 0;
  private then = 0;

  constructor() {
    const zone = inject(NgZone);
    const destroyed = inject(DestroyRef);
    afterNextRender(() => {
      if (prefersStillness() || !matchMedia('(hover: hover) and (pointer: fine)').matches) return;
      const box = this.host.parentElement!;
      const move = (event: PointerEvent) => this.search(event);
      const leave = () => this.host.classList.remove('on');
      zone.runOutsideAngular(() => {
        box.addEventListener('pointermove', move);
        box.addEventListener('pointerleave', leave);
      });
      destroyed.onDestroy(() => {
        cancelAnimationFrame(this.frame);
        box.removeEventListener('pointermove', move);
        box.removeEventListener('pointerleave', leave);
      });
    });
  }

  private search(event: PointerEvent): void {
    const box = this.host.getBoundingClientRect();
    const [x, y] = [event.clientX - box.left, event.clientY - box.top];
    const inside = this.targets().filter((t) => x > t.left && x < t.right && y > t.top && y < t.bottom);
    // Of two that overlap, the smaller one is what the mouse points at.
    const area = (t: Target) => (t.right - t.left) * (t.bottom - t.top);
    const target = inside.sort((a, b) => area(a) - area(b))[0] as Target | undefined;

    const half = SEARCHING / 2;
    this.aim = target ? [target.left, target.top, target.right, target.bottom] : [x - half, y - half, x + half, y + half];
    if (!this.host.classList.contains('on')) this.at = [...this.aim]; // it appears where the mouse is
    this.host.classList.add('on');
    this.host.classList.toggle('locked', !!target);
    const name = this.name().nativeElement;
    name.classList.toggle('shown', !!target?.name);
    if (target?.name) name.textContent = target.name;
    if (!this.frame) {
      this.then = performance.now();
      this.frame = requestAnimationFrame((now) => this.follow(now));
    }
  }

  private follow(now: number): void {
    const share = 1 - Math.exp(-(now - this.then) / LAG);
    this.then = now;
    this.at = this.at.map((value, k) => value + (this.aim[k] - value) * share);
    const [left, top, right, bottom] = this.at;
    [
      [left, top],
      [right - 26, top],
      [left, bottom - 26],
      [right - 26, bottom - 26],
    ].forEach(([x, y], k) => (this.corners()[k].nativeElement.style.transform = `translate(${x}px, ${y}px)`));
    this.name().nativeElement.style.transform =
      top > 40 ? `translate(${left}px, ${top}px) translateY(-100%)` : `translate(${left + 4}px, ${top + 4}px)`;
    const settled = this.at.every((value, k) => Math.abs(this.aim[k] - value) < 0.3);
    this.frame = settled ? 0 : requestAnimationFrame((next) => this.follow(next));
  }
}
