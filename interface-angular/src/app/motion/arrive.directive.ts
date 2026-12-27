import { DestroyRef, Directive, ElementRef, afterNextRender, inject, input, signal } from '@angular/core';
import { prefersStillness } from '../utils/motion';

/** How something arrives. The movements are in src/styles/_motion.scss; without a kind, a component brings its own. */
export type Arrival = '' | 'rise' | 'left' | 'right' | 'hoist' | 'each';

/**
 * Lets an element settle into place when it scrolls into view, once. It has the class "waiting" until then.
 * Whatever is on screen when the page opens never waits.
 */
@Directive({
  selector: '[appArrive]',
  standalone: true,
  host: {
    '[class]': "kind() ? 'arrive arrive--' + kind() : ''",
    '[class.waiting]': 'waiting()',
  },
})
export class ArriveDirective {
  readonly kind = input<Arrival>('', { alias: 'appArrive' });
  readonly waiting = signal(false);

  constructor() {
    const element: HTMLElement = inject<ElementRef<HTMLElement>>(ElementRef).nativeElement;
    const destroyed = inject(DestroyRef);
    afterNextRender(() => {
      if (prefersStillness() || element.getBoundingClientRect().top < innerHeight * 0.92) return;
      this.waiting.set(true);
      const observer = new IntersectionObserver(
        (entries) => {
          if (!entries.some((entry) => entry.isIntersecting)) return;
          observer.disconnect();
          this.waiting.set(false);
        },
        { rootMargin: '0px 0px -14% 0px' },
      );
      observer.observe(element);
      destroyed.onDestroy(() => observer.disconnect());
    });
  }
}
