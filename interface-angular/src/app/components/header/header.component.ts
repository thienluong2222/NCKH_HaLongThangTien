import { ViewportScroller } from '@angular/common';
import {
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  ElementRef,
  afterNextRender,
  computed,
  effect,
  inject,
  signal,
  viewChild,
} from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { NavigationEnd, Router, RouterLink } from '@angular/router';
import { TranslatePipe } from '@ngx-translate/core';
import { filter } from 'rxjs';
import { LINKS } from '../../data/school';
import { SectionService } from '../../services/section.service';
import { TranslationService } from '../../services/translation.service';

interface Tab {
  /** The label is shell.<key> in the language files. */
  key: string;
  path: string;
  /** Set for a part of the front page. */
  fragment?: string;
}

const TABS: Tab[] = [
  { key: 'introduction', path: '/' },
  { key: 'identify', path: '/identify' },
  { key: 'library', path: '/heritage' },
  { key: 'how', path: '/', fragment: 'how-it-works' },
];

@Component({
  selector: 'app-header',
  standalone: true,
  imports: [RouterLink, TranslatePipe],
  templateUrl: './header.component.html',
  styleUrl: './header.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: {
    '[class.on-landing]': 'onLanding()',
    '(document:keydown.escape)': 'closeWithKey()',
    '(document:click)': 'closeFromOutside($event)',
  },
})
export class HeaderComponent {
  readonly i18n = inject(TranslationService);
  private readonly section = inject(SectionService);
  readonly links = LINKS;
  readonly tabs = TABS;
  /** The menu button only shows on phones and small tablets. */
  readonly open = signal(false);

  private readonly path = signal('/');
  /** On phones the header stays in view on the long front page only; elsewhere the room matters more. */
  readonly onLanding = computed(() => this.path() === '/');
  readonly current = computed(() => {
    const here = this.tabs.filter((tab) => tab.path === this.path() || (tab.path !== '/' && this.path().startsWith(`${tab.path}/`)));
    return here.find((tab) => tab.fragment && tab.fragment === this.section.current()) ?? here[0];
  });

  private readonly host: HTMLElement = inject<ElementRef<HTMLElement>>(ElementRef).nativeElement;
  private readonly menuButton = viewChild.required<ElementRef<HTMLButtonElement>>('menuButton');
  private readonly menu = viewChild.required<ElementRef<HTMLElement>>('menu');
  private readonly stripe = viewChild.required<ElementRef<HTMLElement>>('stripe');
  /** The tab under the mouse. */
  private pointed: HTMLElement | null = null;

  constructor() {
    inject(Router)
      .events.pipe(
        filter((event): event is NavigationEnd => event instanceof NavigationEnd),
        takeUntilDestroyed(),
      )
      .subscribe((event) => {
        this.open.set(false);
        this.path.set(event.urlAfterRedirects.split(/[?#]/)[0]);
      });

    const destroyed = inject(DestroyRef);
    afterNextRender(() => {
      // Tabs change width with the language, the font and the window.
      const resized = new ResizeObserver(() => this.moveStripe());
      for (const tab of Array.from(this.menu().nativeElement.querySelectorAll('.menu__tab'))) resized.observe(tab);
      resized.observe(this.menu().nativeElement);
      destroyed.onDestroy(() => resized.disconnect());
    });
    effect(() => {
      this.current();
      setTimeout(() => this.moveStripe()); // once the new tab is marked
    });

    // Links to a part of a page stop below the header instead of underneath it.
    inject(ViewportScroller).setOffset(() => [
      0,
      getComputedStyle(this.host).position === 'sticky' ? this.host.offsetHeight : 0,
    ]);
  }

  pointAt(event: MouseEvent | null): void {
    this.pointed = event ? (event.currentTarget as HTMLElement) : null;
    this.moveStripe();
  }

  /** The stripe lies under the tab of this page and visits the one under the mouse. */
  private moveStripe(): void {
    const stripe = this.stripe().nativeElement;
    const tab = this.pointed ?? this.menu().nativeElement.querySelector<HTMLElement>('.menu__tab--on');
    stripe.classList.toggle('menu__stripe--off', !tab);
    // The stripe is 100px wide by itself (header.component.scss).
    if (tab) stripe.style.transform = `translateX(${tab.offsetLeft}px) scaleX(${tab.offsetWidth / 100})`;
  }

  closeWithKey(): void {
    if (!this.open()) return;
    this.open.set(false);
    this.menuButton().nativeElement.focus();
  }

  closeFromOutside(event: Event): void {
    if (this.open() && !this.host.contains(event.target as Node)) this.open.set(false);
  }
}
