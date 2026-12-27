import {
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  ElementRef,
  afterNextRender,
  inject,
  signal,
  viewChildren,
} from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { Router, Scroll } from '@angular/router';
import { TranslatePipe } from '@ngx-translate/core';
import { filter } from 'rxjs';
import { IconComponent } from '../../components/icon/icon.component';
import { FestivalDetectionService } from '../../services/festival-detection.service';
import { SectionService } from '../../services/section.service';
import { TranslationService } from '../../services/translation.service';
import { setPageTitle } from '../../utils/page-title';
import { ACCEPTED_FILES, Problem, checkFile } from '../../utils/uploads';
import { AskComponent } from './ask/ask.component';
import { CloseComponent } from './close/close.component';
import { GalleryComponent } from './gallery/gallery.component';
import { HeroComponent } from './hero/hero.component';
import { LimitsComponent } from './limits/limits.component';
import { MarketComponent } from './market/market.component';
import { ReadComponent } from './read/read.component';
import { SchoolComponent } from './school/school.component';

/**
 * The introduction: what ICHeritage does, how, and who made it. A file can be chosen here or dropped
 * anywhere on the page; the recognition then starts at once, on the page of the tool.
 */
@Component({
  selector: 'app-landing',
  standalone: true,
  imports: [
    TranslatePipe,
    IconComponent,
    HeroComponent,
    MarketComponent,
    ReadComponent,
    AskComponent,
    GalleryComponent,
    LimitsComponent,
    SchoolComponent,
    CloseComponent,
  ],
  templateUrl: './landing.component.html',
  styleUrl: './landing.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: {
    '[class.settled]': 'settled()',
    '(document:dragstart)': 'ownDrag = true',
    '(document:dragend)': 'ownDrag = false',
    // Both have to be accepted: whichever came last decides whether the browser hands over the file or opens it.
    '(document:dragenter)': 'onDrag($event)',
    '(document:dragover)': 'onDrag($event)',
    '(document:dragleave)': 'onDragLeave($event)',
    '(document:drop)': 'onDrop($event)',
  },
})
export class LandingComponent {
  readonly i18n = inject(TranslationService);
  private readonly detection = inject(FestivalDetectionService);
  private readonly router = inject(Router);
  private readonly section = inject(SectionService);
  /** The parts that belong to the tab "How it works". */
  private readonly how = viewChildren('how', { read: ElementRef<HTMLElement> });

  readonly accept = ACCEPTED_FILES;

  /** A file is held over the window. */
  readonly dragging = signal(false);
  /** Something on this page is being dragged, such as a picture: not a file to recognise. */
  ownDrag = false;
  readonly problem = signal<Problem | null>(null);
  /** The page is where the address asked for. From here on, links to its parts scroll smoothly (_base.scss). */
  readonly settled = signal(false);

  constructor() {
    setPageTitle(() => this.i18n.text('title.home'));
    this.router.events
      .pipe(
        filter((event): event is Scroll => event instanceof Scroll),
        takeUntilDestroyed(),
      )
      .subscribe(({ anchor, position }) => {
        this.settled.set(true);
        // Keyboard and screen reader follow a link to a part of the page. The title takes the focus, not the
        // section: the router focuses the section itself if it can, and that breaks off a smooth scroll halfway.
        if (anchor && !position) {
          document.getElementById(anchor)?.querySelector<HTMLElement>('h2')?.focus({ preventScroll: true });
        }
      });
    this.markTheTab();
  }

  onPick(input: HTMLInputElement): void {
    const file = input.files?.[0];
    if (file) this.recognise(file);
    input.value = ''; // lets the same file be chosen again
  }

  onDrag(event: DragEvent): void {
    if (this.ownDrag || !event.dataTransfer?.types.includes('Files')) return;
    event.preventDefault();
    this.dragging.set(true);
  }

  onDragLeave(event: DragEvent): void {
    // Moving from one element to the next also fires dragleave; only leaving the window has nowhere to go.
    if (!event.relatedTarget) this.dragging.set(false);
  }

  onDrop(event: DragEvent): void {
    if (!this.dragging()) return;
    event.preventDefault();
    this.dragging.set(false);
    const file = event.dataTransfer?.files[0];
    if (file) this.recognise(file);
  }

  private recognise(file: File): void {
    const problem = checkFile(file);
    this.problem.set(problem);
    if (problem) return;
    this.detection.chooseFile(file);
    this.detection.analyse();
    void this.router.navigateByUrl('/identify');
  }

  /** Marks "How it works" in the header while those parts cross the middle of the window. */
  private markTheTab(): void {
    const crossing = new Set<Element>();
    const destroyed = inject(DestroyRef);
    destroyed.onDestroy(() => this.section.current.set(''));
    afterNextRender(() => {
      const observer = new IntersectionObserver(
        (entries) => {
          for (const { target, isIntersecting } of entries) {
            if (isIntersecting) crossing.add(target);
            else crossing.delete(target);
          }
          this.section.current.set(crossing.size ? 'how-it-works' : '');
        },
        { rootMargin: '-45% 0px -54% 0px' },
      );
      for (const part of this.how()) observer.observe(part.nativeElement);
      destroyed.onDestroy(() => observer.disconnect());
    });
  }
}
