import { ChangeDetectionStrategy, Component, ElementRef, Injector, afterNextRender, computed, effect, inject } from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { ChatBoxComponent } from '../../components/chat-box/chat-box.component';
import { EvidenceStage, ExplanationTabsComponent } from '../../components/explanation-tabs/explanation-tabs.component';
import { PhotoCreditComponent } from '../../components/photo-credit/photo-credit.component';
import { PictureComponent } from '../../components/picture/picture.component';
import { ResultsCardComponent } from '../../components/results-card/results-card.component';
import { SoftPictureComponent } from '../../components/soft-picture/soft-picture.component';
import { UploadComponent } from '../../components/upload/upload.component';
import { PICTURES } from '../../data/pictures';
import { ArriveDirective } from '../../motion/arrive.directive';
import { DetectionPhase, FestivalDetectionService } from '../../services/festival-detection.service';
import { TranslationService } from '../../services/translation.service';
import { scrollBehavior } from '../../utils/motion';
import { setPageTitle } from '../../utils/page-title';

/** The tool: a file on the left; on the right the wait, the questions and the result. */
@Component({
  selector: 'app-identify',
  standalone: true,
  imports: [
    TranslatePipe,
    ArriveDirective,
    ChatBoxComponent,
    ExplanationTabsComponent,
    PhotoCreditComponent,
    PictureComponent,
    ResultsCardComponent,
    SoftPictureComponent,
    UploadComponent,
  ],
  templateUrl: './identify.component.html',
  styleUrl: './identify.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class IdentifyComponent {
  readonly detection = inject(FestivalDetectionService);
  private readonly i18n = inject(TranslationService);
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly injector = inject(Injector);

  readonly river = PICTURES.bandRiver;
  readonly opera = PICTURES.operaLongXuyen;
  readonly notes = ['scope', 'notProbability', 'check'];

  readonly showsEvidence = computed(
    () =>
      (this.detection.phase() === 'question' || this.detection.phase() === 'finished') &&
      this.detection.contenders().length > 0,
  );

  readonly stage = computed<EvidenceStage>(() => {
    if (this.detection.phase() === 'question') return 'soFar';
    return this.detection.winners().length ? 'final' : 'undecided';
  });

  constructor() {
    setPageTitle(() => this.i18n.text('title.identify'));
    // A recognition started on the front page finds out by itself whether the server is there.
    if (this.detection.server() !== 'ready' && !this.detection.busy()) void this.detection.checkServer();

    // Bring each new step to the visitor. Whatever was already on screen when the page opened stays put.
    let shown = this.stepId();
    effect(() => {
      const step = this.stepId();
      const phase = this.detection.phase();
      if (step === shown) return;
      shown = step;
      if (phase !== 'idle') afterNextRender(() => this.bringIntoView(phase), { injector: this.injector });
    });
  }

  private stepId(): string {
    return `${this.detection.phase()}/${this.detection.question()?.turn ?? ''}`;
  }

  private bringIntoView(phase: DetectionPhase): void {
    const page = this.host.nativeElement;
    const heading = page.querySelector<HTMLElement>('.spread__record h2');
    if (!heading) return;
    const behavior = scrollBehavior();

    if (this.detection.busy()) {
      // Only make sure the progress can be seen; the picture and the stop button matter more.
      heading.scrollIntoView({ behavior, block: 'nearest' });
      return;
    }
    heading.focus({ preventScroll: true });
    // On wide screens the site header covers the top of the window; styles.scss keeps that much clear.
    const covered = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0;
    const { top } = heading.getBoundingClientRect();
    if (top >= covered && top < innerHeight * 0.4) return; // already near the top
    const target = phase === 'question' ? page.querySelector('.spread') : heading;
    target?.scrollIntoView({ behavior, block: 'start' });
  }
}
