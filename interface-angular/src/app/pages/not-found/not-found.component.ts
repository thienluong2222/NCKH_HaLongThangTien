import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { RouterLink } from '@angular/router';
import { TranslatePipe } from '@ngx-translate/core';
import { PhotoCreditComponent } from '../../components/photo-credit/photo-credit.component';
import { PictureComponent } from '../../components/picture/picture.component';
import { PICTURES } from '../../data/pictures';
import { TranslationService } from '../../services/translation.service';
import { setPageTitle } from '../../utils/page-title';

@Component({
  selector: 'app-not-found',
  standalone: true,
  imports: [RouterLink, TranslatePipe, PhotoCreditComponent, PictureComponent],
  template: `
    <section class="title-band on-blue missing" aria-labelledby="missing-title">
      <app-picture class="title-band__picture" [picture]="river" [decorative]="true" sizes="(min-width: 42rem) 100vw, 75vw" load="first" />
      <div class="page missing__text">
        <h1 id="missing-title" class="title-band__title">{{ 'notFound.title' | translate }}</h1>
        <p class="title-band__lede">{{ 'notFound.text' | translate }}</p>
        <div class="missing__actions">
          <a class="button button--on-blue" routerLink="/">{{ 'notFound.home' | translate }}</a>
          <a class="link" routerLink="/heritage">{{ 'notFound.library' | translate }}</a>
        </div>
      </div>
      <p class="credit"><app-photo-credit [photo]="river.photo" /></p>
    </section>
  `,
  styles: `
    .missing { display: grid; align-items: center; min-block-size: min(38rem, calc(100svh - var(--head))); }
    .credit { inset-inline-end: 0; }
    .missing__text { display: grid; grid-template-columns: minmax(0, 1fr); justify-items: start; gap: var(--space-4); }
    .missing__actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: var(--space-3) var(--space-6);
      margin-block-start: var(--space-3);
    }
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class NotFoundComponent {
  readonly river = PICTURES.bandLoneBoat;

  constructor() {
    const i18n = inject(TranslationService);
    setPageTitle(() => i18n.text('title.notFound'));
  }
}
