import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import type { Photo } from '../../data/heritage';
import { TranslationService } from '../../services/translation.service';

/**
 * "Photo: author", with a link to the page the photo comes from, if there is one; that page also states its licence.
 * Takes several photos too, and then names each author once.
 */
@Component({
  selector: 'app-photo-credit',
  standalone: true,
  template: `{{ i18n.text(photos().length > 1 ? 'credit.photos' : 'credit.photo') }}
    @for (item of photos(); track item.author; let last = $last) {@if (item.url) {<a [href]="item.url" target="_blank" rel="noopener">{{ i18n.name(item.author) }}</a
      >} @else {<span>{{ i18n.name(item.author) }}</span>}@if (!last) {;&ngsp;}}`,
  styles: `
    a { padding-block: 0.3125rem; } /* 24px to tap; inline padding does not move the lines apart */
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class PhotoCreditComponent {
  readonly i18n = inject(TranslationService);
  readonly photo = input.required<Photo | Photo[]>();

  readonly photos = computed(() => {
    const given = this.photo();
    const list = Array.isArray(given) ? given : [given];
    return list.filter((item, index) => list.findIndex((other) => other.author === item.author) === index);
  });
}
