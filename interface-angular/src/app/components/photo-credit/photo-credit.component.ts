import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import type { Photo } from '../../data/heritage';
import { TranslationService } from '../../services/translation.service';

/**
 * "Photo: author, licence", with links to the page the photo comes from and to the licence. Takes several photos too:
 * an author is then named once for each licence, and the list in the footer has every single photo.
 */
@Component({
  selector: 'app-photo-credit',
  standalone: true,
  template: `{{ i18n.text(photos().length > 1 ? 'credit.photos' : 'credit.photo') }}
    @for (item of photos(); track item.url; let last = $last) {<a [href]="item.url" target="_blank" rel="noopener">{{ item.author }}</a
      >@if (item.licence; as licence) {,
        <a class="licence" [href]="licence.url" target="_blank" rel="noopener">{{ licence.name }}</a
        >}@if (!last) {;&ngsp;}}`,
  styles: `
    a { padding-block: 0.3125rem; } /* 24px to tap; inline padding does not move the lines apart */
    .licence { white-space: nowrap; }
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class PhotoCreditComponent {
  readonly i18n = inject(TranslationService);
  readonly photo = input.required<Photo | Photo[]>();

  readonly photos = computed(() => {
    const given = this.photo();
    const list = Array.isArray(given) ? given : [given];
    const key = (item: Photo) => `${item.author} ${item.licence?.name}`;
    return list.filter((item, index) => list.findIndex((other) => key(other) === key(item)) === index);
  });
}
