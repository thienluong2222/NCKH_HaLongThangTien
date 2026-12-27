import { ChangeDetectionStrategy, Component, computed, effect, inject, input } from '@angular/core';
import { RouterLink } from '@angular/router';
import { TranslatePipe } from '@ngx-translate/core';
import { IconComponent } from '../../components/icon/icon.component';
import { ObjectPlateComponent } from '../../components/object-plate/object-plate.component';
import { PhotoCreditComponent } from '../../components/photo-credit/photo-credit.component';
import { PictureComponent } from '../../components/picture/picture.component';
import { RecordFieldsComponent } from '../../components/record-fields/record-fields.component';
import { SoftPictureComponent } from '../../components/soft-picture/soft-picture.component';
import { HERITAGE, heritageBySlug } from '../../data/heritage';
import { MORE_PICTURES, ratioOf, recordPicture } from '../../data/pictures';
import { signFor } from '../../data/signs';
import { ArriveDirective } from '../../motion/arrive.directive';
import { LibraryService } from '../../services/library.service';
import { TranslationService } from '../../services/translation.service';
import { setPageTitle } from '../../utils/page-title';
import { NotFoundComponent } from '../not-found/not-found.component';

@Component({
  selector: 'app-heritage-entry',
  standalone: true,
  imports: [
    RouterLink,
    TranslatePipe,
    ArriveDirective,
    IconComponent,
    NotFoundComponent,
    ObjectPlateComponent,
    PhotoCreditComponent,
    PictureComponent,
    RecordFieldsComponent,
    SoftPictureComponent,
  ],
  templateUrl: './heritage-entry.component.html',
  styleUrl: './heritage-entry.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class HeritageEntryComponent {
  readonly i18n = inject(TranslationService);
  private readonly library = inject(LibraryService);

  /** From the address: /heritage/:slug */
  readonly slug = input.required<string>();
  readonly entry = computed(() => heritageBySlug(this.slug()));
  readonly picture = computed(() => recordPicture(this.entry()!));
  readonly more = computed(() =>
    (MORE_PICTURES[this.slug()] ?? []).map((picture) => ({ picture, ratio: ratioOf(picture) })),
  );

  readonly signGroups = computed(() => {
    const signs = this.entry()?.signs;
    if (!signs) return [];
    return [
      { key: 'entry.keySigns', signs: signs.required },
      { key: 'entry.supportingSigns', signs: signs.supporting },
    ]
      .filter((group) => group.signs.length)
      .map((group) => ({ key: group.key, signs: group.signs.map((label) => signFor(label)) }));
  });

  readonly sources = computed(() =>
    (this.entry()?.sources ?? []).map((source) => ({
      ...source,
      site: new URL(source.url).hostname.replace(/^www\./, ''),
    })),
  );

  /** Neighbours in library order; the last record leads back to the first. */
  readonly neighbours = computed(() => {
    const index = HERITAGE.findIndex((entry) => entry.slug === this.slug());
    return [{ rel: 'prev', offset: -1 }, { rel: 'next', offset: 1 }].map(({ rel, offset }) => {
      const entry = HERITAGE[(index + offset + HERITAGE.length) % HERITAGE.length];
      return { rel, entry, picture: recordPicture(entry) };
    });
  });

  constructor() {
    setPageTitle(() => {
      const entry = this.entry();
      return entry
        ? this.i18n.text('title.entry', { name: this.i18n.pick(entry.name) })
        : this.i18n.text('title.notFound');
    });
    effect(() => this.library.opened.set(this.entry()?.slug ?? null), { allowSignalWrites: true });
  }
}
