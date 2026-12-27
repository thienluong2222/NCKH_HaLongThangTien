import { ChangeDetectionStrategy, ChangeDetectorRef, Component, computed, inject, signal } from '@angular/core';
import { RouterLink } from '@angular/router';
import { TranslatePipe } from '@ngx-translate/core';
import { IconComponent } from '../../components/icon/icon.component';
import { ObjectPlateComponent } from '../../components/object-plate/object-plate.component';
import { PictureNoteComponent } from '../../components/picture-note/picture-note.component';
import { PictureComponent } from '../../components/picture/picture.component';
import { HERITAGE, type HeritageCategory } from '../../data/heritage';
import { PICTURES } from '../../data/pictures';
import { ArriveDirective } from '../../motion/arrive.directive';
import { LibraryService } from '../../services/library.service';
import { TranslationService } from '../../services/translation.service';
import { prefersStillness } from '../../utils/motion';
import { setPageTitle } from '../../utils/page-title';

/** Not yet in the types of this TypeScript version. */
type PageWithTransitions = Document & { startViewTransition?: (update: () => void) => { finished: Promise<void> } };

/** The whole collection, with a filter by kind. */
@Component({
  selector: 'app-library',
  standalone: true,
  imports: [
    RouterLink,
    TranslatePipe,
    ArriveDirective,
    IconComponent,
    ObjectPlateComponent,
    PictureComponent,
    PictureNoteComponent,
  ],
  templateUrl: './library.component.html',
  styleUrl: './library.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LibraryComponent {
  readonly i18n = inject(TranslationService);
  readonly library = inject(LibraryService);
  private readonly changes = inject(ChangeDetectorRef);

  readonly pond = PICTURES.bandPagoda;
  readonly boat = PICTURES.ngoBoatBow;
  /** Everything, or one of the kinds that have a record, in the order of the collection. */
  readonly choices: (HeritageCategory | null)[] = [null, ...new Set(HERITAGE.map((entry) => entry.category))];
  readonly shown = computed(() => {
    const category = this.library.category();
    return category ? HERITAGE.filter((entry) => entry.category === category) : HERITAGE;
  });
  /** The cards are on their way to their new places. */
  readonly sorting = signal(false);
  /** Counts the choices, so the end of an overtaken one changes nothing. */
  private turn = 0;

  constructor() {
    setPageTitle(() => this.i18n.text('title.library'));
  }

  /** The cards that stay slide to their new places, the others fade. */
  choose(category: HeritageCategory | null): void {
    if (category === this.library.category()) return;
    const show = () => {
      this.library.category.set(category);
      this.changes.detectChanges();
    };
    const page: PageWithTransitions = document;
    if (!page.startViewTransition || prefersStillness()) return show();

    const root = page.documentElement;
    root.dataset['way'] = 'stay'; // only the cards move (_motion.scss)
    this.sorting.set(true);
    this.changes.detectChanges(); // the browser takes its picture of the old order right after this
    const mine = (this.turn += 1);
    page
      .startViewTransition(show)
      .finished.catch(() => undefined)
      .then(() => {
        if (mine !== this.turn) return; // another choice came in between
        this.sorting.set(false);
        if (root.dataset['way'] === 'stay') delete root.dataset['way'];
      });
  }
}
