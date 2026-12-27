import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { RouterLink } from '@angular/router';
import { TranslatePipe } from '@ngx-translate/core';
import { HERITAGE } from '../../data/heritage';
import { LibraryService } from '../../services/library.service';
import { TranslationService } from '../../services/translation.service';
import { ObjectPlateComponent } from '../object-plate/object-plate.component';
import { PictureNoteComponent } from '../picture-note/picture-note.component';

/** The collection at a glance. Each picture opens its record; if there are more, a link leads on to the rest. */
@Component({
  selector: 'app-heritage-grid',
  standalone: true,
  imports: [RouterLink, TranslatePipe, ObjectPlateComponent, PictureNoteComponent],
  template: `
    <ul class="grid">
      @for (entry of library.glance; track entry.slug) {
        <li>
          <a
            class="entry opens"
            [routerLink]="['/heritage', entry.slug]"
            (mouseenter)="library.pointed.set(entry.slug)"
            (focus)="library.pointed.set(entry.slug)"
            (click)="library.opened.set(entry.slug)"
          >
            <app-object-plate
              [entry]="entry"
              sizes="(min-width: 60rem) 10rem, 33vw"
              [style.view-transition-name]="library.opened() === entry.slug ? 'plate' : null"
            />
            <span class="entry__name"><span class="opens__name">{{ i18n.pick(entry.shortName) }}</span></span>
          </a>
        </li>
      }
    </ul>
    @if (more) {
      <a class="link" routerLink="/heritage">{{ 'landing.galleryAll' | translate }}</a>
    }
    <app-picture-note />
  `,
  styleUrl: './heritage-grid.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class HeritageGridComponent {
  readonly i18n = inject(TranslationService);
  readonly library = inject(LibraryService);
  readonly more = HERITAGE.length > this.library.glance.length;
}
