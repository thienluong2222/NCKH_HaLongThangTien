import { ChangeDetectionStrategy, Component, computed, inject, input, signal } from '@angular/core';
import type { HeritageEntry } from '../../data/heritage';
import { recordPicture } from '../../data/pictures';
import { TranslationService } from '../../services/translation.service';
import { PhotoCreditComponent } from '../photo-credit/photo-credit.component';
import { PictureComponent } from '../picture/picture.component';

/** The picture of a tradition, mounted on board. While a file is missing, the mount shows what the picture is of. */
@Component({
  selector: 'app-object-plate',
  standalone: true,
  imports: [PhotoCreditComponent, PictureComponent],
  template: `
    <figure>
      <div class="plate" [class.framed]="!large()" [class.plate--large]="large()">
        @if (missing()) {
          <p class="plate__pending">{{ i18n.pick(entry().object) }}</p>
        } @else {
          <app-picture
            class="plate__image"
            [picture]="picture()"
            [alt]="large() ? entry().photo?.alt : undefined"
            [sizes]="sizes()"
            [load]="priority() ? 'first' : 'lazy'"
            (missing)="failed.set(entry().slug)"
          />
        }
      </div>
      @if (large()) {
        <figcaption class="plate__caption">
          @if (missing()) {
            {{ i18n.text('entry.imageMissing') }}
          } @else {
            @if (entry().photo; as photo) {
              {{ subject() }}. <app-photo-credit [photo]="photo" />
            } @else {
              {{ i18n.text('entry.imageCaption', { object: i18n.pick(entry().object) }) }}
            }
          }
        </figcaption>
      }
    </figure>
  `,
  styleUrl: './object-plate.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ObjectPlateComponent {
  readonly i18n = inject(TranslationService);
  readonly entry = input.required<HeritageEntry>();
  /** How wide the picture is drawn, as in the HTML sizes attribute, so the browser fetches the smallest file that is sharp. */
  readonly sizes = input.required<string>();
  /** The one picture that carries a page: larger, with a caption and a full description. */
  readonly large = input(false);
  /** On screen when the page opens, so it is worth loading first. */
  readonly priority = input(false);

  readonly picture = computed(() => recordPicture(this.entry()));

  /** What the photograph shows, and where and when, if its source says so. */
  readonly subject = computed(() => {
    const { object, photo } = this.entry();
    return [object, ...(photo?.taken ? [photo.taken] : [])].map((part) => this.i18n.pick(part)).join(', ');
  });

  /** Remembers whose file failed, so moving to another record tries that record's picture afresh. */
  readonly failed = signal('');
  readonly missing = computed(() => this.failed() === this.entry().slug);
}
