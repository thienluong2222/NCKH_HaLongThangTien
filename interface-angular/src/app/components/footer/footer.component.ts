import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { HERITAGE, type Photo } from '../../data/heritage';
import { PICTURES, type Picture } from '../../data/pictures';
import { LINKS } from '../../data/school';
import type { Bilingual } from '../../data/signs';
import { TranslationService } from '../../services/translation.service';
import { IconComponent } from '../icon/icon.component';
import { PhotoCreditComponent } from '../photo-credit/photo-credit.component';
import { PictureComponent } from '../picture/picture.component';

/** Every photograph on the site, once. */
function allPhotos(): { subject: Bilingual; photo: Photo }[] {
  const records = HERITAGE.map(({ shortName, photo }) => ({ subject: shortName, photo }));
  const others: Picture[] = Object.values(PICTURES);
  return [...records, ...others].flatMap(({ subject, photo }, index, list) =>
    photo && list.findIndex((other) => other.photo?.url === photo.url) === index ? [{ subject, photo }] : [],
  );
}

@Component({
  selector: 'app-footer',
  standalone: true,
  imports: [TranslatePipe, IconComponent, PhotoCreditComponent, PictureComponent],
  templateUrl: './footer.component.html',
  styleUrl: './footer.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class FooterComponent {
  readonly i18n = inject(TranslationService);
  readonly links = [
    { key: 'footer.register', url: LINKS.register },
    { key: 'school.university', url: LINKS.university },
    { key: 'footer.college', url: LINKS.college },
    { key: 'footer.source', url: LINKS.source },
  ];
  readonly bridge = PICTURES.bandBridge;
  readonly photos = allPhotos();
}
