import { ChangeDetectionStrategy, Component, inject, output } from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { PhotoCreditComponent } from '../../../components/photo-credit/photo-credit.component';
import { PictureComponent } from '../../../components/picture/picture.component';
import { PICTURES } from '../../../data/pictures';
import { ArriveDirective } from '../../../motion/arrive.directive';
import { TranslationService } from '../../../services/translation.service';

/** The last word: your turn, with a photo of your own. */
@Component({
  selector: 'app-close',
  standalone: true,
  imports: [TranslatePipe, ArriveDirective, PhotoCreditComponent, PictureComponent],
  templateUrl: './close.component.html',
  styleUrl: './close.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class CloseComponent {
  readonly i18n = inject(TranslationService);
  readonly picture = PICTURES.moonLute;
  /** The visitor wants to choose a file. */
  readonly choose = output<void>();
}
