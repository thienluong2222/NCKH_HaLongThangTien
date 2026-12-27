import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { PhotoCreditComponent } from '../../../components/photo-credit/photo-credit.component';
import { PictureComponent } from '../../../components/picture/picture.component';
import { PICTURES } from '../../../data/pictures';
import { LINKS, TEAM } from '../../../data/school';
import { ArriveDirective } from '../../../motion/arrive.directive';
import { TranslationService } from '../../../services/translation.service';

/** Who is behind the project: the university, the college and the team. */
@Component({
  selector: 'app-school',
  standalone: true,
  imports: [TranslatePipe, ArriveDirective, PhotoCreditComponent, PictureComponent],
  templateUrl: './school.component.html',
  styleUrl: './school.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class SchoolComponent {
  readonly i18n = inject(TranslationService);
  readonly campus = PICTURES.campus;
  readonly links = LINKS;
  readonly team = TEAM;
}
