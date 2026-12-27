import { ChangeDetectionStrategy, Component } from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { PhotoCreditComponent } from '../../../components/photo-credit/photo-credit.component';
import { PictureComponent } from '../../../components/picture/picture.component';
import { SoftPictureComponent } from '../../../components/soft-picture/soft-picture.component';
import { PICTURES } from '../../../data/pictures';
import { ArriveDirective } from '../../../motion/arrive.directive';
import { STARTING_SCORE } from '../../../utils/evidence';
import { ScoreRulerComponent } from '../score-ruler.component';

/** A picture the system cannot read. The viewfinder wanders over it and never closes: nothing was found. */
@Component({
  selector: 'app-limits',
  standalone: true,
  imports: [TranslatePipe, ArriveDirective, PhotoCreditComponent, PictureComponent, SoftPictureComponent, ScoreRulerComponent],
  templateUrl: './limits.component.html',
  styleUrl: './limits.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LimitsComponent {
  readonly race = PICTURES.ngoRace;
  readonly nothingFound = STARTING_SCORE;
}
