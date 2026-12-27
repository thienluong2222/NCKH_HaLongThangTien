import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { PhotoCreditComponent } from '../../../components/photo-credit/photo-credit.component';
import { PictureComponent } from '../../../components/picture/picture.component';
import { QUESTION } from '../../../data/landing';
import { ratioOf } from '../../../data/pictures';
import { signFor } from '../../../data/signs';
import { ArriveDirective } from '../../../motion/arrive.directive';
import { TranslationService } from '../../../services/translation.service';
import { DECISION_SCORE, scoreFor } from '../../../utils/evidence';
import { FoundSignComponent } from '../found-sign.component';
import { ScoreRulerComponent } from '../score-ruler.component';

/** Try it: the visitor says which instruments they see, and the score moves the way it does in the backend. */
@Component({
  selector: 'app-ask',
  standalone: true,
  imports: [TranslatePipe, ArriveDirective, PhotoCreditComponent, PictureComponent, FoundSignComponent, ScoreRulerComponent],
  templateUrl: './ask.component.html',
  styleUrl: './ask.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AskComponent {
  readonly i18n = inject(TranslationService);

  readonly picture = QUESTION.picture;
  readonly ratio = ratioOf(QUESTION.picture);
  readonly found = QUESTION.found;
  readonly options = QUESTION.options.map(({ name: side, ...option }) => ({ ...option, side, name: signFor(option.label).name }));

  readonly ticked = signal<string[]>([]);
  /** The instrument under the mouse, in the list or in the photograph; it lights up in both. */
  readonly pointed = signal('');
  readonly before = scoreFor([QUESTION.start]);
  readonly score = computed(() => {
    const confirmed = this.options.filter((option) => this.ticked().includes(option.label));
    return scoreFor([QUESTION.start, ...confirmed.map((option) => option.weight)]);
  });
  readonly enough = computed(() => this.score() >= DECISION_SCORE);
  readonly verdict = computed(() => this.i18n.text(this.enough() ? 'landing.askEnough' : 'landing.askNotYet'));

  tick(label: string, on: boolean): void {
    this.ticked.update((labels) => [...labels.filter((other) => other !== label), ...(on ? [label] : [])]);
  }
}
