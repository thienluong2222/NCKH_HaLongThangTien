import { ChangeDetectionStrategy, Component, computed, effect, inject, signal } from '@angular/core';
import { RouterLink } from '@angular/router';
import { TranslatePipe } from '@ngx-translate/core';
import { heritageByKey, nameForKey } from '../../data/heritage';
import { signFor } from '../../data/signs';
import { FestivalDetectionService } from '../../services/festival-detection.service';
import { TranslationService } from '../../services/translation.service';
import { toLedger } from '../../utils/evidence';
import { isVideo } from '../../utils/uploads';
import { HeritageGridComponent } from '../heritage-grid/heritage-grid.component';
import { RecordFieldsComponent } from '../record-fields/record-fields.component';

/** The right page of the catalogue: the collection, a wait, a result, or an honest "not enough". */
@Component({
  selector: 'app-results-card',
  standalone: true,
  imports: [RouterLink, TranslatePipe, HeritageGridComponent, RecordFieldsComponent],
  templateUrl: './results-card.component.html',
  styleUrl: './results-card.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ResultsCardComponent {
  readonly detection = inject(FestivalDetectionService);
  readonly i18n = inject(TranslationService);
  readonly seconds = signal(0);

  readonly view = computed(() => {
    if (this.detection.busy()) return 'busy';
    if (this.detection.phase() !== 'finished') return 'collection';
    if (this.detection.winners().length) return 'result';
    return this.detection.contenders().length ? 'none' : 'nothing';
  });

  readonly isVideo = computed(() => {
    const file = this.detection.file();
    return file !== null && isVideo(file);
  });

  readonly result = computed(() => {
    const [best, ...others] = this.detection.winners();
    if (!best) return null;
    return {
      name: this.i18n.pick(nameForKey(best.key)),
      score: best.score,
      entry: heritageByKey(best.key),
      others: others.map((other) => `${this.i18n.pick(nameForKey(other.key))} (${other.score})`),
    };
  });

  /** When nothing passes: the closest tradition, and what a better picture would show. */
  readonly closest = computed(() => {
    const [best] = this.detection.contenders();
    if (!best) return null;
    const { missingRequired, missingSupporting } = toLedger(best);
    const labels = [...missingRequired, ...missingSupporting].flatMap((rule) => rule.params);
    const names = [...new Set(labels.map((label) => this.i18n.pick(signFor(label).name)))].slice(0, 3);
    return { name: this.i18n.pick(nameForKey(best.key)), score: best.score, signs: this.i18n.list(names, 'or') };
  });

  constructor() {
    effect(
      (onCleanup) => {
        if (!this.detection.busy()) return;
        const started = Date.now();
        this.seconds.set(0);
        const timer = setInterval(() => this.seconds.set(Math.round((Date.now() - started) / 1000)), 1000);
        onCleanup(() => clearInterval(timer));
      },
      { allowSignalWrites: true },
    );
  }
}
