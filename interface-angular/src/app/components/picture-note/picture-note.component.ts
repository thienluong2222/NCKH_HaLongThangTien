import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { HERITAGE } from '../../data/heritage';
import { TranslationService } from '../../services/translation.service';

/** Goes with a grid of pictures: says which ones are real photographs and which were made with AI. */
@Component({
  selector: 'app-picture-note',
  standalone: true,
  template: `<p class="note">{{ text() }}</p>`,
  styles: `
    .note {
      max-inline-size: var(--measure);
      color: var(--ink-soft);
      font-size: var(--text-xs);
    }
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class PictureNoteComponent {
  private readonly i18n = inject(TranslationService);

  readonly text = computed(() => {
    const generated = HERITAGE.filter((entry) => !entry.photo).map(
      (entry) => this.i18n.pick(entry.shortName).replace(/ /g, '\u00a0'), // a name stays on one line
    );
    return generated.length
      ? this.i18n.text('pictures.mixed', { names: this.i18n.list(generated, 'and') })
      : this.i18n.text('pictures.real');
  });
}
