import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import type { HeritageEntry } from '../../data/heritage';
import { TranslationService } from '../../services/translation.service';

interface Row {
  label: string;
  /** Each value: its words, then perhaps a number that must not be cut and more words. Empty in a blank record. */
  values: string[][];
}

/** The rows of a catalogue record. Without an entry it is the blank form shown while the server works. */
@Component({
  selector: 'app-record-fields',
  standalone: true,
  template: `
    <dl class="fields">
      @for (row of rows(); track row.label) {
        <div class="fields__row">
          <dt>{{ row.label }}</dt>
          <dd>
            @for (value of row.values; track $index) {
              <span class="value">
                @for (part of value; track $index) {
                  <span [class.whole]="$odd">{{ part }}</span>
                }
              </span>
            }
          </dd>
        </div>
      }
    </dl>
  `,
  styles: `
    :host { display: block; }
    .value { display: block; }
    .whole { white-space: nowrap; }
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class RecordFieldsComponent {
  private readonly i18n = inject(TranslationService);

  readonly entry = input<HeritageEntry>();
  /** Set for the result of a recognition; a library record has no score. */
  readonly score = input<number>();
  /** Other traditions above the threshold, already formatted. */
  readonly alsoPassed = input<string[]>([]);

  readonly rows = computed<Row[]>(() => {
    const entry = this.entry();
    const score = this.score();
    const label = (key: string) => this.i18n.text(`record.${key}`);
    if (!entry) {
      return ['score', 'category', 'place', 'time', 'registered'].map((key) => ({
        label: label(key),
        values: key === 'score' && score !== undefined ? [[this.i18n.text('record.scoreValue', { score })]] : [],
      }));
    }

    const unknown = label('unknown');
    const rows: Row[] = [];
    const add = (key: string, ...values: string[][]) => rows.push({ label: label(key), values });
    if (score !== undefined) add('score', [this.i18n.text('record.scoreValue', { score })]);
    if (this.alsoPassed().length) add('alsoPassed', ...this.alsoPassed().map((other) => [other]));
    add('category', [this.i18n.text(`category.${entry.category}`)]);
    if (entry.community) add('community', [this.i18n.pick(entry.community)]);
    add('place', [entry.place ? this.i18n.pick(entry.place) : unknown]);
    add('time', [entry.time ? this.i18n.pick(entry.time) : unknown]);
    const registrations = entry.registrations.map(({ scope, decision, date }) => {
      const place = scope ? `${this.i18n.pick(scope)}: ` : '';
      const number = this.i18n.name(decision);
      const [before, after] = this.i18n.text('record.registration', { decision: number, date: this.i18n.date(date) }).split(number);
      return [place + before, number, after];
    });
    add('registered', ...(registrations.length ? registrations : [[unknown]]));
    if (entry.unesco) add('unesco', [this.i18n.pick(entry.unesco)]);
    return rows;
  });
}
