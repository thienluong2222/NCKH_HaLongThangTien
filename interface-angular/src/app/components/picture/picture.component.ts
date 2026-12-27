import { ChangeDetectionStrategy, Component, computed, inject, input, output } from '@angular/core';
import type { Picture } from '../../data/pictures';
import { TranslationService } from '../../services/translation.service';

/** A picture that fills the box it is put in. The browser picks the smallest file that is sharp. */
@Component({
  selector: 'app-picture',
  standalone: true,
  template: `
    <img
      [attr.loading]="load() === 'lazy' ? 'lazy' : 'eager'"
      [attr.fetchpriority]="load() === 'first' ? 'high' : load() === 'later' ? 'low' : null"
      [attr.width]="width()"
      [attr.height]="picture().height"
      [sizes]="sizes()"
      [srcset]="sourceSet()"
      [src]="file(picture().widths[0])"
      [alt]="decorative() ? '' : i18n.pick(alt() ?? picture().alt)"
      [style.object-position]="focus() || null"
      decoding="async"
      (error)="missing.emit()"
    />
  `,
  styles: `
    :host { display: block; }
    img { inline-size: 100%; block-size: 100%; object-fit: cover; object-position: var(--focus, 50% 50%); }
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class PictureComponent {
  readonly i18n = inject(TranslationService);
  readonly picture = input.required<Picture>();
  /**
   * How wide the picture is drawn, as in the HTML sizes attribute. On phones the pages give about two thirds of that:
   * their screens have three pixels where two already look sharp, and mobile data costs money.
   */
  readonly sizes = input.required<string>();
  /** The first picture on screen, one that follows soon after, or one further down the page. */
  readonly load = input<'first' | 'later' | 'lazy'>('lazy');
  /** Only there for the mood, or next to text that says the same. */
  readonly decorative = input(false);
  /** Replaces the description of the picture. */
  readonly alt = input<Picture['alt']>();
  /** What to keep when the box cuts something off, as in CSS object-position. */
  readonly focus = input<string>();
  readonly missing = output<void>();

  readonly width = computed(() => this.picture().widths[this.picture().widths.length - 1]);
  readonly sourceSet = computed(() =>
    this.picture()
      .widths.map((width) => `${this.file(width)} ${width}w`)
      .join(', '),
  );

  file(width: number): string {
    return `images/${this.picture().file}-${width}.webp`;
  }
}
