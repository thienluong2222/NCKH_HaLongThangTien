import { ChangeDetectionStrategy, Component, input } from '@angular/core';

/**
 * The colours of a photograph, stretched behind the text of a section. It uses a tiny, blurred copy: the one that
 * scripts/pictures.py saves with --soft, or one made from the visitor's own picture (utils/colours.ts).
 * The section needs the class "has-glow"; --glow sets the strength.
 */
@Component({
  selector: 'app-soft-picture',
  standalone: true,
  template: `<img [src]="src() ?? 'images/' + file() + '-soft.webp'" alt="" loading="lazy" />`,
  styles: `
    :host {
      position: absolute;
      inset: 0;
      z-index: -1;
      overflow: hidden;
      opacity: var(--glow, 0.3);
      pointer-events: none;
    }
    img { inline-size: 100%; block-size: 100%; object-fit: cover; transform: scale(1.12); }
  `,
  host: { 'aria-hidden': 'true' },
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class SoftPictureComponent {
  /** As in Picture.file, for example "photos/palanquin". */
  readonly file = input<string>();
  /** Or the copy itself. */
  readonly src = input<string>();
}
