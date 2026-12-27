import { ChangeDetectionStrategy, Component, input } from '@angular/core';
import type { Area } from '../../data/landing';

/**
 * A sign found in a picture: a frame around it and, if it has one, its name on a yellow label.
 * Goes inside a positioned box that has exactly the shape of the picture. Text next to the picture says the same.
 *
 * Classes for the label: "end" lets it grow to the left, "below" and "inside" move it when there is no room above.
 * --label-top: how much of the frame is cut off at the top, so that a label inside it stays in view.
 */
@Component({
  selector: 'app-found-sign',
  standalone: true,
  template: `@if (label()) {<b class="sign-label">{{ label() }}</b>}`,
  styles: `
    :host {
      --frame: 3px;
      position: absolute;
      left: var(--x);
      top: var(--y);
      width: var(--w);
      height: var(--h);
      border: var(--frame) solid var(--found);
    }
    .sign-label {
      position: absolute;
      left: calc(-1 * var(--frame));
      bottom: 100%;
      padding: 0.16em 0.55em 0.24em;
      font-size: var(--label-size, clamp(min(0.875rem, 4.4vw), 1.15vw, 1.0625rem)); /* never wider than the picture */
      line-height: 1.3;
      white-space: nowrap;
    }
    :host(.end) .sign-label { left: auto; right: calc(-1 * var(--frame)); }
    :host(.below) .sign-label { top: 100%; bottom: auto; }
    :host(.inside) .sign-label { top: var(--label-top, 0); bottom: auto; left: 0; }
  `,
  host: {
    'aria-hidden': 'true',
    '[style.--x]': 'area().x + "%"',
    '[style.--y]': 'area().y + "%"',
    '[style.--w]': 'area().w + "%"',
    '[style.--h]': 'area().h + "%"',
  },
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class FoundSignComponent {
  readonly area = input.required<Area>();
  readonly label = input('');
}
