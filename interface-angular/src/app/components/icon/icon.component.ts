import { ChangeDetectionStrategy, Component, input } from '@angular/core';

// Drawn on a 20px grid with one 1.5px stroke.
const PATHS = {
  photo: 'M3 4.5h14v11H3zM3 13l3.75-3.75 3.5 3.5 2-2L17 15.5M13 7.75h.01',
  external: 'M11.5 4H16v4.5M16 4l-6.5 6.5M13.5 11.5V16H4V6.5h4.5',
  warning: 'M10 3.75 17.25 16.25H2.75zM10 8.5v3.25M10 13.9h.01',
  chevron: 'M6 8l4 4 4-4',
  back: 'M12 6l-4 4 4 4',
  forward: 'M8 6l4 4-4 4',
  pause: 'M7.25 4.5v11M12.75 4.5v11',
  play: 'M6.5 4.25v11.5L15.75 10z',
  close: 'M5 5l10 10M15 5L5 15',
};

export type IconName = keyof typeof PATHS;

/** Decorative by design: the text beside an icon always carries the meaning. */
@Component({
  selector: 'app-icon',
  standalone: true,
  template: `
    <svg viewBox="0 0 20 20" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.5"
      stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">
      <path [attr.d]="path[name()]" />
    </svg>
  `,
  styles: `
    :host { display: inline-flex; flex: none; }
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class IconComponent {
  readonly name = input.required<IconName>();
  readonly path = PATHS;
}
