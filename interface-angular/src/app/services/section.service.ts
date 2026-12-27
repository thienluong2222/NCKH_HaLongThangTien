import { Injectable, signal } from '@angular/core';

/** Which part of the front page is on screen, for the tabs in the header. */
@Injectable({ providedIn: 'root' })
export class SectionService {
  /** The id a tab links to, or empty while another part is on screen. */
  readonly current = signal('');
}
