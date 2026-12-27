import { Injectable, inject, signal } from '@angular/core';
import { NavigationStart, Router } from '@angular/router';
import { HERITAGE, type HeritageCategory } from '../data/heritage';

const isRecord = (url: string) => url.startsWith('/heritage/');

/** What the library remembers while visitors go back and forth between it and the records. */
@Injectable({ providedIn: 'root' })
export class LibraryService {
  /** The record that was opened last, so its picture can travel between a grid of pictures and the record. */
  readonly opened = signal<string | null>(null);
  /** The kind of heritage chosen in the library; null shows everything. */
  readonly category = signal<HeritageCategory | null>(null);

  /** What fits next to the upload box, three to a row. */
  readonly glance = HERITAGE.slice(0, 9);
  /** The record there that the mouse was on last. The empty upload box shows its colours. */
  readonly pointed = signal(HERITAGE[0].slug);

  constructor() {
    const router = inject(Router);
    router.events.subscribe((event) => {
      // Between the front page and the library no record opens or closes, so no picture should fly across.
      if (event instanceof NavigationStart && !isRecord(event.url) && !isRecord(router.url)) this.opened.set(null);
    });
  }
}
