import { effect, inject } from '@angular/core';
import { Title } from '@angular/platform-browser';

/** Keeps the browser tab's title in step with the page and the language. Call it from a constructor. */
export function setPageTitle(text: () => string): void {
  const title = inject(Title);
  effect(() => title.setTitle(text()));
}
