import { DOCUMENT } from '@angular/common';
import { provideHttpClient } from '@angular/common/http';
import { APP_INITIALIZER, ApplicationConfig, inject, provideZoneChangeDetection } from '@angular/core';
import {
  ActivatedRouteSnapshot,
  PreloadAllModules,
  ViewTransitionInfo,
  provideRouter,
  withComponentInputBinding,
  withInMemoryScrolling,
  withPreloading,
  withViewTransitions,
} from '@angular/router';
import { provideTranslateService } from '@ngx-translate/core';
import { TranslateHttpLoader, provideTranslateHttpLoader } from '@ngx-translate/http-loader';
import { routes } from './app.routes';
import { TranslationService } from './services/translation.service';

/** The pages in the order of the tabs. A record lies behind the library. */
const ORDER = ['', 'identify', 'heritage', 'heritage/:slug'];

function placeOf(route: ActivatedRouteSnapshot): number {
  while (route.firstChild) route = route.firstChild;
  return ORDER.indexOf(route.routeConfig?.path ?? '**');
}

/** Tells the styles which way the page slides (src/styles/_motion.scss). */
function slideTheWayOfTheTabs({ transition, from, to }: ViewTransitionInfo): void {
  const page = inject(DOCUMENT).documentElement;
  const [before, after] = [placeOf(from), placeOf(to)];
  if (before >= 0 && after >= 0 && before !== after) page.dataset['way'] = after > before ? 'forward' : 'back';
  // In a tab that is not visible the browser skips the animation and reports that as an error.
  transition.ready.catch(() => undefined);
  transition.finished.finally(() => delete page.dataset['way']).catch(() => undefined);
}

export const appConfig: ApplicationConfig = {
  providers: [
    provideZoneChangeDetection({ eventCoalescing: true }),
    provideRouter(
      routes,
      withComponentInputBinding(),
      withPreloading(PreloadAllModules), // the other pages are ready by the time someone goes there
      withInMemoryScrolling({ scrollPositionRestoration: 'enabled', anchorScrolling: 'enabled' }),
      withViewTransitions({ skipInitialTransition: true, onViewTransitionCreated: slideTheWayOfTheTabs }),
    ),
    provideHttpClient(),
    provideTranslateService({
      fallbackLang: 'en',
      loader: { provide: TranslateHttpLoader, useClass: TranslateHttpLoader },
    }),
    provideTranslateHttpLoader({ prefix: './i18n/', suffix: '.json' }),
    {
      // Texts are loaded before the first render, so no raw keys flash on screen.
      provide: APP_INITIALIZER,
      multi: true,
      deps: [TranslationService],
      useFactory: (translation: TranslationService) => () => translation.init(),
    },
  ],
};
