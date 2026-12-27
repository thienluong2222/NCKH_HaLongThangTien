import { ChangeDetectionStrategy, Component, ElementRef, inject, signal, viewChild } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { NavigationEnd, Router, RouterOutlet } from '@angular/router';
import { TranslatePipe } from '@ngx-translate/core';
import { filter } from 'rxjs';
import { FooterComponent } from './components/footer/footer.component';
import { HeaderComponent } from './components/header/header.component';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [RouterOutlet, TranslatePipe, HeaderComponent, FooterComponent],
  templateUrl: './app.component.html',
  styleUrl: './app.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AppComponent {
  private readonly main = viewChild.required<ElementRef<HTMLElement>>('main');
  /** The footer waits for the first page; otherwise it shows up under an empty one and then jumps down. */
  readonly pageReady = signal(false);

  constructor() {
    let currentPath: string | undefined;
    inject(Router)
      .events.pipe(
        filter((event): event is NavigationEnd => event instanceof NavigationEnd),
        takeUntilDestroyed(),
      )
      .subscribe((event) => {
        const path = event.urlAfterRedirects.split(/[?#]/)[0];
        // A new page: move keyboard and screen-reader focus to it, as a full page load would.
        if (currentPath !== undefined && path !== currentPath) this.focusMain();
        currentPath = path;
        this.pageReady.set(true);
      });
  }

  /** Not a plain #main link: <base href="/"> would turn that into a trip to the home page. */
  skipToMain(event: Event): void {
    event.preventDefault();
    this.focusMain();
    this.main().nativeElement.scrollIntoView();
  }

  private focusMain(): void {
    this.main().nativeElement.focus({ preventScroll: true });
  }
}
