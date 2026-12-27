import { Routes } from '@angular/router';
import { LandingComponent } from './pages/landing/landing.component';

export const routes: Routes = [
  { path: '', component: LandingComponent, pathMatch: 'full' },
  {
    path: 'identify',
    loadComponent: () => import('./pages/identify/identify.component').then((m) => m.IdentifyComponent),
  },
  {
    path: 'heritage',
    loadComponent: () => import('./pages/library/library.component').then((m) => m.LibraryComponent),
  },
  {
    path: 'heritage/:slug',
    loadComponent: () =>
      import('./pages/heritage-entry/heritage-entry.component').then((m) => m.HeritageEntryComponent),
  },
  {
    path: '**',
    loadComponent: () => import('./pages/not-found/not-found.component').then((m) => m.NotFoundComponent),
  },
];
