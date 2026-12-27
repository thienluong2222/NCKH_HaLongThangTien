import { DOCUMENT } from '@angular/common';
import { Injectable, inject, signal } from '@angular/core';
import { TranslateService } from '@ngx-translate/core';
import { firstValueFrom } from 'rxjs';
import type { Bilingual } from '../data/signs';

/** English is the main language; Vietnamese is one press away. */
export type AppLanguage = 'en' | 'vi';

const STORAGE_KEY = 'icheritage_lang';

const withoutMarks = (text: string) =>
  text.normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/đ/g, 'd').replace(/Đ/g, 'D');

@Injectable({ providedIn: 'root' })
export class TranslationService {
  private readonly translate = inject(TranslateService);
  private readonly document = inject(DOCUMENT);
  private readonly language = signal<AppLanguage>('en');

  /** Changes only once the new language's texts are loaded, so views never show raw keys. */
  readonly currentLang = this.language.asReadonly();

  /** Runs before the first render. A failed download must not keep the app from starting. */
  init(): Promise<void> {
    return this.switchLanguage(this.savedLanguage()).catch(() => undefined);
  }

  async switchLanguage(lang: AppLanguage): Promise<void> {
    await firstValueFrom(this.translate.use(lang));
    this.language.set(lang);
    this.document.documentElement.lang = lang;
    try {
      localStorage.setItem(STORAGE_KEY, lang);
    } catch {
      // Storage can be blocked in private windows; the choice then lasts for this visit only.
    }
  }

  toggleLanguage(): Promise<void> {
    return this.switchLanguage(this.currentLang() === 'vi' ? 'en' : 'vi');
  }

  /** Translates a key and re-runs when the language changes. */
  text(key: string, params?: Record<string, unknown>): string {
    this.language();
    return this.translate.instant(key, params);
  }

  /** Picks the current language from a bilingual text. */
  pick(text: Bilingual): string {
    return text[this.language()];
  }

  /** A name that is stored once, in Vietnamese: a person, a newspaper, a decision. English does without the marks. */
  name(text: string): string {
    return this.language() === 'en' ? withoutMarks(text) : text;
  }

  /** "a, b và c" / "a, b or c" */
  list(items: string[], join: 'and' | 'or'): string {
    return new Intl.ListFormat(this.language(), { type: join === 'and' ? 'conjunction' : 'disjunction' }).format(items);
  }

  date(iso: string): string {
    const locale = this.language() === 'vi' ? 'vi-VN' : 'en-GB';
    const text = new Intl.DateTimeFormat(locale, { dateStyle: 'long', timeZone: 'UTC' }).format(new Date(iso));
    return text.replace(/ /g, '\u00a0'); // a date stays on one line
  }

  /** 0,75 in Vietnamese, 0.75 in English; always two decimals so columns line up. */
  number(value: number): string {
    return new Intl.NumberFormat(this.language(), { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value);
  }

  fileSize(bytes: number): string {
    const megabytes = bytes / 1024 / 1024;
    const [value, unit] = megabytes >= 1 ? [megabytes, 'MB'] : [bytes / 1024, 'KB'];
    return `${new Intl.NumberFormat(this.language(), { maximumFractionDigits: megabytes >= 1 ? 1 : 0 }).format(value)} ${unit}`;
  }

  private savedLanguage(): AppLanguage {
    try {
      return localStorage.getItem(STORAGE_KEY) === 'vi' ? 'vi' : 'en';
    } catch {
      return 'en';
    }
  }
}
