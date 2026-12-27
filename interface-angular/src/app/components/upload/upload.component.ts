import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  Injector,
  afterNextRender,
  computed,
  effect,
  inject,
  signal,
  viewChild,
} from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { recordPicture } from '../../data/pictures';
import { FestivalDetectionService } from '../../services/festival-detection.service';
import { LibraryService } from '../../services/library.service';
import { TranslationService } from '../../services/translation.service';
import { coloursOf } from '../../utils/colours';
import { scrollBehavior } from '../../utils/motion';
import { ACCEPTED_FILES, isVideo } from '../../utils/uploads';
import { IconComponent } from '../icon/icon.component';
import { PictureComponent } from '../picture/picture.component';

/** Shape of the empty mount, and of a picture until its real shape is known. */
const EMPTY_RATIO = 3 / 2;

/** The left page of the catalogue: choose a file, see it mounted, start or stop the recognition. */
@Component({
  selector: 'app-upload',
  standalone: true,
  imports: [TranslatePipe, IconComponent, PictureComponent],
  templateUrl: './upload.component.html',
  styleUrl: './upload.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class UploadComponent {
  readonly detection = inject(FestivalDetectionService);
  readonly i18n = inject(TranslationService);
  readonly library = inject(LibraryService);
  readonly accept = ACCEPTED_FILES;
  readonly scenes = this.library.glance.map((entry) => ({ slug: entry.slug, picture: recordPicture(entry) }));
  private readonly injector = inject(Injector);
  private readonly start = viewChild<ElementRef<HTMLButtonElement>>('start');

  readonly dragging = signal(false);
  readonly previewUrl = signal<string | null>(null);
  readonly ratio = signal(EMPTY_RATIO);
  /** The media has loaded and its shape is known. */
  readonly mounted = signal(false);
  /** Some formats the backend accepts, such as AVI, cannot be shown by browsers. */
  readonly previewFailed = signal(false);
  /** The colours of the chosen picture, for the page behind the mount. Null while there is no picture to see. */
  readonly colours = signal<string | null>(null);

  readonly isVideo = computed(() => {
    const file = this.detection.file();
    return file !== null && isVideo(file);
  });

  /** The question step shows its own problems next to its own form. */
  readonly problem = computed(() => (this.detection.phase() === 'question' ? null : this.detection.problem()));

  constructor() {
    effect(
      (onCleanup) => {
        const file = this.detection.file();
        this.mounted.set(false);
        this.previewFailed.set(false);
        this.ratio.set(EMPTY_RATIO);
        // From one photo to the next, the old colours stay until the new ones are there.
        if (!file || this.isVideo()) this.colours.set(null);
        const url = file ? URL.createObjectURL(file) : null;
        this.previewUrl.set(url);
        onCleanup(() => {
          if (url) URL.revokeObjectURL(url);
        });
      },
      { allowSignalWrites: true },
    );
  }

  onPick(input: HTMLInputElement): void {
    const file = input.files?.[0];
    if (file) this.choose(file);
    input.value = ''; // lets the same file be chosen again
  }

  onDrag(event: DragEvent): void {
    if (!event.dataTransfer?.types.includes('Files')) return;
    event.preventDefault();
    this.dragging.set(true);
  }

  onDragLeave(event: DragEvent): void {
    const area = event.currentTarget as HTMLElement;
    // Moving over a child also fires dragleave; only leaving the whole area counts.
    if (!area.contains(event.relatedTarget as Node | null)) this.dragging.set(false);
  }

  onDrop(event: DragEvent): void {
    event.preventDefault();
    this.dragging.set(false);
    const file = event.dataTransfer?.files[0];
    if (file) this.choose(file);
  }

  cancel(): void {
    this.detection.cancel();
    this.goToStart();
  }

  private choose(file: File): void {
    this.detection.chooseFile(file);
    this.goToStart();
  }

  /** The button just used is gone from the page, so focus moves on to the one that starts the recognition. */
  private goToStart(): void {
    afterNextRender(
      () => {
        const button = this.start()?.nativeElement;
        button?.focus({ preventScroll: true });
        button?.scrollIntoView({ block: 'nearest', behavior: scrollBehavior() });
      },
      { injector: this.injector },
    );
  }

  onMediaReady(width: number, height: number): void {
    if (width && height) this.ratio.set(width / height);
    this.mounted.set(true);
  }

  takeColours(media: HTMLImageElement | HTMLVideoElement): void {
    this.colours.set(coloursOf(media));
  }

  /** The pixels of a video can be read once its first picture is on the screen, which no media event tells. */
  onVideo(video: HTMLVideoElement): void {
    // Not in every browser yet; the page behind the mount stays plain there.
    video.requestVideoFrameCallback?.(() => {
      if (video.isConnected) this.takeColours(video);
    });
  }

  onNoPreview(): void {
    this.previewFailed.set(true);
    this.colours.set(null);
  }
}
