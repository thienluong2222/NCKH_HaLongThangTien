import { ChangeDetectionStrategy, Component, computed, effect, inject } from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { signFor } from '../../data/signs';
import { ChatService, Reply } from '../../services/chat.service';
import { FestivalDetectionService } from '../../services/festival-detection.service';
import { TranslationService } from '../../services/translation.service';
import { IconComponent } from '../icon/icon.component';

/** One clarification question: a reply per sign, optional free text, or straight to the result. */
@Component({
  selector: 'app-chat-box',
  standalone: true,
  imports: [TranslatePipe, IconComponent],
  templateUrl: './chat-box.component.html',
  styleUrl: './chat-box.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ChatBoxComponent {
  readonly detection = inject(FestivalDetectionService);
  readonly chat = inject(ChatService);
  readonly i18n = inject(TranslationService);
  readonly options: Reply[] = ['yes', 'no', 'unsure'];

  readonly signs = computed(() =>
    (this.detection.question()?.signs ?? []).map((label) => {
      const sign = signFor(label);
      return { label, name: this.i18n.pick(sign.name), hint: sign.hint && this.i18n.pick(sign.hint) };
    }),
  );

  constructor() {
    let answering: string | undefined;
    effect(
      () => {
        const question = this.detection.question();
        const id = question && `${question.requestId}/${question.turn}`;
        // A new question starts blank. A failed send keeps what was filled in.
        if (id && id !== answering) this.chat.clear();
        answering = id ?? undefined;
      },
      { allowSignalWrites: true },
    );
  }

  submit(event: Event): void {
    event.preventDefault();
    if (this.detection.sending()) return;
    if (!this.chat.send()) this.detection.problem.set('empty');
  }
}
