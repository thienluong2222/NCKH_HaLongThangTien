import { Injectable, inject, signal } from '@angular/core';
import { signFor } from '../data/signs';
import { FestivalDetectionService } from './festival-detection.service';

export type Reply = 'yes' | 'no' | 'unsure';

/**
 * The visitor's side of the clarification dialogue: one reply per sign, plus optional free text.
 * It turns them into the Vietnamese sentence the backend's language model reads.
 */
@Injectable({ providedIn: 'root' })
export class ChatService {
  private readonly detection = inject(FestivalDetectionService);

  /** Replies to the current question, by detector label. */
  readonly replies = signal<Record<string, Reply>>({});
  readonly note = signal('');

  reply(label: string, value: Reply): void {
    this.replies.update((replies) => ({ ...replies, [label]: value }));
  }

  /** Clears the form for the next question. */
  clear(): void {
    this.replies.set({});
    this.note.set('');
  }

  /** Sends the answer. Returns false when there is nothing to send yet. */
  send(): boolean {
    const answer = composeAnswer(this.replies(), this.note());
    if (answer) this.detection.answer(answer);
    return answer !== '';
  }
}

/**
 * "Có đèn nước. Không có ghe ngo." Names follow the backend's own wording so they can be matched.
 * Signs the visitor is unsure about are left out, which leaves their score untouched.
 */
export function composeAnswer(replies: Record<string, Reply>, note: string): string {
  const entries = Object.entries(replies);
  const sentences = entries
    .filter(([, reply]) => reply !== 'unsure')
    .map(([label, reply]) => {
      const sign = signFor(label);
      return `${reply === 'yes' ? 'Có' : 'Không có'} ${sign.asked ?? sign.name.vi}.`;
    });
  if (note.trim()) sentences.push(note.trim());
  if (!sentences.length && entries.length) return 'Tôi không rõ.';
  return sentences.join(' ');
}
