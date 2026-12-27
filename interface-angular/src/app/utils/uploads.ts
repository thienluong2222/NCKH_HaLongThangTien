import { HttpErrorResponse } from '@angular/common/http';

/** Formats and size limit from backend/config.py. */
export const IMAGE_EXTENSIONS = ['jpg', 'jpeg', 'png', 'gif', 'bmp'];
export const VIDEO_EXTENSIONS = ['mp4', 'mov', 'avi', 'mkv', 'webm'];
const MAX_BYTES = 500 * 1024 * 1024;

/** For the file picker: extensions for computers, MIME types so that phones offer the camera and the gallery. */
export const ACCEPTED_FILES = [
  ...[...IMAGE_EXTENSIONS, ...VIDEO_EXTENSIONS].map((ext) => `.${ext}`),
  ...['image/jpeg', 'image/png', 'image/gif', 'image/bmp'],
  ...['video/mp4', 'video/quicktime', 'video/x-msvideo', 'video/x-matroska', 'video/webm'],
].join(',');

/** Each reason has a message under `problem.*` in the translation files. */
export type Problem =
  | 'format'
  | 'size'
  | 'offline'
  | 'unavailable'
  | 'timeout'
  | 'processing'
  | 'session'
  | 'answer'
  | 'empty';

export function extensionOf(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot < 0 ? '' : name.slice(dot + 1).toLowerCase();
}

export function isVideo(file: File): boolean {
  return VIDEO_EXTENSIONS.includes(extensionOf(file.name));
}

/** The backend judges by file extension, so this does too. */
export function checkFile(file: File): Problem | null {
  const extension = extensionOf(file.name);
  if (!IMAGE_EXTENSIONS.includes(extension) && !VIDEO_EXTENSIONS.includes(extension)) return 'format';
  return file.size > MAX_BYTES ? 'size' : null;
}

export function problemFrom(error: unknown, otherwise: 'processing' | 'answer'): Problem {
  if (!(error instanceof HttpErrorResponse)) return otherwise;
  if (error.status === 0) return 'offline';
  if (error.status === 413) return 'size';
  if (error.status === 504) return 'timeout'; // nginx waits five minutes for the backend
  switch (error.error?.code) {
    case 'INVALID_FORMAT':
      return 'format';
    case 'INVALID_REQUEST_ID':
      return 'session';
    case 'SERVICE_NOT_INITIALIZED':
      return 'unavailable';
  }
  // 502 and 503 come from the proxy when the recognition server is down or restarting.
  return error.status >= 502 ? 'unavailable' : otherwise;
}
