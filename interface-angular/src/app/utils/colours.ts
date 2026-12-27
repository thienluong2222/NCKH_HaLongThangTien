/**
 * The colours of a picture the visitor chose: a tiny, soft copy that a page can stretch behind it. Made in the
 * browser; the file goes nowhere for this. Null if the browser does not hand out the pixels.
 */
export function coloursOf(media: HTMLImageElement | HTMLVideoElement): string | null {
  const small = drawn(media, 64);
  const few = small && drawn(small, 8); // one colour for each part of the picture
  const soft = few && drawn(few, 64, 'saturate(1.9)'); // and even transitions; mixing has turned the colours grey
  return soft ? soft.toDataURL('image/jpeg', 0.9) : null;
}

function drawn(source: CanvasImageSource, side: number, filter = 'none'): HTMLCanvasElement | null {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = side;
  const pen = canvas.getContext('2d');
  if (!pen) return null;
  pen.fillStyle = '#fff'; // behind the transparent parts of a PNG
  pen.fillRect(0, 0, side, side);
  pen.imageSmoothingQuality = 'high';
  pen.filter = filter; // not in every browser yet; the colours are a little paler there
  pen.drawImage(source, 0, 0, side, side);
  return canvas;
}
