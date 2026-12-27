import { PICTURES, type Picture } from './pictures';
import type { Bilingual } from './signs';

/** Where something was found, in percent of the picture's width and height. */
export interface Area {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** One picture of the opening: the sign that gives a tradition away, and the sentence that says so. */
export interface Scene {
  picture: Picture;
  sign: Bilingual;
  /** The headline around the sign: a line before it and two after it. */
  lines: Record<'vi' | 'en', [before: string, after: string, name: string]>;
  /** The sign itself first, then what else was found. */
  areas: (Area & { name: Bilingual })[];
}

const POLE: Bilingual = { vi: 'cây bẹo', en: 'sample pole' };
const PALANQUIN: Bilingual = { vi: 'kiệu rước Ông', en: 'palanquin' };
const SOLDIER: Bilingual = { vi: 'trang phục lính', en: 'soldier costume' };
const GONGS: Bilingual = { vi: 'dàn cồng', en: 'gong circles' };
const GONG_CIRCLE: Bilingual = { vi: 'dàn cồng', en: 'gong circle' };
const SMALL_DRUM: Bilingual = { vi: 'trống nhỏ', en: 'small drum' };

// The areas below are what the team's newest detector (origin/master, February 2026) finds in these very files.
export const SCENES: Scene[] = [
  {
    picture: PICTURES.caiRang,
    sign: POLE,
    lines: { vi: ['Thấy', 'biết chợ nổi', 'Cái Răng.'], en: ['See the', 'know it’s', 'Cai Rang floating market.'] },
    areas: [
      { x: 53.72, y: 8.45, w: 11.11, h: 47.84, name: POLE },
      { x: 76.96, y: 0.4, w: 4.81, h: 57.13, name: POLE },
    ],
  },
  {
    picture: PICTURES.palanquin,
    sign: PALANQUIN,
    lines: { vi: ['Thấy', 'biết lễ hội', 'Nghinh Ông.'], en: ['See the', 'know it’s', 'Nghinh Ong festival.'] },
    areas: [
      { x: 22.61, y: 20.38, w: 37.04, h: 78.45, name: PALANQUIN },
      { x: 1.42, y: 45, w: 20.03, h: 50.31, name: SOLDIER },
      { x: 80.77, y: 45.7, w: 17.14, h: 54.3, name: SOLDIER },
    ],
  },
  {
    picture: PICTURES.gongs,
    sign: GONGS,
    lines: { vi: ['Thấy', 'biết nhạc', 'ngũ âm.'], en: ['See the', 'know it’s', 'Ngu am music.'] },
    areas: [
      { x: 21.52, y: 41.72, w: 51.94, h: 48.68, name: GONG_CIRCLE },
      { x: 13.72, y: 26.85, w: 32.5, h: 23.72, name: GONG_CIRCLE },
      { x: 46.51, y: 16.53, w: 11.55, h: 17.77, name: SMALL_DRUM },
    ],
  },
];

/** Sample poles at a floating market, and what each boat sells. */
export const POLES: { picture: Picture; goods: Bilingual }[] = [
  { picture: PICTURES.poleRoots, goods: { vi: 'Ghe này bán khoai.', en: 'This boat sells root vegetables.' } },
  { picture: PICTURES.poleFruit, goods: { vi: 'Ghe này bán trái\u00a0cây.', en: 'This boat sells fruit.' } },
  {
    picture: PICTURES.polePumpkins,
    goods: { vi: 'Ghe này bán khoai lang, bí đỏ và cải\u00a0bắp.', en: 'This boat sells sweet potatoes, pumpkins and cabbage.' },
  },
];

/**
 * How a picture is read, on the Nghinh Ông photograph. Labels, rules and weights are the backend's
 * (constraintsDB.py): found are a palanquin and soldier costumes, which meet two rules.
 * Two versions of the detector and several ways of saving the photo gave this same result.
 */
export const READING = {
  slug: 'nghinh-ong-festival',
  picture: PICTURES.palanquin,
  found: [
    { label: 'kieu ruoc ong', area: { x: 22.61, y: 20.38, w: 37.04, h: 78.45 } },
    { label: 'trang phuc linh', area: { x: 1.42, y: 45, w: 20.03, h: 50.31 } },
  ],
  rules: [
    { either: ['kieu ruoc ong', 'trang phuc linh'], weight: 1 },
    { either: ['trang phuc linh', 'ao dai truyen thong'], weight: 0.5 },
  ],
};

/**
 * A question, on the ngũ âm photograph. The detector finds the gongs and the small drum, which come to 1.3.
 * Each weight is what the backend adds when a visitor confirms that instrument. The areas of the options were
 * measured by hand: the detector does not find these three. "name" says where the name goes if there is no room above.
 */
export const QUESTION = {
  slug: 'ngu-am-music',
  picture: PICTURES.gongs,
  found: [
    { label: GONG_CIRCLE, area: { x: 13.72, y: 26.85, w: 32.5, h: 23.72 } },
    { label: GONG_CIRCLE, area: { x: 21.52, y: 41.72, w: 51.94, h: 48.68 }, end: true },
    { label: SMALL_DRUM, area: { x: 46.51, y: 16.53, w: 11.55, h: 17.77 } },
  ],
  start: 1.3,
  options: [
    { label: 'dan thuyen ro niet ek', weight: 1.2, area: { x: 26.6, y: 17.9, w: 22.4, h: 10.6 }, name: '' },
    { label: 'dan sat ro-niet-dek', weight: 0.9, area: { x: 78.8, y: 26, w: 18.4, h: 19.6 }, name: 'end' },
    { label: 'trong lon sakho-thom', weight: 0.8, area: { x: 54.2, y: 9.2, w: 24.6, h: 24.6 }, name: 'inside' },
  ],
};
