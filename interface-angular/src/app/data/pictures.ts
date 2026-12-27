import {
  CC_BY_SA_2,
  CC_BY_SA_4,
  type HeritageEntry,
  type Licence,
  PEXELS,
  PIXABAY,
  type Photo,
  heritageBySlug,
} from './heritage';
import type { Bilingual } from './signs';

/** A picture in the sizes made by scripts/pictures.py: public/images/<file>-<width>.webp. */
export interface Picture {
  file: string;
  /** Widths of the files, smallest first. */
  widths: number[];
  /** Height of the largest file. */
  height: number;
  /** What can be seen, for people who cannot see it. */
  alt: Bilingual;
  /** What it is a picture of, in a few words: the caption, and the entry in the list of photo credits. */
  subject: Bilingual;
  /** Missing for a picture made with AI. */
  photo?: Photo;
}

/** Width over height. */
export function ratioOf(picture: Picture): number {
  return picture.widths[picture.widths.length - 1] / picture.height;
}

/** The 4:3 picture of a record. */
export function recordPicture(entry: HeritageEntry): Picture {
  return {
    file: `heritage/${entry.slug}`,
    widths: entry.widths,
    height: Math.round((entry.widths[entry.widths.length - 1] * 3) / 4),
    alt: entry.object,
    subject: entry.object,
    photo: entry.photo,
  };
}

const CC_BY_2: Licence = { name: 'CC\u00a0BY\u00a02.0', url: 'https://creativecommons.org/licenses/by/2.0/' };
const CC_BY_3: Licence = { name: 'CC\u00a0BY\u00a03.0', url: 'https://creativecommons.org/licenses/by/3.0/' };
const CC_BY_4: Licence = { name: 'CC\u00a0BY\u00a04.0', url: 'https://creativecommons.org/licenses/by/4.0/' };
const CC_BY_SA_3: Licence = { name: 'CC\u00a0BY-SA\u00a03.0', url: 'https://creativecommons.org/licenses/by-sa/3.0/' };
const CC0: Licence = { name: 'CC0', url: 'https://creativecommons.org/publicdomain/zero/1.0/' };

/** The photograph of a record, used in another shape. */
const photoOf = (slug: string) => heritageBySlug(slug)!.photo!;

/** Every photograph besides the pictures of the records themselves. The footer lists them all with their credits. */
export const PICTURES = {
  // The photographs of five records, uncropped.
  caiRang: {
    file: 'photos/cai-rang',
    widths: [900, 1600, 2600],
    height: 1727,
    alt: {
      vi: 'Ghe hàng ở chợ nổi Cái Răng. Hai cây bẹo cao vượt lên nền trời, một cây treo khoai, một cây treo trái cây.',
      en: 'Trading boats at Cái Răng floating market. Two sample poles rise into the sky, one hung with root vegetables, one with fruit.',
    },
    subject: { vi: 'Chợ nổi Cái Răng', en: 'Cái Răng floating market' },
    photo: photoOf('cai-rang-floating-market'),
  },
  palanquin: {
    file: 'photos/palanquin',
    widths: [900, 1600, 2400],
    height: 1600,
    alt: {
      vi: 'Đoàn người mặc đồ lính vàng đỏ khiêng kiệu rước Ông, hai bên là tàn đỏ thêu rồng.',
      en: 'Bearers in yellow and red soldier costumes carry the palanquin between red canopies embroidered with dragons.',
    },
    subject: { vi: 'Kiệu rước Ông', en: 'The palanquin of Nghinh Ông' },
    photo: photoOf('nghinh-ong-festival'),
  },
  gongs: {
    file: 'photos/gongs',
    widths: [900, 1600, 2400],
    height: 1589,
    alt: {
      vi: 'Dàn nhạc ngũ âm bày trên bục đỏ. Phía trước là hai dàn cồng xếp vòng tròn, phía sau có trống nhỏ, hai trống lớn, đàn thuyền và đàn sắt.',
      en: 'A ngũ âm ensemble on a red platform. Two circles of gongs in front; behind them a small drum, two large drums, a boat-shaped xylophone and a metal-bar xylophone.',
    },
    subject: { vi: 'Dàn nhạc ngũ âm', en: 'Ngũ âm ensemble' },
    photo: photoOf('ngu-am-music'),
  },
  moonLute: {
    file: 'photos/moon-lute',
    widths: [900, 1600, 2400],
    height: 1600,
    alt: {
      vi: 'Hai nghệ nhân lớn tuổi mặc áo gấm dưới gốc cây, một người ôm đàn kìm.',
      en: 'Two elderly musicians in brocade robes under a tree, one of them holding a moon lute.',
    },
    subject: { vi: 'Đờn ca tài tử', en: 'Đờn ca tài tử' },
    photo: photoOf('don-ca-tai-tu-music'),
  },
  ngoRace: {
    file: 'photos/ngo-race',
    widths: [800, 1280],
    height: 853,
    alt: {
      vi: 'Hai ghe ngo đua sát nhau giữa làn nước tung trắng, trước bờ sông kín người xem.',
      en: 'Two ngo boats race side by side through white spray, before a river bank packed with spectators.',
    },
    subject: { vi: 'Đua ghe ngo', en: 'Ngo boat race' },
    photo: photoOf('ok-om-bok-festival'),
  },

  // Life on the river
  poleRoots: {
    file: 'photos/pole-roots',
    widths: [400, 760],
    height: 1140,
    alt: { vi: 'Hai củ khoai còn rễ buộc gần ngọn cây bẹo.', en: 'Two root vegetables tied near the top of a sample pole.' },
    subject: { vi: 'Cây bẹo treo khoai', en: 'Sample pole with root vegetables' },
    photo: photoOf('cai-rang-floating-market'),
  },
  poleFruit: {
    file: 'photos/pole-fruit',
    widths: [400, 760],
    height: 1140,
    alt: {
      vi: 'Hai xâu trái tròn, một xâu xanh và một xâu vàng, buộc trên cây bẹo.',
      en: 'Two strings of round fruit, one green and one yellow, tied to a sample pole.',
    },
    subject: { vi: 'Cây bẹo treo trái cây', en: 'Sample pole with fruit' },
    photo: photoOf('cai-rang-floating-market'),
  },
  polePumpkins: {
    file: 'photos/pole-pumpkins',
    widths: [400, 760],
    height: 1140,
    alt: {
      vi: 'Khoai lang, bí đỏ, cải bắp rồi thêm một trái bí đỏ, buộc nối nhau trên cây sào tre; bên dưới là hai người trên ghe.',
      en: 'Sweet potatoes, a pumpkin, a cabbage and another pumpkin tied one below the other to a bamboo pole, with two people on the boat below.',
    },
    subject: { vi: 'Cây bẹo treo bí đỏ', en: 'Sample pole with pumpkins' },
    photo: {
      author: 'Radek Kucharski',
      url: 'https://commons.wikimedia.org/wiki/File:Life_on_Mekong_river_(51746520045).jpg',
      licence: CC_BY_2,
    },
  },
  bananaBoat: {
    file: 'photos/banana-boat',
    widths: [640, 1200, 1800],
    height: 1200,
    alt: {
      vi: 'Ghe gỗ chất đầy chuối xanh dưới mái bạt nâu, mũi ghe sơn xanh, trắng, đỏ với con mắt đen.',
      en: 'A wooden boat piled with green bananas under a brown canopy, its bow painted blue, white and red with a black eye.',
    },
    subject: { vi: 'Ghe chuối', en: 'Banana boat' },
    photo: {
      taken: { vi: 'Cần Thơ', en: 'Cần Thơ' },
      author: 'Quang Nguyen Vinh',
      url: 'https://www.pexels.com/photo/banana-fruits-on-boat-2134272/',
      licence: PEXELS,
    },
  },
  marketFromAbove: {
    file: 'photos/market-from-above',
    widths: [640, 1200, 1800],
    height: 1201,
    alt: {
      vi: 'Nhìn từ trên cao: những chiếc ghe gỗ đậu sát nhau, chất đầy trái cây và rau củ trong thúng và bao, có người chèo, có người lựa hàng.',
      en: 'Seen from above: wooden boats side by side, loaded with baskets and bags of fruit and vegetables; one person rows, others sort their goods.',
    },
    subject: { vi: 'Ghe họp chợ, nhìn từ trên cao', en: 'Market boats from above' },
    photo: {
      taken: { vi: 'Cần Thơ', en: 'Cần Thơ' },
      author: 'Quang Nguyen Vinh',
      url: 'https://www.pexels.com/photo/people-on-boats-with-fruit-8280863/',
      licence: PEXELS,
    },
  },
  dawnMarket: {
    file: 'photos/dawn-market',
    widths: [1200, 2400],
    height: 1072,
    alt: {
      vi: 'Ghe đậu kín bến chợ nổi Long Xuyên dưới bầu trời hửng sáng.',
      en: 'Boats crowd the Long Xuyên floating market under a brightening sky.',
    },
    subject: { vi: 'Chợ nổi Long Xuyên', en: 'Long Xuyên floating market' },
    photo: {
      taken: { vi: 'An Giang, 2008', en: 'An Giang, 2008' },
      author: 'Bùi Thụy Đào Nguyên',
      url: 'https://commons.wikimedia.org/wiki/File:Ch%E1%BB%A3_n%E1%BB%95i_Long_Xuy%C3%AAn.jpg',
      licence: CC_BY_SA_3,
    },
  },

  // More pictures for the records
  palanquinBearers: {
    file: 'photos/palanquin-bearers',
    widths: [640, 1200, 1800],
    height: 1200,
    alt: {
      vi: 'Đoàn rước đi qua phố trong nắng: những người áo vàng khiêng kiệu bằng đòn chạm đầu rồng, một người áo xanh cầm cờ đi trước.',
      en: 'The procession in a sunlit street: bearers in yellow shoulder the palanquin on poles carved as dragon heads, led by a flag bearer in a dark blue robe.',
    },
    subject: { vi: 'Đoàn khiêng kiệu', en: 'The palanquin bearers' },
    photo: {
      taken: { vi: 'Phước Hải, Bà Rịa - Vũng Tàu, 2024', en: 'Phước Hải, Bà Rịa – Vũng Tàu, 2024' },
      author: 'Lucas Tran',
      url: 'https://www.pexels.com/photo/a-group-of-people-in-yellow-and-red-costumes-27666183/',
      licence: PEXELS,
    },
  },
  whaleSkeleton: {
    file: 'photos/whale-skeleton',
    widths: [640, 1200, 1800],
    height: 1200,
    alt: {
      vi: 'Bộ xương cá voi đặt trên bệ xanh dưới mái che đỏ, hai bên là cột quấn rồng vàng.',
      en: 'A whale skeleton on a blue plinth under a red canopy, between columns wound with golden dragons.',
    },
    subject: { vi: 'Bộ xương cá Ông ở lăng Ông Nam Hải, Hòn Đá Bạc', en: 'Whale skeleton at the Ông Nam Hải shrine, Hòn Đá Bạc' },
    photo: {
      taken: { vi: 'Cà Mau, 2014', en: 'Cà Mau, 2014' },
      author: 'Bùi Thụy Đào Nguyên',
      url: 'https://commons.wikimedia.org/wiki/File:B%E1%BB%99_x%C6%B0%C6%A1ng_c%C3%A1_voi.jpg',
      licence: CC_BY_SA_3,
    },
  },
  binhThuyHouse: {
    file: 'photos/binh-thuy-house',
    widths: [640, 1200, 1800],
    height: 1350,
    alt: {
      vi: 'Sân đình Bình Thủy với chậu kiểng và bia đá, phía sau là ngôi đình tường vàng, mái ngói.',
      en: 'The yard of the Bình Thủy communal house with potted trees and a stone tablet; behind it the house, yellow under a tiled roof.',
    },
    subject: { vi: 'Đình Bình Thủy', en: 'The Bình Thủy communal house' },
    // In the public domain, so there is no licence to link to.
    photo: {
      taken: { vi: 'Cần Thơ', en: 'Cần Thơ' },
      author: 'Bùi Thụy Đào Nguyên',
      url: 'https://commons.wikimedia.org/wiki/File:%C4%90%C3%ACnh_B%C3%ACnh_Th%E1%BB%A7y,_C%E1%BA%A7n_Th%C6%A1.jpg',
    },
  },
  operaLongXuyen: {
    file: 'photos/opera-long-xuyen',
    widths: [640, 1200, 1800],
    height: 1350,
    alt: {
      vi: 'Năm nghệ sĩ hát bội mặc giáp thêu, đội mão, đứng trên sân khấu màn nhung đỏ.',
      en: 'Five classical opera performers in embroidered armour and crowns on a stage hung with red velvet.',
    },
    subject: { vi: 'Hát bội ở lễ Kỳ Yên đình Mỹ Phước, Long Xuyên', en: 'Classical opera at the Kỳ Yên festival of Mỹ Phước, Long Xuyên' },
    photo: {
      taken: { vi: 'An Giang, 2014', en: 'An Giang, 2014' },
      author: 'Bùi Thụy Đào Nguyên',
      url: 'https://commons.wikimedia.org/wiki/File:Khai_tr%C3%A0ng_%C4%90%E1%BA%A1i_b%E1%BB%99i.jpg',
      licence: CC_BY_SA_3,
    },
  },
  ngoBoatBow: {
    file: 'photos/ngo-boat-bow',
    widths: [640, 1280],
    height: 853,
    alt: {
      vi: 'Mũi ghe ngo vẽ sọc nhiều màu và chữ Khmer lướt trên sông, đội chèo giơ cao mái dầm vàng.',
      en: 'The bow of a ngo boat, painted in bright stripes and Khmer letters, cuts through the river as the crew lift their yellow paddles.',
    },
    subject: { vi: 'Mũi ghe ngo', en: 'The bow of a ngo boat' },
    photo: {
      author: 'ThaiVanmc',
      url: 'https://pixabay.com/photos/boat-sailing-people-the-boat-7233132/',
      licence: PIXABAY,
    },
  },
  ngoBoatShelter: {
    file: 'photos/ngo-boat-shelter',
    widths: [640, 1200, 1800],
    height: 1350,
    alt: {
      vi: 'Chiếc ghe ngo dài nằm trong nhà che bằng gỗ, mũi ghe cong vút vẽ hoa văn đỏ vàng.',
      en: 'A long ngo boat under a timber shelter, its raised bow painted in red and gold.',
    },
    subject: { vi: 'Ghe ngo trong nhà ghe', en: 'A ngo boat in its shelter' },
    photo: {
      taken: { vi: '2008', en: '2008' },
      author: 'NamHyHoangPhong',
      url: 'https://commons.wikimedia.org/wiki/File:Ngo_junk_of_the_Khmer_people_(Tuk_ngo).jpg',
      licence: CC_BY_3,
    },
  },
  angkorajaboreyGate: {
    file: 'photos/angkorajaborey-gate',
    widths: [640, 1200, 1800],
    height: 1200,
    alt: {
      vi: 'Cổng chùa Âng màu vàng, chạm trổ và ghi chữ Khmer, giữa hàng cây cao.',
      en: 'The yellow gate of Âng pagoda, carved and lettered in Khmer, among tall trees.',
    },
    subject: { vi: 'Cổng chùa Âng (Angkorajaborey)', en: 'The gate of Âng pagoda (Angkorajaborey)' },
    photo: {
      taken: { vi: 'Trà Vinh', en: 'Trà Vinh' },
      author: 'DUYTRG TRUONG',
      url: 'https://www.pexels.com/photo/gate-leading-to-angkorajaborey-pagoda-25949827/',
      licence: PEXELS,
    },
  },
  somRong: {
    file: 'photos/som-rong',
    widths: [640, 1200, 1800],
    height: 1350,
    alt: {
      vi: 'Tượng Phật nằm màu xanh lam ở chùa Som Rong dưới trời hoàng hôn, phía sau là đồng ruộng.',
      en: 'The blue reclining Buddha of Som Rong pagoda under an evening sky, with fields behind it.',
    },
    subject: { vi: 'Chùa Som Rong', en: 'Som Rong pagoda' },
    photo: {
      taken: { vi: 'Sóc Trăng', en: 'Sóc Trăng' },
      author: 'Quang Nguyen Vinh',
      url: 'https://www.pexels.com/photo/aerial-photography-of-som-rong-pagoda-8281080/',
      licence: PEXELS,
    },
  },
  danNguyet: {
    file: 'photos/dan-nguyet',
    widths: [480, 960, 1500],
    height: 2250,
    alt: {
      vi: 'Cây đàn nguyệt cũ, thùng tròn, cần dài, đặt trước vách gỗ trong bảo tàng.',
      en: 'An old moon lute with a round body and a long neck, displayed against a wooden panel in the museum.',
    },
    subject: { vi: 'Đàn nguyệt, tức đàn kìm', en: 'Moon lute (đàn nguyệt or đàn kìm)' },
    photo: {
      taken: { vi: 'Bảo tàng Dân tộc học Việt Nam, Hà Nội, 2014', en: 'Vietnam Museum of Ethnology, Hà Nội, 2014' },
      author: 'Daderot',
      url: 'https://commons.wikimedia.org/wiki/File:Dan_nguyet_(two-stringed_lute)_-_Vietnam_Museum_of_Ethnology_-_Hanoi,_Vietnam_-_DSC02533.JPG',
      licence: CC0,
    },
  },
  danBau: {
    file: 'photos/dan-bau',
    widths: [640, 1200, 1800],
    height: 1013,
    alt: {
      vi: 'Cây đàn bầu cũ, thùng gỗ dài hình hộp, đặt dưới các cây đàn khác trong tủ trưng bày của bảo tàng.',
      en: 'An old one-string zither, a long wooden box, below other instruments in a museum display case.',
    },
    subject: { vi: 'Đàn bầu', en: 'One-string zither (đàn bầu)' },
    photo: {
      taken: { vi: 'Bảo tàng Dân tộc học Việt Nam, Hà Nội, 2014', en: 'Vietnam Museum of Ethnology, Hà Nội, 2014' },
      author: 'Daderot',
      url: 'https://commons.wikimedia.org/wiki/File:Dan_bau_(monochord)_-_Vietnam_Museum_of_Ethnology_-_Hanoi,_Vietnam_-_DSC02538.JPG',
      licence: CC0,
    },
  },

  // The university
  campus: {
    file: 'photos/ctu-campus',
    widths: [800, 1400, 2048],
    height: 1536,
    alt: {
      vi: 'Nhà điều hành Trường Đại học Cần Thơ, tòa nhà xám trắng nhiều tầng bên sân lát đá và cây xanh.',
      en: 'The main building of Can Tho University, tall and grey-white beside a paved square and trees.',
    },
    subject: { vi: 'Nhà điều hành Đại học Cần Thơ', en: 'The main building of Can Tho University' },
    photo: {
      taken: { vi: '2018', en: '2018' },
      author: 'Tran Anh Khoa',
      url: 'https://commons.wikimedia.org/wiki/File:Can_Tho_University_(40996003674).jpg',
      licence: CC_BY_SA_2,
    },
  },

  // Recoloured for the bands behind white text
  bandRiver: {
    file: 'photos/band-river',
    widths: [900, 1800, 2600],
    height: 1462,
    alt: { vi: 'Ghe chạy giữa làng ven sông, nhìn từ trên cao.', en: 'A boat passes between riverside houses, seen from above.' },
    subject: { vi: 'Làng ven sông', en: 'Riverside village' },
    photo: { author: 'maxed. RAW', url: 'https://www.pexels.com/photo/mekong-boat-27270914/', licence: PEXELS },
  },
  bandPagoda: {
    file: 'photos/band-pagoda',
    widths: [900, 1800, 2600],
    height: 1733,
    alt: { vi: 'Ao chùa soi bóng tháp giữa rừng cây cao.', en: 'A pagoda pond mirrors a small spire among tall trees.' },
    subject: { vi: 'Ao chùa Khmer', en: 'Khmer pagoda pond' },
    photo: {
      taken: { vi: 'Trà Vinh', en: 'Trà Vinh' },
      author: 'Nguyen Truong Khang',
      url: 'https://www.pexels.com/photo/serene-pagoda-reflection-in-tra-vinh-vietnam-37236559/',
      licence: PEXELS,
    },
  },
  bandLoneBoat: {
    file: 'photos/band-lone-boat',
    widths: [900, 1800, 2600],
    height: 1733,
    alt: { vi: 'Một người đội nón lá chèo ghe giữa dòng sông vắng.', en: 'One person in a conical hat rows across an empty river.' },
    subject: { vi: 'Người chèo ghe', en: 'A lone rower' },
    photo: {
      taken: { vi: 'Phong Điền, Cần Thơ, 2008', en: 'Phong Điền, Cần Thơ, 2008' },
      author: 'Vyacheslav Argenberg',
      url: 'https://commons.wikimedia.org/wiki/File:Vietnam,_Phong_Dien,_Mekong_Delta,_River.jpg',
      licence: CC_BY_4,
    },
  },
  bandBridge: {
    file: 'photos/band-bridge',
    widths: [900, 1800, 2600],
    height: 1733,
    alt: { vi: 'Cầu Cần Thơ in bóng lên bầu trời.', en: 'Cần Thơ bridge against the sky.' },
    subject: { vi: 'Cầu Cần Thơ', en: 'Cần Thơ bridge' },
    photo: {
      author: 'Văn Long Bùi',
      url: 'https://www.pexels.com/photo/silhouette-of-bridge-during-sunset-4318281/',
      licence: PEXELS,
    },
  },
} satisfies Record<string, Picture>;

/**
 * More pictures at the bottom of a record, by slug. A record without any simply has no such section. Two of them
 * fill a row, also a tall one next to a wide one.
 */
export const MORE_PICTURES: Record<string, Picture[]> = {
  'nghinh-ong-festival': [PICTURES.palanquinBearers, PICTURES.whaleSkeleton],
  'ky-yen-festival': [PICTURES.binhThuyHouse, PICTURES.operaLongXuyen],
  'ok-om-bok-festival': [PICTURES.ngoBoatBow, PICTURES.ngoBoatShelter],
  'khmer-new-year': [PICTURES.angkorajaboreyGate, PICTURES.somRong],
  'don-ca-tai-tu-music': [PICTURES.danNguyet, PICTURES.danBau],
  'cai-rang-floating-market': [PICTURES.bananaBoat, PICTURES.marketFromAbove],
};
