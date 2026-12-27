import type { Bilingual } from './signs';

/** Groups follow the categories of the national register. */
export type HeritageCategory = 'festival' | 'performance' | 'practice';

export interface Registration {
  /** Where the decision applies, when one name covers several places. */
  scope?: Bilingual;
  decision: string;
  /** ISO date of the decision. */
  date: string;
}

export interface HeritageSource {
  /** Which part of the record it supports; labels live under `entry.source.*`. */
  supports: 'register' | 'decision' | 'time' | 'place';
  url: string;
}

export interface Licence {
  name: string;
  url: string;
}

/** Who took a photograph, with the details its owner or licence asks us to show. */
export interface Photo {
  /** Where and when it was taken, as far as its source says. */
  taken?: Bilingual;
  author: string;
  /** The page it comes from. Missing for a photo the team got as a file. */
  url?: string;
  /**
   * For the team; the pages name only the author. Missing for a photo in the public domain, and for one whose owner keeps all rights. The second kind needs
   * written permission before the site is public.
   */
  licence?: Licence;
}

export interface HeritageEntry {
  slug: string;
  /** Exact name in backend/constraintsDB.py. The API sends this, spelling included. */
  backendKey: string;
  category: HeritageCategory;
  /** Non-breaking spaces keep the parts of a name on one line, whatever the width of the heading. */
  name: Bilingual;
  /** For tight places such as score rows. */
  shortName: Bilingual;
  summary: Bilingual;
  community?: Bilingual;
  place?: Bilingual;
  time?: Bilingual;
  registrations: Registration[];
  unesco?: Bilingual;
  /** What a reader must know before relying on the record. */
  note?: Bilingual;
  sources: HeritageSource[];
  /** What the picture shows, in a few words. */
  object: Bilingual;
  /** The picture's files, public/images/heritage/<slug>-<width>.webp, smallest first. scripts/pictures.py prints them. */
  widths: number[];
  /** Which part of the picture to keep where only an upright or square piece fits, as in CSS object-position. */
  focus?: string;
  /** Set for a real photograph. Without it, the caption says the picture was made with AI. */
  photo?: Photo & {
    /** What can be seen, for people who cannot see it. */
    alt: Bilingual;
  };
  /** Detector labels this entry's rules look for, from backend/constraintsDB.py. */
  signs: { required: string[]; supporting: string[] };
}

const REGISTER = 'https://dsvh.gov.vn/danh-muc-di-san-van-hoa-phi-vat-the-quoc-gia-1789';

export const CC_BY_SA_2: Licence = { name: 'CC\u00a0BY-SA\u00a02.0', url: 'https://creativecommons.org/licenses/by-sa/2.0/' };
export const CC_BY_SA_4: Licence = { name: 'CC\u00a0BY-SA\u00a04.0', url: 'https://creativecommons.org/licenses/by-sa/4.0/' };
export const PEXELS: Licence = { name: 'Pexels', url: 'https://www.pexels.com/license/' };
export const PIXABAY: Licence = { name: 'Pixabay', url: 'https://pixabay.com/service/license-summary/' };

// The collection. Everything on the site follows from this list: add a record here and it shows up on every page.
// Facts come from the team's checked table, DiSanVanHoa_Protege/20_di_san/20_di_san_verify.csv.
export const HERITAGE: HeritageEntry[] = [
  {
    slug: 'nghinh-ong-festival',
    backendKey: 'Nghinh Ông',
    category: 'festival',
    name: { vi: 'Lễ hội Nghinh\u00a0Ông', en: 'Nghinh Ong whale festival' },
    shortName: { vi: 'Nghinh Ông', en: 'Nghinh Ong' },
    summary: {
      vi: 'Lễ rước cá Ông (cá voi) của ngư dân ven biển, có kiệu, xe diễu hành, đội lính cổ trang và đoàn tàu treo cờ.',
      en: 'Coastal fishing communities carry the spirit of the whale in procession, with a palanquin, floats, costumed soldiers and flag-dressed boats.',
    },
    community: { vi: 'Ngư dân ven biển', en: 'Coastal fishing communities' },
    place: {
      vi: 'Nhiều nơi ven biển, trong đó có Trần\u00a0Đề (TP\u00a0Cần\u00a0Thơ) và Sông\u00a0Đốc (Cà\u00a0Mau)',
      en: 'Several coastal towns, among them Tran De (Can Tho) and Song Doc (Ca Mau)',
    },
    time: {
      vi: 'Trần\u00a0Đề: 21 đến 23 tháng\u00a03\u00a0âm\u00a0lịch. Sông\u00a0Đốc: 14 đến 16 tháng\u00a02\u00a0âm\u00a0lịch.',
      en: 'Tran De: 21–23 of the third lunar month. Song Doc: 14–16 of the second lunar month.',
    },
    registrations: [
      { scope: { vi: 'Trần\u00a0Đề', en: 'Tran De' }, decision: '446/QĐ-BVHTTDL', date: '2019-01-29' },
      { scope: { vi: 'Sông\u00a0Đốc', en: 'Song Doc' }, decision: '600/QĐ-BVHTTDL', date: '2021-02-03' },
      { scope: { vi: 'Bến Tre', en: 'Ben Tre' }, decision: '829/QĐ-BVHTTDL', date: '2016-03-10' },
      { scope: { vi: 'Cần Giờ', en: 'Can Gio' }, decision: '3084/QĐ-BVHTTDL', date: '2013-09-09' },
    ],
    note: {
      vi: 'Danh mục quốc gia có nhiều mục cùng tên Nghinh Ông. Hệ thống nhận ra lễ hội, không phân biệt được địa phương.',
      en: 'The national register lists several festivals under this name. The system recognises the festival, not which town it belongs to.',
    },
    sources: [
      { supports: 'register', url: 'https://dsvh.gov.vn/le-hoi-nghinh-ong-3129' },
      { supports: 'register', url: 'https://dsvh.gov.vn/le-hoi-nghinh-ong-song-doc-3369' },
    ],
    object: { vi: 'Kiệu rước Ông', en: 'Ceremonial palanquin' },
    widths: [400, 800, 1600],
    photo: {
      taken: { vi: 'Phước Hải, Bà Rịa - Vũng Tàu, 2024', en: 'Phuoc Hai, Ba Ria – Vung Tau, 2024' },
      alt: {
        vi: 'Những người mặc áo vàng, đội khăn đỏ khiêng chiếc kiệu mái đỏ chạm trổ thếp vàng, hai bên là tàn đỏ thêu rồng.',
        en: 'Bearers in yellow tunics and red headscarves carry a red-roofed palanquin with gilded carving, between red canopies embroidered with dragons.',
      },
      author: 'Lucas Tran',
      url: 'https://www.pexels.com/photo/a-group-of-people-in-traditional-chinese-clothing-27666227/',
      licence: PEXELS,
    },
    signs: {
      required: ['kieu ruoc ong', 'trang phuc linh', 'xe dieu hanh ruoc ong', 'trang phuc bieu dien nghe thuat nhan gian', 'tau bien'],
      supporting: ['ban tho ong', 'trang phuc le hoi', 'ao dai truyen thong', 'lan su rong', 'cong lang ong', 'trong'],
    },
  },
  {
    slug: 'ky-yen-festival',
    backendKey: 'Lễ hội Kỳ Yên Đình Bình Thủy',
    category: 'festival',
    name: { vi: 'Lễ hội Kỳ\u00a0Yên đình\u00a0Bình\u00a0Thủy', en: 'Ky Yen festival at Binh Thuy' },
    shortName: { vi: 'Kỳ Yên', en: 'Ky Yen' },
    summary: {
      vi: 'Lễ cúng đình ở Bình Thủy, có rước sắc thần, thay khăn sắc, hát bội và múa lân.',
      en: 'The rites of the Binh Thuy communal house: a procession of the royal decree, a change of its cloth, classical opera and lion dances.',
    },
    place: { vi: 'Đình Bình\u00a0Thủy, phường Bình\u00a0Thủy, TP\u00a0Cần\u00a0Thơ', en: 'Binh Thuy communal house, Binh Thuy ward, Can Tho' },
    time: {
      vi: 'Thượng\u00a0điền: 12 đến 14 tháng\u00a04\u00a0âm\u00a0lịch. Hạ\u00a0điền: 14 tháng\u00a012\u00a0âm\u00a0lịch.',
      en: 'Thuong Dien rites: 12–14 of the fourth lunar month. Ha Dien rites: 14 of the twelfth lunar month.',
    },
    registrations: [{ decision: '266/QĐ-BVHTTDL', date: '2018-01-30' }],
    sources: [
      { supports: 'register', url: 'https://dsvh.gov.vn/le-hoi-ky-yen-dinh-binh-thuy-3141' },
      { supports: 'time', url: 'https://baocantho.com.vn/cong-bo-di-san-van-hoa-phi-vat-the-quoc-gia-doi-voi-le-hoi-ky-yen-dinh-binh-thuy-a102656.html' },
    ],
    object: { vi: 'Bên trong đình Bình Thủy', en: 'Inside the Binh Thuy communal house' },
    widths: [400, 800, 1600],
    photo: {
      taken: { vi: '2018', en: '2018' },
      alt: {
        vi: 'Cột gỗ sẫm khắc câu đối chữ Hán, bàn thờ phủ vải đỏ bày lư và chân đèn bằng đồng, phía trên là hoành phi và màn thêu.',
        en: 'Dark wooden columns carved with Chinese couplets and altars draped in red cloth, with a brass censer and candlesticks; a name board and embroidered hangings above.',
      },
      author: 'Bùi Thụy Đào Nguyên',
      url: 'https://commons.wikimedia.org/wiki/File:N%E1%BB%99i_th%E1%BA%A5t_%C4%91%C3%ACnh_B%C3%ACnh_Th%E1%BB%A7y.png',
      licence: CC_BY_SA_4,
    },
    signs: {
      required: [],
      supporting: ['mua lan', 'le phuc ky yen', 'le vat ky yen', 'ao dai', 'ban tho dinh binh thuy', 'nghe si hat boi'],
    },
  },
  {
    slug: 'ok-om-bok-festival',
    backendKey: 'Ooc Bom Bóc',
    category: 'festival',
    name: { vi: 'Lễ hội Ok\u00a0Om\u00a0Bok', en: 'Ok Om Bok moon festival' },
    shortName: { vi: 'Ok Om Bok', en: 'Ok Om Bok' },
    summary: {
      vi: 'Lễ cúng trăng của người Khmer: bàn thờ có cốm, khoai dưới cổng tre, đua ghe ngo, thả đèn nước và đèn trời.',
      en: 'The Khmer offering to the moon: young rice and yams under a bamboo arch, ngo boat races, floating and sky lanterns.',
    },
    community: { vi: 'Người Khmer', en: 'Khmer' },
    place: {
      vi: 'Trà\u00a0Vinh (nay thuộc tỉnh Vĩnh\u00a0Long): ao Bà\u00a0Om, sông Long\u00a0Bình',
      en: 'Tra Vinh, now part of Vinh Long province: Ba Om pond and the Long Binh river',
    },
    time: {
      vi: 'Ngày 14 và 15 tháng Ka-đâk lịch Khmer, thường vào khoảng 13 đến 16 tháng\u00a010\u00a0âm\u00a0lịch',
      en: 'Days 14 and 15 of the Khmer month Ka-dak, usually around 13–16 of the tenth lunar month',
    },
    registrations: [{ decision: '2684/QĐ-BVHTTDL', date: '2014-08-25' }],
    sources: [
      { supports: 'register', url: REGISTER },
      { supports: 'time', url: 'https://dangcongsan.org.vn/travinh/tin-tuc-hoat-dong/di-san-van-hoa-phi-vat-the-quoc-gia-o-tinh-tra-vinh.html' },
    ],
    object: { vi: 'Đua ghe ngo', en: 'Ngo boat race' },
    widths: [400, 800, 909],
    photo: {
      taken: { vi: 'Sóc Trăng', en: 'Soc Trang' },
      alt: {
        vi: 'Hai ghe ngo đua sát nhau giữa làn nước tung trắng, đội áo vàng và đội áo cam ra sức chèo trước bờ sông kín người xem.',
        en: 'Two ngo boats race side by side through white spray, one crew in yellow and one in orange, before a river bank packed with spectators.',
      },
      author: 'ThaiVanmc',
      url: 'https://pixabay.com/photos/boat-the-boat-khmer-festival-7173100/',
      licence: PIXABAY,
    },
    signs: {
      required: ['ok om bok', 'ghe ngo', 'den nuoc', 'den hoa dang', 'den hoa dang dang thung'],
      supporting: ['com', 'khoai', 'cau con ong', 'cong tre', 'den troi', 'trong chhay-dam', 'nguoi mua', 'chay', 'coi'],
    },
  },
  {
    slug: 'khmer-new-year',
    backendKey: 'Tết Choi Chnam Thmay',
    category: 'festival',
    name: { vi: 'Tết Chôl\u00a0Chnăm\u00a0Thmây', en: 'Chol Chnam Thmay, the Khmer New Year' },
    shortName: { vi: 'Chôl Chnăm Thmây', en: 'Chol Chnam Thmay' },
    summary: {
      vi: 'Tết mừng năm mới của người Khmer: đắp núi cát, tắm Phật bằng nước thơm, té nước và múa chằn quanh chùa.',
      en: 'The Khmer New Year: sand mounds, bathing the Buddha in scented water, water splashing and masked chan dances around the pagoda.',
    },
    community: { vi: 'Người Khmer', en: 'Khmer' },
    place: { vi: 'Chùa Khmer và các gia đình trong vùng', en: 'Khmer pagodas and homes across the region' },
    time: { vi: 'Ba ngày giữa tháng\u00a04 dương lịch', en: 'Three days in mid-April' },
    registrations: [],
    note: {
      vi: 'Danh mục quốc gia chỉ có mục Tết Chôl Chnăm Thmây của Tây Ninh (2185/QĐ-BVHTTDL, 27/6/2025, theo nguồn thứ cấp). Nhóm chưa tìm thấy mục riêng cho Đồng bằng sông Cửu Long.',
      en: 'The national register lists this New Year only for Tay Ninh (2185/QD-BVHTTDL, 27 June 2025, from a secondary source). The team has not found an entry for the Mekong Delta.',
    },
    sources: [
      { supports: 'time', url: 'https://vietnamnet.vn/nhung-nghi-le-chinh-cua-tet-chol-chnam-thmay-2391081.html' },
      { supports: 'register', url: 'https://hoinguoicaotuoitayninh.vn/tet-chol-chnam-thmay-di-san-khmer-giua-long-tay-ninh/' },
    ],
    object: { vi: 'Lễ tắm Phật', en: 'Bathing the Buddha' },
    widths: [400, 720],
    focus: '45% 50%',
    photo: {
      taken: { vi: 'Kế Sách, Sóc Trăng, 2017', en: 'Ke Sach, Soc Trang, 2017' },
      alt: {
        vi: 'Đám đông trong sân chùa vây quanh các tượng Phật dưới ba chiếc lọng vàng, nhiều người giơ ấm nước để tắm tượng.',
        en: 'In a pagoda yard, a crowd gathers around Buddha statues under three golden parasols, raising kettles of water to bathe them.',
      },
      author: 'Tribaochi',
      url: 'https://commons.wikimedia.org/wiki/File:L%E1%BB%85_T%E1%BA%AFm_Ph%E1%BA%ADt.jpg',
      licence: CC_BY_SA_4,
    },
    signs: {
      required: ['nui cat', 'choi chnam thmay', 'than 3 mat', 'du ruoc doan', 'nguoi mua chan', 'banh gung', 'banh num kha mos'],
      supporting: ['tuong phat', 'co phat dan', 'chua', 'nuoc thom', 'nguoi tham gia te nuoc', 'nha su', 'nguoi mua', 'trong chhay-dam'],
    },
  },
  {
    slug: 'thac-con-festival',
    backendKey: 'Lễ hội thác côn',
    category: 'festival',
    name: { vi: 'Lễ hội Thác\u00a0Côn', en: 'Thac Con festival' },
    shortName: { vi: 'Thác Côn', en: 'Thac Con' },
    summary: {
      vi: 'Lễ hội Khmer với lễ vật đặc trưng là bình bông dừa: quả dừa tươi vạt miệng, cắm lá trầu và hoa.',
      en: 'A Khmer festival known for its coconut flower vases: fresh coconuts trimmed open and filled with betel leaves and flowers.',
    },
    community: { vi: 'Người Khmer', en: 'Khmer' },
    registrations: [],
    note: {
      vi: 'Bộ dữ liệu của nhóm chưa có hồ sơ về địa điểm, thời gian và quyết định ghi danh của lễ hội này.',
      en: 'The team’s dataset does not yet hold this festival’s place, dates or registration.',
    },
    sources: [],
    object: { vi: 'Bình bông dừa', en: 'Coconut flower vases' },
    widths: [400, 800, 908],
    focus: '8% 50%',
    photo: {
      taken: { vi: 'Sóc Trăng', en: 'Soc Trang' },
      alt: {
        vi: 'Một cụ bà áo trắng, khăn trắng vắt vai, chắp tay cầm nhang trước hàng bình bông dừa cắm lá trầu, hoa và giấy cắt đỏ, xanh.',
        en: 'An elderly woman in a white blouse, a white scarf over her shoulder, holds incense sticks before a row of coconut vases filled with betel leaves, flowers and red and green paper shapes.',
      },
      author: 'Báo Sài\u00a0Gòn Giải\u00a0Phóng',
      url: 'https://www.sggp.org.vn/le-hoi-thak-con-duoc-cong-nhan-la-di-san-van-hoa-phi-vat-the-quoc-gia-post800747.html',
    },
    signs: { required: ['binh bong dua'], supporting: ['bong dua', 'trai dua'] },
  },
  {
    slug: 'du-ke-theatre',
    backendKey: 'Sân Khấu Dù Kê',
    category: 'performance',
    name: { vi: 'Nghệ\u00a0thuật sân\u00a0khấu Dù\u00a0Kê', en: 'Du Ke theatre' },
    shortName: { vi: 'Dù Kê', en: 'Du Ke' },
    summary: {
      vi: 'Kịch hát của người Khmer. Nghệ sĩ vào vai vua, tiên, quỷ, mặc áo giáp đính cườm, diễn trước phông cung điện, rừng hay hang động.',
      en: 'Khmer sung theatre. Actors play kings, fairies and demons in beaded armour, in front of painted palaces, forests or caves.',
    },
    community: { vi: 'Người Khmer', en: 'Khmer' },
    place: { vi: 'Sóc\u00a0Trăng (nay thuộc TP\u00a0Cần\u00a0Thơ): phum sóc, chùa Khmer', en: 'Soc Trang, now part of Can Tho: Khmer villages and pagodas' },
    time: { vi: 'Không có ngày cố định, diễn trong các lễ hội Khmer', en: 'No fixed dates; staged during Khmer festivals' },
    registrations: [{ decision: '2684/QĐ-BVHTTDL', date: '2014-08-25' }],
    sources: [
      { supports: 'register', url: REGISTER },
      { supports: 'place', url: 'https://dulichbinhminh.com/nghe-thuat-du-ke-khmer-soc-trang-di-san-san-khau-quoc-gia' },
    ],
    object: { vi: 'Cảnh trong vở Nàng\u00a0Xê\u00a0Đa', en: 'Scene from the play Nang\u00a0Xe\u00a0Da' },
    widths: [400, 800, 1600],
    focus: '56% 50%',
    photo: {
      alt: {
        vi: 'Ba nghệ sĩ mặc trang phục đính hạt diễn trước phông vẽ thác nước và rừng: người đội mũ miện đỏ ngồi chống binh khí, cô gái bưng rổ ở giữa, người mặc áo nhung xanh đội mũ miện đứng phía sau.',
        en: 'Three actors in beaded costumes before a painted waterfall and forest: one in a red crown sits with both hands on weapons, a young woman carries a basket, and one in a crown and blue velvet stands behind.',
      },
      author: 'Thúy\u00a0An',
      url: 'https://ct.qdnd.vn/van-hoc-nghe-thuat/nghe-thuat-du-ke-ai-dien-ai-xem-522310',
    },
    signs: {
      required: ['nguoi bieu dien', 'trang diem mat quy', 'long may ke dam', 'moi do'],
      supporting: [
        'canh cung dien', 'canh thien nhien trong rung', 'canh hang dong', 'canh bien', 'giap nguc dinh hat', 'tay ao dinh hat',
        'giap than duoi', 'that lung ban to', 'dau doi khan dong', 'vay sampot', 'ao ren dinh hat', 'do vai bong', 'ao khoac vai',
        'toc bui cao', 'deo vong tay', 'deo vong co', 'cam vu khi', 'rau dai',
      ],
    },
  },
  {
    slug: 'don-ca-tai-tu-music',
    backendKey: 'Đờn ca tài tử',
    category: 'performance',
    name: { vi: 'Đờn\u00a0ca tài\u00a0tử Nam\u00a0Bộ', en: 'Don ca tai tu music' },
    shortName: { vi: 'Đờn ca tài tử', en: 'Don ca tai tu' },
    summary: {
      vi: 'Lối đờn và ca của người Nam Bộ, chơi bằng đàn kìm, đàn tranh, đàn cò, đàn tỳ bà, sáo và guitar phím lõm.',
      en: 'The chamber music of southern Vietnam, played on moon lute, zither, fiddle, pear-shaped lute, flute and scalloped-fret guitar.',
    },
    community: { vi: 'Người Nam Bộ', en: 'People of southern Vietnam' },
    place: { vi: 'Nhiều tỉnh, thành Nam\u00a0Bộ', en: 'Many provinces of southern Vietnam' },
    time: { vi: 'Không có ngày cố định; chơi trong lễ hội, đám giỗ và dịp vui', en: 'No fixed dates; played at festivals, memorial days and celebrations' },
    registrations: [{ decision: '5079/QĐ-BVHTTDL', date: '2012-12-27' }],
    unesco: { vi: 'Danh sách đại diện, 5/12/2013', en: 'Representative List, 5 December 2013' },
    sources: [
      { supports: 'register', url: REGISTER },
      { supports: 'decision', url: 'https://www.vietnamplus.vn/15-di-san-van-hoa-phi-vat-the-cua-viet-nam-duoc-unesco-ghi-danh-post835795.vnp' },
    ],
    object: { vi: 'Đàn kìm', en: 'Moon lute (dan kim)' },
    widths: [400, 800, 1600],
    photo: {
      taken: { vi: 'Bình Dương, 2017', en: 'Binh Duong, 2017' },
      alt: {
        vi: 'Hai người lớn tuổi mặc áo gấm giữa vườn cây; một người ngồi gảy đàn kìm, cây đàn có thùng tròn và cần dài.',
        en: 'Two older people in brocade robes among trees; one sits playing a dan kim, a lute with a round body and a long neck.',
      },
      author: 'Vy Van Bui',
      url: 'https://www.pexels.com/photo/elderly-vietnamese-playing-traditional-dan-nguy-t-36176331/',
      licence: PEXELS,
    },
    signs: { required: ['dan kim', 'dan tranh', 'dan ty ba', 'dan guitar', 'dan bau', 'dan tam', 'sao'], supporting: [] },
  },
  {
    slug: 'ngu-am-music',
    backendKey: 'Nhạc Ngũ Âm người Khmer',
    category: 'performance',
    name: { vi: 'Nhạc ngũ\u00a0âm Khmer', en: 'Khmer ngu am ensemble' },
    shortName: { vi: 'Nhạc ngũ âm', en: 'Ngu am music' },
    summary: {
      vi: 'Dàn nhạc chùa của người Khmer, tên gọi chỉ năm chất liệu tạo ra âm thanh: đồng, sắt, gỗ, da và hơi.',
      en: 'The Khmer pagoda orchestra, named after the five materials that make its sound: bronze, iron, wood, skin and breath.',
    },
    community: { vi: 'Người Khmer', en: 'Khmer' },
    place: { vi: 'Sóc\u00a0Trăng (nay thuộc TP\u00a0Cần\u00a0Thơ), ở các chùa Khmer', en: 'Khmer pagodas in Soc Trang, now part of Can Tho' },
    time: { vi: 'Không có ngày cố định', en: 'No fixed dates' },
    registrations: [{ decision: '4602/QĐ-BVHTTDL', date: '2019-12-20' }],
    note: {
      vi: 'Số quyết định lấy từ nguồn thứ cấp, chưa đối chiếu được với danh mục gốc.',
      en: 'The decision number comes from a secondary source and has not been checked against the register itself.',
    },
    sources: [
      { supports: 'register', url: 'https://baosoctrang.org.vn/van-hoa-the-thao/202311/gin-giu-phat-huy-gia-tri-di-san-van-hoa-phi-vat-the-a1a18e2/' },
      { supports: 'decision', url: 'https://dulichbinhminh.com/nhac-ngu-am-khmer-soc-trang-dan-pinn-peat-nam-thanh-phan' },
    ],
    object: { vi: 'Dàn nhạc ngũ âm', en: 'Ngu am ensemble' },
    widths: [400, 800, 1600],
    photo: {
      taken: { vi: 'Bảo tàng Văn hóa dân tộc Khmer Trà Vinh, 2015', en: 'Museum of Khmer Culture, Tra Vinh, 2015' },
      alt: {
        vi: 'Dàn nhạc trưng bày trên bục đỏ: hai vòng cồng ở phía trước, đàn thuyền và ba chiếc trống ở phía sau.',
        en: 'An ensemble displayed on a red platform: two circles of gongs in front, a boat-shaped xylophone and three drums behind.',
      },
      author: 'Tonbi ko',
      url: 'https://commons.wikimedia.org/wiki/File:Khmer_style_gong.JPG',
      licence: CC_BY_SA_4,
    },
    signs: {
      required: ['dan thuyen ro niet ek', 'dan cong coung-tuoch coung-thom'],
      supporting: ['dan sat ro-niet-dek', 'trong lon sakho-thom', 'trong nho kha-so-sompho', 'ken srolay pin-piet', 'trang phuc khmer'],
    },
  },
  {
    slug: 'cai-rang-floating-market',
    backendKey: 'Chợ nổi Cái Răng',
    category: 'practice',
    name: { vi: 'Văn\u00a0hóa chợ\u00a0nổi Cái\u00a0Răng', en: 'Cai Rang floating market' },
    shortName: { vi: 'Chợ nổi Cái Răng', en: 'Cai Rang market' },
    summary: {
      vi: 'Chợ họp trên sông Cần Thơ. Mỗi ghe treo hàng mẫu lên cây bẹo để người mua nhìn thấy từ xa.',
      en: 'A market held on the Can Tho river. Each boat hangs samples from a tall pole so buyers can see from afar what it sells.',
    },
    community: { vi: 'Cư dân và thương hồ trên sông', en: 'River residents and boat traders' },
    place: { vi: 'Sông\u00a0Cần\u00a0Thơ, phường Cái\u00a0Răng, TP\u00a0Cần\u00a0Thơ', en: 'Can Tho river, Cai Rang ward, Can Tho' },
    time: { vi: 'Họp hằng ngày, đẹp nhất khoảng 5 đến 7 giờ sáng', en: 'Every day, at its best around 5 to 7 in the morning' },
    registrations: [{ decision: '829/QĐ-BVHTTDL', date: '2016-03-10' }],
    note: {
      vi: 'Loại hình lấy từ nguồn thứ cấp, chưa đối chiếu với danh mục gốc.',
      en: 'The category comes from a secondary source and has not been checked against the register itself.',
    },
    sources: [
      { supports: 'decision', url: 'https://baotangtpcantho.cantho.gov.vn/article/di-san-van-hoa-cho-noi-cai-rang/1073.htm' },
      { supports: 'time', url: 'https://www.vietnamplus.vn/trai-nghiem-don-binh-minh-tren-cho-noi-cai-rang-post1124448.vnp' },
    ],
    object: { vi: 'Cây bẹo', en: 'Sample pole (cay beo)' },
    widths: [400, 800, 1600],
    photo: {
      taken: { vi: 'chợ nổi Cái Răng, 2013', en: 'Cai Rang floating market, 2013' },
      alt: {
        vi: 'Ghe chở bắp cải và hành tím đậu sát nhau; hai cây bẹo bằng tre dựng cao, treo củ và trái cây làm mẫu.',
        en: 'Boats loaded with cabbages and red onions moored side by side; two tall bamboo poles hold up root vegetables and fruit as samples.',
      },
      author: 'Jean-Marc Astesana',
      url: 'https://commons.wikimedia.org/wiki/File:Cai_Rang_floating_market_(15724707578).jpg',
      licence: CC_BY_SA_2,
    },
    signs: { required: ['cay beo', 'thuyen'], supporting: [] },
  },
];

export function heritageBySlug(slug: string): HeritageEntry | undefined {
  return HERITAGE.find((entry) => entry.slug === slug);
}

export function heritageByKey(backendKey: string): HeritageEntry | undefined {
  return HERITAGE.find((entry) => entry.backendKey === backendKey);
}

/** Name of a tradition the API mentions; falls back to the API's own wording. */
export function nameForKey(backendKey: string): Bilingual {
  return heritageByKey(backendKey)?.name ?? { vi: backendKey, en: backendKey };
}
