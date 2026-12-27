/** A text in both interface languages. */
export interface Bilingual {
  vi: string;
  en: string;
}

/** Something the detector can find: a costume, an instrument, an offering, a backdrop. */
export interface Sign {
  name: Bilingual;
  /** What to look for, for visitors who do not know the word. */
  hint?: Bilingual;
  /**
   * The name the backend uses for this sign when it reads a visitor's answer
   * (FEATURE_DISPLAY_NAMES in backend/constraintsDB.py). Set only where it differs from `name.vi`:
   * answers must use the backend's wording or they will not be matched.
   */
  asked?: string;
}

type SignRow = [label: string, vi: string, en: string, hintVi?: string, hintEn?: string, asked?: string];

// Labels are the detector's own, lowercased. Hints condense artifacts/merged_data.csv.
const ROWS: SignRow[] = [
  // Thác Côn
  ['binh bong dua', 'bình bông dừa', 'coconut flower vase', 'Quả dừa tươi vạt miệng, cắm lá trầu và hoa.', 'A trimmed fresh coconut filled with betel leaves and flowers.'],
  ['bong dua', 'bông dừa', 'flower arrangement', 'Phần hoa lá cắm trên quả dừa.', 'The flowers and leaves set on the coconut.'],
  ['trai dua', 'trái dừa', 'coconut', 'Quả dừa làm đế bình.', 'The coconut that serves as the vase.'],

  // Nghinh Ông
  ['trang phuc bieu dien nghe thuat nhan gian', 'trang phục biểu diễn dân gian', 'folk performance costumes', 'Trang phục để múa, hát trong lễ hội.', 'Worn for singing and dancing at the festival.', 'trang phục biểu diễn nghệ thuật dân gian'],
  ['xe dieu hanh ruoc ong', 'xe diễu hành rước Ông', 'procession float', 'Xe trang trí nhiều màu, thường chở tượng cá Ông.', 'A brightly decorated vehicle, often carrying a statue of the whale.', 'xe diễu hành rước ông'],
  ['kieu ruoc ong', 'kiệu rước Ông', 'ceremonial palanquin', 'Kiệu trang trí như bàn thờ Ông, do người mặc đồ lính khiêng.', 'Decorated like the whale altar and carried by people in soldier costume.', 'kiệu rước ông'],
  ['trang phuc linh', 'trang phục lính', 'soldier costumes', 'Trang phục lính xưa, thường cầm thương, đao hoặc cờ hội.', 'Old-style soldier dress, often with spears, sabres or festival flags.'],
  ['ao dai truyen thong', 'áo dài truyền thống', 'traditional áo dài', 'Áo dài người chủ lễ mặc khi cúng và khi rước Ông.', 'The long tunic worn by those leading the rites and the procession.'],
  ['ban tho ong', 'bàn thờ Ông', 'whale altar', 'Nơi thờ cá Ông (cá voi), có hương đèn, hoa quả, lễ vật.', 'The altar to the whale, with incense, lamps, fruit and offerings.', 'bàn thờ ông'],
  ['trang phuc le hoi', 'trang phục lễ hội', 'ceremonial festival dress', 'Trang phục của lễ Nghinh Ông, đầu đội mũ tế.', 'Worn with a ritual hat at the Nghinh Ông festival.'],
  ['tau bien', 'tàu biển', 'sea-going boats', 'Tàu đánh cá treo cờ hội hoặc băng rôn.', 'Fishing boats dressed with festival flags or banners.'],
  ['trong', 'trống', 'drum'],
  ['cong lang ong', 'cổng lăng Ông', 'whale temple gate', 'Cổng tam quan dẫn vào nơi thờ Ông.', 'The three-arched gate to the whale temple.', 'cổng lăng ông'],
  ['lan su rong', 'lân sư rồng', 'lion and dragon dancers', 'Đội múa lân, rồng biểu diễn trong những ngày lễ.', 'Troupes that perform throughout the festival.'],

  // Chợ nổi Cái Răng
  ['cay beo', 'cây bẹo', 'sample pole (cây bẹo)', 'Cột tre treo hàng mẫu để người mua nhìn thấy từ xa.', 'A bamboo pole hung with samples, so buyers can see from afar what a boat sells.'],
  ['thuyen', 'thuyền', 'boats', 'Ghe, xuồng, vỏ lãi hoặc thuyền du lịch trên sông.', 'Sampans, cargo boats or tour boats on the river.'],

  // Đờn ca tài tử
  ['dan kim', 'đàn kìm', 'moon lute (đàn kìm)', 'Đàn hai dây, còn gọi là đàn nguyệt.', 'A two-stringed lute, also called đàn nguyệt.'],
  ['dan guitar', 'guitar phím lõm', 'scalloped-fret guitar', 'Guitar sáu dây, phím khoét lõm.', 'A six-string guitar with scooped-out frets.', 'đàn guitar'],
  ['dan bau', 'đàn bầu', 'one-string zither (đàn bầu)', 'Đàn chỉ có một dây chính.', 'A zither with a single main string.'],
  ['dan ty ba', 'đàn tỳ bà', 'pear-shaped lute (đàn tỳ bà)', 'Đàn bốn dây, thân hình quả bầu.', 'A four-stringed lute with a gourd-shaped body.'],
  ['dan tam', 'đàn tam', 'three-string lute (đàn tam)', 'Giữ nền hòa âm cho người hát.', 'Holds the harmony under the singer.'],
  ['sao', 'sáo', 'bamboo flute', 'Sáo trúc bảy lỗ.', 'A bamboo flute with seven holes.'],
  ['dan tranh', 'đàn tranh', 'long zither (đàn tranh)', 'Đàn 17 đến 25 dây, gảy bằng móng.', 'A zither with 17 to 25 plucked strings.'],

  // Nhạc ngũ âm
  ['ken srolay pin-piet', 'kèn Srolay Pin Peat', 'reed pipe (srolay pin peat)', 'Nhạc cụ hơi, làm dịu âm sắc cả dàn nhạc.', 'The wind instrument that softens the whole ensemble.', 'kèn Srolay pin-piet'],
  ['dan sat ro-niet-dek', 'đàn sắt Rôneat Đek', 'metal-bar xylophone (rôneat đek)', 'Thanh đàn bằng sắt pha đồng, tiếng trong như chuông.', 'Bars of iron and copper alloy with a bell-like sound.', 'đàn sắt Ro-niet-dek'],
  ['dan cong coung-tuoch coung-thom', 'dàn cồng Coung Touch, Coung Thom', 'gong circles (coung touch, coung thom)', '16 chiếc cồng có núm, xếp thành hình bán nguyệt.', 'Sixteen knobbed gongs set in a half circle.', 'đàn cồng Coung-tuoch Coung-thom'],
  ['dan thuyen ro niet ek', 'đàn thuyền Rôneat Ek', 'boat-shaped xylophone (rôneat ek)', 'Đàn gỗ hình thuyền, giữ giai điệu chính.', 'A wooden xylophone shaped like a boat; it carries the melody.', 'đàn thuyền Ro niet ek'],
  ['trong lon sakho-thom', 'trống lớn Sakho Thom', 'large drums (sakho thom)', 'Trống lớn, thường đi một cặp: một trầm, một bổng.', 'Large drums, usually a pair: one low, one high.', 'trống lớn Sakho-thom'],
  ['trong nho kha-so-sompho', 'trống nhỏ Kha-so-sompho', 'small two-headed drum (sompho)', 'Trống hình ống, bịt da hai đầu.', 'A tube-shaped drum with skin at both ends.'],
  ['trang phuc khmer', 'trang phục Khmer', 'Khmer dress', 'Trang phục truyền thống nhạc công mặc khi biểu diễn.', 'Traditional dress worn by the musicians.'],

  // Kỳ Yên
  ['nghe si hat boi', 'nghệ sĩ hát bội', 'hát bội performers', 'Đào kép hát bội trong lễ Đại bội.', 'Costumed actors of classical Vietnamese opera.'],
  ['mua lan', 'múa lân', 'lion dance', 'Đội múa lân ở sân đình.', 'Performed in the courtyard of the communal house.'],
  ['ban tho dinh binh thuy', 'bàn thờ đình Bình Thủy', 'altar of the Bình Thủy house', undefined, undefined, 'bàn thờ Đình Bình Thủy'],
  ['ao dai', 'áo dài', 'áo dài', 'Áo dài của những người chủ trì lễ.', 'Long tunics worn by those leading the rites.'],
  ['le phuc ky yen', 'lễ phục Kỳ Yên', 'Kỳ Yên ceremonial robes', 'Áo lễ màu đỏ vàng, đi cùng mũ cao.', 'Red and gold robes worn with a tall hat.'],
  ['le vat ky yen', 'lễ vật Kỳ Yên', 'Kỳ Yên offerings', 'Lễ vật dâng Thần, trong đó có heo trắng.', 'Offerings to the deity, including a white pig.'],

  // Ok Om Bok
  ['ok om bok', 'tên lễ hội Ok Om Bok', 'the words “Ok Om Bok”', 'Tên lễ hội viết trên băng rôn hoặc sân khấu.', 'The festival’s name on a banner or stage.', 'Ok Bom Bóc'],
  ['ghe ngo', 'ghe ngo', 'ngo racing boat', 'Ghe dài, nhiều tay chèo, dùng để đua.', 'A long boat rowed by a large crew in the races.'],
  ['den hoa dang', 'đèn hoa đăng', 'floating lanterns', 'Đèn thả trên ao, hồ.', 'Lanterns set afloat on ponds and lakes.'],
  ['den nuoc', 'đèn nước', 'lantern floats', 'Bè đèn trang trí công phu, do các chùa làm.', 'Elaborate lit floats made by the pagodas.'],
  ['den hoa dang dang thung', 'đèn hoa đăng dạng thúng', 'basket lanterns', 'Đèn hoa đăng đặt trong thúng, thả đêm cúng trăng.', 'Floating lanterns in round baskets, set out on the night of the moon offering.'],
  ['com', 'cốm', 'flattened young rice', 'Lễ vật bày trên bàn thờ cúng trăng.', 'Laid on the altar for the moon.'],
  ['khoai', 'khoai', 'yams and tubers', 'Đĩa khoai trên bàn thờ cúng trăng.', 'Served on plates on the altar for the moon.'],
  ['cong tre', 'cổng tre', 'bamboo arch', 'Cổng tre trang trí của bàn thờ cúng trăng.', 'The decorated arch over the moon altar.'],
  ['cau con ong', 'cau con ong', 'strings of areca nut', 'Xâu cau treo trên cổng tre.', 'Hung from the bamboo arch.'],
  ['trong chhay-dam', 'trống Chhay-dăm', 'chhay-dăm drum', 'Trống dùng khi biểu diễn các điệu múa Khmer.', 'Played in Khmer dance performances.', 'trống Chhay-dam'],
  ['nguoi mua', 'người múa', 'dancers', 'Người múa các điệu múa Khmer.', 'People performing Khmer dances.'],
  ['chay', 'chày', 'pestle', 'Chày giã cốm.', 'Used to pound the young rice.'],
  ['coi', 'cối', 'mortar', 'Cối giã cốm.', 'Holds the young rice while it is pounded.'],
  ['den troi', 'đèn trời', 'sky lanterns', 'Đèn thả bay lên trời.', 'Released into the night sky.'],

  // Chôl Chnăm Thmây
  ['nui cat', 'núi cát', 'sand mounds', 'Núi cát đắp trong dịp Tết.', 'Built up as a New Year ritual.'],
  ['choi chnam thmay', 'tên Tết Chôl Chnăm Thmây', 'the words “Chôl Chnăm Thmây”', 'Tên Tết viết trên băng rôn hoặc sân khấu.', 'The New Year’s name on a banner or stage.', 'Chol Chnam Thmay'],
  ['nguoi mua chan', 'người múa chằn', 'chằn dancers', 'Đeo mặt nạ chằn, dẫn đầu đoàn đi quanh chùa.', 'Masked giants who lead the walk around the pagoda.'],
  ['tuong phat', 'tượng Phật', 'Buddha statue', 'Đặt ngoài trời hoặc trong chánh điện.', 'Placed outdoors or in the main hall.'],
  ['co phat dan', 'cờ Phật đản', 'Buddhist flags', 'Treo ở cổng và khu vực tổ chức.', 'Hung at the gate and around the grounds.'],
  ['chua', 'chùa', 'pagoda', 'Nơi diễn ra phần lớn lễ hội.', 'Where most of the celebration takes place.'],
  ['nuoc thom', 'nước thơm', 'scented water', 'Dùng trong lễ tắm Phật.', 'Used to bathe the Buddha statues.'],
  ['nguoi tham gia te nuoc', 'người té nước', 'people splashing water', 'Té nước để gột bỏ điều không may của năm cũ.', 'Splashing washes away the bad luck of the old year.', 'người tham gia té nước'],
  ['nha su', 'nhà sư', 'monks', 'Nhà sư chủ trì các nghi lễ.', 'Monks leading the rites.'],
  ['than 3 mat', 'tượng thần ba mặt', 'three-faced deity', 'Tượng đầu vị thần, đi cùng đoàn người đi cúng.', 'A sculpted head carried by the procession.', 'thần 3 mặt'],
  ['du ruoc doan', 'dù rước đoàn', 'procession parasol', 'Dù màu vàng ở đầu đoàn rước.', 'The yellow parasol at the head of the procession.'],
  ['banh gung', 'bánh gừng', 'bánh gừng (New Year cakes)', 'Bánh người Khmer thường làm vào dịp Tết.', 'Cakes Khmer families make for the New Year.'],
  ['banh num kha mos', 'bánh num kha-mos', 'num kha mos cakes', 'Bánh riêng của ngày Tết Khmer.', 'A cake particular to the Khmer New Year.', 'bánh num kha mos'],

  // Dù Kê
  ['nguoi bieu dien', 'người biểu diễn', 'performers', 'Nghệ sĩ vào vai vua, tiên, quỷ hoặc dân thường.', 'Actors playing kings, fairies, demons or commoners.'],
  ['canh thien nhien trong rung', 'phông cảnh rừng', 'forest backdrop', 'Phông vẽ cây cối, núi non.', 'Painted trees and mountains.', 'cảnh thiên nhiên trong rừng'],
  ['canh cung dien', 'phông cung điện', 'palace backdrop', 'Dành cho cảnh vua chúa, triều đình.', 'Used for scenes at the royal court.', 'cảnh cung điện'],
  ['canh hang dong', 'phông hang động', 'cave backdrop', 'Nền tối vẽ đá núi, dành cho cảnh thần bí.', 'Dark painted rock, used for scenes of mystery.', 'cảnh hang động'],
  ['canh bien', 'phông cảnh biển', 'sea backdrop', 'Nền xanh, có sóng hoặc thuyền.', 'A blue ground with waves or boats.', 'cảnh biển'],
  ['giap nguc dinh hat', 'giáp ngực đính hạt', 'beaded breastplate', 'Tấm giáp cứng trước ngực, đính cườm và kim sa nhiều màu.', 'A stiff chest piece covered in coloured beads and sequins.'],
  ['tay ao dinh hat', 'tay áo đính hạt', 'beaded cuffs', 'Phần ôm cổ tay, đính cườm và kim sa.', 'Stiff cuffs covered in beads and sequins.'],
  ['toc bui cao', 'tóc búi cao', 'hair in a high bun', 'Thường thấy ở vai nữ.', 'Common for female roles.'],
  ['deo vong tay', 'vòng tay', 'bracelets', 'Trang sức giả vàng bạc, như của hoàng hậu, công chúa.', 'Imitation gold and silver, as worn by queens and princesses.', 'đeo vòng tay'],
  ['dau doi khan dong', 'khăn đóng', 'wrapped turban', 'Khăn đội đầu của vai vua, tướng.', 'Worn by kings and generals on stage.', 'đầu đội khăn đóng'],
  ['ao ren dinh hat', 'áo ren đính hạt', 'beaded lace top', 'Áo vải ren đính hạt cườm.', 'Lace sewn with beads.'],
  ['vay sampot', 'váy sampot', 'sampot', 'Váy quấn truyền thống Khmer, gấp nếp phía trước.', 'The traditional Khmer wrapped skirt, pleated in front.'],
  ['that lung ban to', 'thắt lưng bản to', 'wide belt', 'Thắt lưng cứng, thêu họa tiết hoặc đính đá.', 'A stiff belt, embroidered or set with stones.'],
  ['deo vong co', 'vòng cổ', 'necklaces', 'Trang sức giả vàng bạc, đính hạt.', 'Imitation gold and silver set with beads.', 'đeo vòng cổ'],
  ['do vai bong', 'áo vai bồng', 'puff-shouldered costume', 'Áo gấm hoặc vải kim tuyến của vai lính, dân thường.', 'Brocade or glitter cloth worn by soldiers and commoners.', 'đồ vai bồng'],
  ['giap than duoi', 'giáp thân dưới', 'lower armour', 'Phần giáp từ thắt lưng trở xuống, đính cườm và kim sa.', 'Beaded armour from the belt down.'],
  ['cam vu khi', 'vũ khí sân khấu', 'stage weapons', 'Đạo cụ kiếm, đao, thương.', 'Prop swords, sabres and spears.', 'cầm vũ khí'],
  ['ao khoac vai', 'áo khoác vai', 'one-shoulder drape', 'Khoác chéo một bên vai, như vai thần tiên, cung nữ.', 'Worn across one shoulder by fairies and court ladies.'],
  ['rau dai', 'râu dài', 'long beard', 'Thường là vai thần tiên hoặc người già.', 'Usually a fairy or an old man.'],
  ['trang diem mat quy', 'trang điểm mặt quỷ', 'demon face paint', 'Cả khuôn mặt vẽ thành mặt quỷ dữ tợn.', 'The whole face painted as a fierce demon.'],
  ['long may ke dam', 'lông mày kẻ đậm', 'heavily drawn eyebrows', undefined, undefined],
  ['moi do', 'môi đỏ', 'red lips', undefined, undefined],
];

const SIGNS = new Map<string, Sign>(
  ROWS.map(([label, vi, en, hintVi, hintEn, asked]) => [
    label,
    { name: { vi, en }, hint: hintVi && hintEn ? { vi: hintVi, en: hintEn } : undefined, asked },
  ]),
);

/** Looks up a detector label; an unknown one is shown as the backend sent it. */
export function signFor(label: string): Sign {
  return SIGNS.get(label.trim().toLowerCase()) ?? { name: { vi: label, en: label } };
}
