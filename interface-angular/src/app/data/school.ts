import type { Bilingual } from './signs';

/** Pages outside this site. */
export const LINKS = {
  university: 'https://www.ctu.edu.vn',
  college: 'https://cit.ctu.edu.vn',
  source: 'https://github.com/thienluong2222/NCKH_HaLongThangTien',
  register: 'https://dsvh.gov.vn/danh-muc-di-san-van-hoa-phi-vat-the-quoc-gia-1789',
};

const ENGINEER: Bilingual = { vi: 'Kỹ sư', en: 'Engineer' };
const STUDENT: Bilingual = { vi: 'Sinh viên', en: 'Student' };
const DOCTOR: Bilingual = { vi: 'Tiến sĩ', en: 'PhD' };

/** The people behind the project, in the order the team gave. */
export const TEAM: { name: string; role: Bilingual }[] = [
  { name: 'Nguyễn Hữu Hòa', role: DOCTOR },
  { name: 'Mã Trường Thành', role: DOCTOR },
  { name: 'Huỳnh Quý Khang', role: ENGINEER },
  { name: 'Phan Lương Thiện', role: STUDENT },
  { name: 'Ngô Thị Thu Thảo', role: STUDENT },
  { name: 'Phạm Hoàng Phi', role: STUDENT },
  { name: 'Lê Hoàng Nguyên', role: STUDENT },
];
