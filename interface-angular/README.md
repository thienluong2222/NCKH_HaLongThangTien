# ICHeritage web interface

Angular 18 front end for recognising intangible cultural heritage of the Mekong Delta from a photo or video. A visitor chooses a file, answers up to three questions, and gets the tradition together with every sign the system found.

## Run it

```bash
npm install
npm start        # http://localhost:4200
npm run build    # production build in dist/
```

The backend has to be running on port 5001. Start it in a second terminal, from the `backend` folder (PowerShell):

```powershell
..\venv\Scripts\python.exe -m pip install flask flask-cors   # once, if they are missing
..\venv\Scripts\python.exe app.py
```

It reads its Gemini key from `backend/.env` (see `.env.example`). http://localhost:5001/api/health answers `healthy` when it is ready.

With `npm start` the site calls it there directly (`src/environments/environment.ts`). The production build calls `/api` on its own address; in Docker, nginx forwards that to the backend (`nginx.conf`).

## Pages

| Address | Page | Folder in `src/app/pages/` |
|---|---|---|
| `/` | Introduction: what the project does, how, its limits, who made it | `landing` |
| `/#how-it-works` | The part of the introduction that reads a picture step by step | `landing/read` |
| `/identify` | The tool: file, questions, result, evidence | `identify` |
| `/heritage` | The collection, with a filter by category | `library` |
| `/heritage/<slug>` | The record of one tradition | `heritage-entry` |

A file chosen on the introduction, or dropped anywhere on it, is analysed at once and the visitor is taken to `/identify`.

English is the main language. The switch in the header changes to Vietnamese, and the browser remembers the choice.

English texts write Vietnamese words without their marks: Cai Rang, Don ca tai tu, dan kim. People, newspapers and decision numbers are stored once, with their marks, and lose them only on the English pages (`name()` in the translation service).

## Where things are

```
public/                    Files served as they are
├── favicon.ico, icon-192.png, apple-touch-icon.png    The CICT logo
├── fonts/                 K2D and Readex Pro, self-hosted (licences next to them)
├── i18n/                  en.json, vi.json: all interface text, with the same keys
└── images/
    ├── heritage/          The picture of each record
    ├── photos/            Every other photograph
    └── brand/             CTU and CICT logos
scripts/pictures.py        Crops or recolours a picture and saves it in the sizes the site uses
src/styles.scss            Loads everything in src/styles/
src/styles/
├── _tokens.scss           Colours, type sizes, spacing, timing
├── _mixins.scss           Hover, press, motion that follows the scroll position, viewfinder corners
├── _motion.scss           How things arrive, drift, and change from page to page
├── _pictures.scss         What a picture does under the mouse
└── _base, _buttons, _fonts, _parts
src/app/
├── pages/landing/         The introduction, one folder per section
│   ├── hero               A sign is found in a photo and completes the headline
│   ├── market             One pole, one kind of goods: the idea behind the project
│   ├── read               How a picture is read, step by step
│   ├── ask                Try a question: tick what you see, the score moves
│   ├── gallery            The collection as a strip that scrolling moves sideways
│   ├── limits             A picture the system cannot read
│   ├── school             The university, the college and the team
│   └── close              Your turn, with a photo of your own
├── components/
│   ├── upload             Choose, preview, start, stop
│   ├── chat-box           One round of questions
│   ├── results-card       The right-hand page: the collection, waiting, result, no result
│   ├── heritage-grid      The collection at a glance, next to the upload box
│   ├── explanation-tabs   Scores and the signs behind them
│   ├── record-fields      Rows of a catalogue record
│   ├── picture            A picture that fills its box, in the smallest file that is sharp
│   ├── soft-picture       The colours of a photograph, or of the visitor's own picture, out of focus, as a background
│   ├── object-plate       The picture of a record and its caption
│   ├── photo-credit       Who took a photograph
│   ├── picture-note       Which pictures are photographs and which were made with AI
│   └── header, footer, icon
├── motion/
│   ├── arrive.directive   appArrive="rise": settles into place when it is scrolled into view, once
│   └── finder.component   The viewfinder that follows the mouse and closes on what was found
├── services/
│   ├── festival-detection State of one recognition, from file to result
│   ├── chat               The visitor's replies, turned into a sentence for the backend
│   ├── library            What the collection remembers between pages
│   ├── section            Which part of the introduction is on screen, for the tabs
│   └── api, translation
├── data/
│   ├── heritage.ts        The records and their sources
│   ├── pictures.ts        Every other photograph: sizes, alternative text, credit
│   ├── signs.ts           Names and descriptions of every sign the rules use
│   ├── landing.ts         Worked examples of the introduction
│   └── school.ts          Team members and links
├── models/                What the backend sends
└── utils/                 Score, upload, colour, page title and motion helpers
```

The title of the research project is written once per language, as `school.project` in `public/i18n/`. The introduction and the footer both take it from there. The Vietnamese title is the official one. The English title is a translation made for this site: replace it if the project gets an official one.

## Add a heritage record

The collection can have any number of records. Nothing on the site states how many there are.

1. **Backend.** Add the rules, the labels and the names of the signs to `backend/constraintsDB.py` (`CONSTRAINTS_DB`, `SUBCLASS_TO_FESTIVAL`, `FEATURE_DISPLAY_NAMES`). The detector has to know those signs.
2. **Record.** Add an entry to `HERITAGE` in `src/app/data/heritage.ts`. `backendKey` is the name the API sends, spelling included. `slug` is the address of its page: English, lowercase, with hyphens. Write the English texts without Vietnamese marks.
3. **Picture.** Run `python scripts/pictures.py path/to/picture.jpg <slug>` and copy the widths it prints to `widths`.
4. **Signs.** Add labels that are new to `src/app/data/signs.ts`.
5. **More pictures**, if you have any. List them under the slug in `MORE_PICTURES` in `src/app/data/pictures.ts`.

Everything else follows from the list: the library and its filter, the strip on the introduction, the grid next to the upload box, and the links between records. The strip shows the first twelve records and the grid the first nine; a link leads to the rest. The last tile of the library, which leads to the tool, widens to fill whatever the records leave free in the last row.

A new category goes into the type `HeritageCategory` and gets its name under `category` in both language files.

## Pictures

`scripts/pictures.py` needs Pillow, which is in `backend/requirements.txt`. Run it with `-h` to see everything it can do.

### The picture of a record

Each record has one 4:3 picture in three widths, `public/images/heritage/<slug>-<width>.webp`, and a tiny, blurred copy, `<slug>-soft.webp`, for the soft backgrounds. The script makes all four:

```bash
python scripts/pictures.py path/to/picture.jpg ok-om-bok-festival
```

Add `--left`, `--top` and `--height` to choose another part of the picture. Then update the record in `heritage.ts`:

- `object` says what the picture shows.
- `focus` says which part to keep where only an upright piece fits.
- `photo` is for a real photograph: alternative text, author and source page, plus place, year and licence where they are known. The caption is made from it.
- Leave `photo` out for an AI picture. The caption and the notes next to the picture grids then say it was made with AI.

### Every other photograph

These keep their own shape. Give the widths to save:

```bash
python scripts/pictures.py path/to/picture.jpg banana-boat --widths 640 1200 1800
```

`--box` cuts out an area first. `--tint blue` or `--tint night` recolours the photo for a band with white text on it. `--soft` saves the tiny, blurred copy as well.

Describe the photo in `src/app/data/pictures.ts`. Leave `photo` out only while the photographer is unknown.

The yellow frames on the introduction are stored in `landing.ts`, in percent of the picture. If you replace or crop one of those photographs, measure its frames again.

### Permissions

Thac Con (from the newspaper Sai Gon Giai Phong) and Du Ke (from Quan doi nhan dan) are press photographs. Their owners keep all rights, so they have no `licence`, and the site may show them only with written permission. Keep both letters on file.

Creative Commons asks for the author, the licence, and a note that a photo was changed. The captions show only the author's name, by the team's choice; it links to the source page, which states the licence. The site has no note about changes. `licence` in the data keeps track of the terms of each photo. Changed copies of BY-SA photographs stay under the same licence.

The photo of the campus (`campus` in `pictures.ts`) is shown without a name, also by the team's choice. The university did not make it: it is by Tran Anh Khoa, from Wikimedia Commons, and its licence (CC BY-SA 2.0) asks for the name. Keep the signature in its lower right corner in view, or replace the photo with one the university made.

### Logos

The files in `public/images/brand/` are the official logos, only made smaller. Do not redraw or recolour them, and keep a quarter of the logo's width free around it. On blue, the CICT logo needs its white disc: `cict-disc-240.webp`.

## Design rules

- Colours, type sizes, spacing and timing are CSS variables in `src/styles/_tokens.scss`. Use those instead of new values.
- Colours and typefaces follow the brand handbook of Can Tho University: blue `#1f5ca9`, light blue `#00afef`, K2D for headings, Readex Pro for text. The light blue is too pale for text; use `--sky-text`.
- Yellow (`--found`) means one thing: the system found this sign. It is not a decoration colour.
- On the tool and record pages every section keeps the same split, `--spread-columns`: the picture on the left, the record on the right.

### Motion

- Use the mixins `hover`, `press` and `scroll-linked`. They leave out touch screens, visitors who ask for reduced motion, and browsers that cannot do it. Those get the end result at once.
- Movement answers the mouse, a press or the scroll position. Only two things move by themselves: the opening, which has a button to stop it, and the signs of waiting while the server works.
- Nothing on screen when a page opens waits for an effect, and no effect moves the things around it.
- In a component, put an `animation` that follows the scroll position inside `scroll-linked`. Angular's production build loses such an animation when it is the first line of a block inside `@media` or `@supports`; the mixin takes care of that.

## When the backend changes

- **New rule or label:** add the label to `data/signs.ts`, and to the record in `data/heritage.ts`.
- **New detector weights:** check `data/landing.ts` again. `SCENES`, `READING` and `QUESTION` are fixed copies of what the detector found in those photographs and of what the rules made of it.
- **Decision threshold (82):** update `DECISION_SCORE` in `utils/evidence.ts` and the texts that mention 82 in both language files.
- **File types or the size limit:** update `utils/uploads.ts` and `upload.limits` in both language files.
