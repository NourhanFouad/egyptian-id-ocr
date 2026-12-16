# Egyptian ID card reader (Arabic OCR)

Reads a phone photo of an Egyptian national ID card and returns structured
fields: full name, address, national ID number, and the birth date, governorate
and sex derived from that number. Both sides of the card are handled. Nothing
is guessed: a field the reader cannot see comes back empty with a confidence
score, and the result carries a `needs_better_photo` flag with the reasons.

Python, OpenCV and local OCR engines only. No cloud services, no API keys, no
paid models.

## What it does

1. **Finds the card** in the photo (Canny + contour quad, with a bright-region
   fallback), orders the corners and perspective-corrects to a straight
   1000x630 card.
2. **Squares it up**: tries 0/90/180/270 and keeps the orientation whose text
   scores best, so an upside-down photo still reads.
3. **Reads the text** with a pluggable engine (Tesseract `ara`, EasyOCR or
   PaddleOCR), then re-reads with the remaining preprocessing variants and
   keeps the best result.
4. **Parses fields** label by label: lines are clustered into rows, each row is
   ordered right to left, and the value beside `الاسم` / `العنوان` /
   `الرقم القومي` / `الحالة الاجتماعية` / `الديانة` / `الوظيفة` is taken. The
   14-digit number is also recovered by regex, because that field survives a
   broken layout.
5. **Validates the number**: century digit, real calendar date, known
   governorate code, optional community check digit. A number that fails the
   date or governorate logic is rejected, not passed through.
6. **Reports confidence** per field and a `needs_better_photo` state when the
   card was not found, the text was too faint, or a required field is missing.

## Measured accuracy (the honest part)

Measured on 12 synthetic sample photos: 2 front and 2 back cards from
`scripts/make_samples.py`, each in three conditions (straight, perspective
skewed, low light). Every strategy read the same detected-and-warped crop of
each image. Only the fields that side of the card actually prints are scored,
and a field counts as correct only on an exact match after Arabic normalisation
(alef/yeh folding, ta marbuta folding, numeral conversion). Data:
`benchmarks/results.json`, per-image records in `benchmarks/raw/`.

| Field | Ensemble (EasyOCR+Tesseract) | EasyOCR + refine | EasyOCR | Tesseract (ara) | PaddleOCR (ar) |
|---|---|---|---|---|---|
| **Overall** | **98.3%** | **93.3%** | **91.7%** | **55.0%** | **45.0%** |
| Median time per card (CPU) | 12.46 s | 9.55 s | 8.14 s | 2.56 s | 0.36 s |
| Full name | 100% | 67% | 67% | 67% | 100% |
| Address | 100% | 100% | 100% | 100% | 33% |
| National ID digits | 100% | 100% | 100% | 0% | 0% |
| Birth date (derived) | 100% | 100% | 100% | 0% | 0% |
| Governorate (derived) | 100% | 100% | 100% | 0% | 0% |
| Gender (derived) | 100% | 100% | 100% | 0% | 0% |
| Marital status | 100% | 100% | 100% | 100% | 100% |
| Religion | 83% | 100% | 83% | 83% | 83% |
| Profession | 100% | 67% | 67% | 100% | 100% |

### What moved the number, and what did not

Two changes are behind the jump from the first measurement round (EasyOCR
50.9%, Tesseract 30.6%, PaddleOCR 25.0%) to the numbers above, and only one of
them is OCR work:

1. **The sample cards were fixed.** The first version drew a diagonal
   watermark across the middle of the card. It cut through the field rows, and
   every engine lost text to it. Moving the sample marking into the header and
   footer strip alone lifted EasyOCR from 50.9% to 91.7% on the same 12 photos.
   That is a measurement artefact being removed, not an engine getting better.
2. **Scoring was wrong.** The first round scored a back card against a name and
   a national ID number it does not print. Scoring only the fields each side
   actually carries changed the denominator.

On the fixed set, the three accuracy items from the brief:

* **Per-field crops (`+refine`)**: 91.7% -> 93.3% overall, +16.7 points on
  religion (83% -> 100%). Every field that was already correct stayed correct.
  The refine pass only re-reads fields that look weak (missing, shorter than
  three characters, confidence under 60, or an invalid number), so it costs
  about 1.4 s per card on average and nothing when the read is clean. On this
  set the national ID was already read correctly 100% of the time by EasyOCR,
  so refine had nothing to add there, and I have not measured refine on the
  earlier, harder image set.
* **Numeral and letter normalisation**: numerals are converted from Eastern
  Arabic before any comparison, and `best_14` repairs a single inserted or
  deleted digit when the repaired number passes the date and governorate
  checks. It is on for every strategy, so it is inside all the numbers above.
* **Ensemble**: 98.3%, the best of the five, +6.6 points over EasyOCR alone.
  EasyOCR supplies the number, the derived fields and marital status; Tesseract
  wins the address and profession on most cards; the winner is recorded per
  field in `quality["field_winners"]`. It costs 12.46 s per card against 8.14 s
  for EasyOCR alone, and the one remaining error is a religion on a low-light
  back card.

So: **the ensemble reads 98.3% of the scored fields on this
set: 59 of 60 individual field readings are exact.** Treat that as an upper bound
for clean synthetic cards, not as a real-world figure: the cards are rendered
text with no print artefacts, and a phone photo of a real card will do worse.

## What is still weak

* **Digits.** Only EasyOCR reads the Arabic-Indic numerals reliably (100% of
  front cards on this set); Tesseract and PaddleOCR read 0% of them, so with
  those engines the derived fields are unavailable rather than wrong, because
  the reader refuses to derive from an unvalidated number.
* **Two-word names.** Every engine sometimes splits `مصطفى الشامي` into two
  boxes, and a row merge that is one line off costs the whole field. Name
  accuracy is the lowest of the Arabic fields for that reason.
* **Blur.** On a heavily blurred card every engine dropped to near zero. The
  reader reports `needs_better_photo` there instead of inventing a name.
* **Small test set.** 12 photos separates the strategies but is not enough to
  quote a stable percentage, and 98.3% on 12 photos is not a real-world claim.
  `data/samples` holds 96 photos; measuring all of them takes about 25 minutes
  at ensemble speed.
* **Synthetic samples only.** These are rendered cards, not photographs of real
  cards: no print artefacts, no holograms, no glare, and a cleaner font than a
  real card. Accuracy on a real photo will be lower, and it is not measured
  here; I will not use a real person's ID.
* **Layout.** The parser is label-anchored to the layout this repo generates. A
  real card with a different arrangement needs its labels added to `LABELS` in
  `egyptian_id_ocr/fields.py`.

What would raise the number, in order of expected effect: fine-tuning a
recogniser on card crops (the generator here can make them), a per-field crop
pass with a digit-only whitelist for the number, a real layout detector instead
of label search, and a bigger sample set with simulated print noise.

## Provenance and limits

The 14-digit number's structure comes from Minister of Interior decree
1121/1995, art. 3: one century digit, six birth-date digits, two governorate
digits, four serial digits, one check digit. The decree does not publish the
check-digit arithmetic, an exhaustive governorate table, or a rule that the
serial parity encodes sex. So:

* the 14-digit shape, the century digit and a real calendar date are enforced;
* the governorate must be one of the known codes (`national_id.GOVERNORATES`);
* sex is reported from the parity of digit 13, but a number is not rejected on
  it;
* the check digit uses the community reverse-engineered mod-11 scheme (weights
  `2,7,6,5,4,3,2,7,6,5,4,3,2`, `11 - (sum % 11)`) and is **off by default**:
  `parse(..., verify_checksum=True)` turns it on. Rejecting real numbers against
  an unpublished algorithm would be worse than accepting one mistyped digit.

## Samples are synthetic, and not a document

`scripts/make_samples.py` invents every name, number and address, renders them
in a plain layout, and marks each card as a sample in the header and footer
strip. The design deliberately does not copy the official card's colours,
emblems, patterns or security features, and the repo contains no real person's
ID image. The generator exists to have labelled pixels to measure against.
One cosmetic flaw: the footer strip prints the Latin word "SAMPLE" with an
Arabic-only font, so it renders as boxes in the shipped images. It sits outside
every field row, so it does not affect the measurements above.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export TESSDATA_PREFIX=$PWD/tessdata        # ara.traineddata is included

python -m egyptian_id_ocr.cli data/samples/front_00_flat.png --tessdata tessdata
python -m egyptian_id_ocr.cli data/samples/front_00_rotate180.jpg --engine easyocr --json

streamlit run app.py                        # upload UI
python -m pytest tests -q                   # tests
```

Optional engines:

```bash
pip install easyocr                                         # pulls torch
pip install "numpy<2" paddlepaddle==2.6.2 paddleocr==2.7.3   # paddle needs numpy<2
```

## Browser demo (no install, runs on the phone)

<https://nourhanfouad.github.io/egyptian-id-ocr/> — open it on a phone, take a
photo of the card or pick one, and the whole read happens in the tab: card
detection, perspective correction, OCR with tesseract.js and the Arabic
traineddata, field parsing and the same national-ID validation. The photo and
the text never leave the device: nothing is uploaded, there is no analytics and
no storage, and a Content-Security-Policy limits the page's network to the
engine and language files it downloads.

It is the light version, and the measured numbers say so. On the same 12 sample
photos, with the same scoring as the table above
(`benchmarks/browser-demo-results.json`):

| Reading | Overall | Name | Address | National ID |
|---|---|---|---|---|
| **Browser demo (tesseract.js)** | **58.3%** | 83% | 100% | 0% |
| Local Tesseract, same engine family | 55.0% | 67% | 100% | 0% |
| Local EasyOCR | 91.7% | 67% | 100% | 100% |
| Local ensemble | 98.3% | 100% | 100% | 100% |

The gap is one field: the card prints Arabic-Indic numerals (٠١٢٣٤٥٦٧٨٩) and
Tesseract's Arabic model misreads them, so in the browser the birth date,
governorate and sex are unavailable rather than wrong. Reading that number is
what EasyOCR is for locally. Reproduce the browser figure with:

```bash
npm install tesseract.js@5 pngjs jpeg-js
node scripts/measure_browser_demo.mjs --samples /tmp/samples --cards 2
```

## Regenerate the samples and re-run the benchmark

```bash
python scripts/make_samples.py --cards 6
python scripts/benchmark.py --engines tesseract easyocr paddle --cards 2 --augs clean skew lowlight
python scripts/benchmark.py --summarize
```

The harness appends one record per image to `benchmarks/raw/<engine>.jsonl` and
resumes where it stopped, so a slow engine can be measured across sittings.

## Layout

```
egyptian_id_ocr/
  detect.py       card quad detection, perspective warp, rotation helpers
  preprocess.py   upscale, denoise, deskew, grey variants
  engines.py      Tesseract / EasyOCR / PaddleOCR behind one Line interface
  fields.py       row clustering, label-anchored extraction, side guess
  national_id.py  14-digit parse, date/governorate/gender, check digit
  pipeline.py     CardReader: photo in, structured result out
  cli.py          command line entry point
app.py            Streamlit demo
docs/             browser demo: index.html, app.js, demo-core.js, sample cards
scripts/          sample generator, benchmark harness, browser-demo measurement
tests/            pytest suite
data/samples/     generated cards and labels.json
benchmarks/       results.json and per-image records
tessdata/         ara.traineddata for Tesseract
```

## Licence

MIT. The sample cards use Noto Sans Arabic (SIL Open Font License); the
traineddata file is Tesseract's Apache-2.0 release.
