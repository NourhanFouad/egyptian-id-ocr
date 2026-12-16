/**
 * demo-core.js -- the browser port of the Python pipeline, with no DOM and no
 * OCR engine inside it.
 *
 * Every function here mirrors a module of the Python package so the two can be
 * compared field by field:
 *
 *   normalizeAr / repairText / toAsciiDigits   <- egyptian_id_ocr/normalize.py
 *   GOV / parseNationalId / checksumDigit      <- egyptian_id_ocr/national_id.py
 *   clusterRows / extractFields / guessSide    <- egyptian_id_ocr/fields.py
 *   best14                                     <- egyptian_id_ocr/refine.py
 *   findCardQuad / warpCard / rotateImage      <- egyptian_id_ocr/detect.py
 *   scoreLines / buildResult                   <- egyptian_id_ocr/pipeline.py
 *
 * Images are plain objects: {data: Uint8ClampedArray RGBA, width, height}.
 * Everything is pure: same input, same output, no globals mutated.
 */

/* ------------------------------------------------------------------ *
 * normalisation (normalize.py)
 * ------------------------------------------------------------------ */

const ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩";
const EXTENDED_ARABIC_INDIC = "۰۱۲۳۴۵۶۷۸۹";

export function toAsciiDigits(text) {
  let out = "";
  for (const ch of String(text || "")) {
    const a = ARABIC_INDIC.indexOf(ch);
    const b = EXTENDED_ARABIC_INDIC.indexOf(ch);
    out += a >= 0 ? String(a) : b >= 0 ? String(b) : ch;
  }
  return out;
}

export function toArabicDigits(text) {
  return String(text || "").replace(/[0-9]/g, (d) => ARABIC_INDIC[Number(d)]);
}

const CONFUSIONS = {
  "ک": "ك",
  "ی": "ي",
  "ﻻ": "لا",
  "|": "ا",
  "١": "1",
  "٤": "4",
  "٥": "5",
  "٦": "6",
  "٧": "7",
  "٨": "8",
  "٩": "9",
};

export function repairToken(token) {
  let out = "";
  for (const ch of token) out += CONFUSIONS[ch] || ch;
  return out;
}

export function repairText(text) {
  return String(text || "")
    .split(/(\s+)/)
    .map((part) => (/^\s*$/.test(part) ? part : repairToken(part)))
    .join("");
}

const DIACRITICS = /[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]/g;

export function normalizeAr(text, foldTaMarbuta = false) {
  let s = toAsciiDigits(String(text || "").normalize("NFC"));
  s = s.replace(DIACRITICS, "").replace(/\u0640/g, "");
  s = s.replace(/[إأآٱ]/g, "ا");
  s = s.replace(/ى/g, "ي").replace(/ئ/g, "ي").replace(/ؤ/g, "و");
  if (foldTaMarbuta) s = s.replace(/ة/g, "ه");
  s = s.replace(/[^\w\s\u0600-\u06FF]/g, " ");
  return s.replace(/\s+/g, " ").trim();
}

export function digitsOnly(text) {
  return toAsciiDigits(String(text || "")).replace(/\D/g, "");
}

/* ------------------------------------------------------------------ *
 * the 14-digit number (national_id.py)
 * ------------------------------------------------------------------ */

export const GOV = {
  "01": ["القاهرة", "Cairo"],
  "02": ["الإسكندرية", "Alexandria"],
  "03": ["بورسعيد", "Port Said"],
  "04": ["السويس", "Suez"],
  "11": ["دمياط", "Damietta"],
  "12": ["الدقهلية", "Dakahlia"],
  "13": ["الشرقية", "Sharqia"],
  "14": ["القليوبية", "Qalyubia"],
  "15": ["كفر الشيخ", "Kafr El Sheikh"],
  "16": ["الغربية", "Gharbia"],
  "17": ["المنوفية", "Monufia"],
  "18": ["البحيرة", "Beheira"],
  "19": ["الإسماعيلية", "Ismailia"],
  "21": ["الجيزة", "Giza"],
  "22": ["بني سويف", "Beni Suef"],
  "23": ["الفيوم", "Fayoum"],
  "24": ["المنيا", "Minia"],
  "25": ["أسيوط", "Asyut"],
  "26": ["سوهاج", "Sohag"],
  "27": ["قنا", "Qena"],
  "28": ["أسوان", "Aswan"],
  "29": ["الأقصر", "Luxor"],
  "31": ["البحر الأحمر", "Red Sea"],
  "32": ["الوادي الجديد", "New Valley"],
  "33": ["مطروح", "Matruh"],
  "34": ["شمال سيناء", "North Sinai"],
  "35": ["جنوب سيناء", "South Sinai"],
  "88": ["خارج مصر", "Born abroad"],
};

/** Community reverse-engineered mod-11 check digit; off by default, see README. */
const CHECKSUM_WEIGHTS = [2, 7, 6, 5, 4, 3, 2, 7, 6, 5, 4, 3, 2];

export function checksumDigit(first13) {
  if (first13.length !== 13 || !/^\d{13}$/.test(first13)) throw new Error("need 13 digits");
  let total = 0;
  for (let i = 0; i < 13; i++) total += Number(first13[i]) * CHECKSUM_WEIGHTS[i];
  const check = 11 - (total % 11);
  return check === 10 || check === 11 ? 0 : check;
}

export function parseNationalId(text, { verifyChecksum = false } = {}) {
  const raw = String(text || "");
  const cleaned = digitsOnly(raw);
  const m = cleaned.match(/\d{14}/);
  const res = {
    raw: raw.trim(),
    digits: "",
    valid: false,
    reasons: [],
    birth_date: null,
    century: null,
    governorate_code: null,
    governorate_ar: null,
    governorate_en: null,
    gender: null,
    serial: null,
    check_digit: null,
    checksum_ok: null,
  };
  if (!m) {
    res.reasons.push("no 14-digit run found");
    return res;
  }
  const d = m[0];
  res.digits = d;
  res.century = d[0];
  res.governorate_code = d.slice(7, 9);
  res.serial = d.slice(9, 13);
  res.check_digit = Number(d[13]);

  if (d[0] !== "2" && d[0] !== "3") {
    res.reasons.push(`century digit ${d[0]} is not 2 or 3`);
  } else {
    const year = (d[0] === "2" ? 1900 : 2000) + Number(d.slice(1, 3));
    const month = Number(d.slice(3, 5));
    const day = Number(d.slice(5, 7));
    const dt = new Date(Date.UTC(year, month - 1, day));
    const real =
      dt.getUTCFullYear() === year && dt.getUTCMonth() === month - 1 && dt.getUTCDate() === day;
    if (!real) {
      res.reasons.push(`birth date ${d.slice(1, 7)} is not a real date`);
    } else {
      res.birth_date = `${year}-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
    }
  }

  const gov = GOV[res.governorate_code];
  if (gov) {
    res.governorate_ar = gov[0];
    res.governorate_en = gov[1];
  } else {
    res.reasons.push(`governorate code ${res.governorate_code} is not a known code`);
  }

  res.gender = Number(d[12]) % 2 === 1 ? "male" : "female";

  if (verifyChecksum) {
    const expected = checksumDigit(d.slice(0, 13));
    res.checksum_ok = expected === res.check_digit;
    if (!res.checksum_ok) {
      res.reasons.push(
        `check digit ${res.check_digit} does not match the community algorithm (expected ${expected})`
      );
    }
  }
  res.valid = res.reasons.length === 0;
  return res;
}

/** Repair one inserted or deleted digit, but only if the result validates. */
export function best14(digits) {
  const d = digitsOnly(digits);
  if (!d) return { digits: null, repaired: false };
  if (d.length === 14 && parseNationalId(d).valid) return { digits: d, repaired: false };
  if (d.length === 13 || d.length === 15) {
    const candidates = [];
    if (d.length === 13) {
      for (let pos = 0; pos < 14; pos++) {
        for (const digit of "0123456789") {
          candidates.push(d.slice(0, pos) + digit + d.slice(pos));
        }
      }
    } else {
      for (let i = 0; i < d.length; i++) candidates.push(d.slice(0, i) + d.slice(i + 1));
    }
    for (const cand of candidates) {
      if (parseNationalId(cand).valid) return { digits: cand, repaired: true };
    }
  }
  return { digits: d.length === 14 ? d : null, repaired: false };
}

/* ------------------------------------------------------------------ *
 * field extraction (fields.py)
 * ------------------------------------------------------------------ */

export const LABELS = {
  name: ["الاسم", "الاسم بالكامل", "اسم"],
  national_id: ["الرقم القومي", "الرقم القومى", "رقم قومي"],
  address: ["العنوان بالتفصيل", "العنوان", "محل الاقامة", "محل الإقامة"],
  birth_place: ["محل الميلاد"],
  marital_status: ["الحالة الاجتماعية", "الحالة الإجتماعية"],
  religion: ["الديانة", "الديانه"],
  profession: ["الوظيفة", "الوظيفه", "المهنة"],
  issue_office: ["جهة الاصدار", "جهة الإصدار"],
};

export const REQUIRED = {
  front: ["name", "address", "national_id"],
  back: ["marital_status", "religion", "profession"],
  auto: ["national_id"],
};

const BACK_MARKERS = ["الحالة الاجتماعية", "الديانة", "الوظيفة", "جهة الاصدار"];
const SPLIT_PUNCT = /^[:\s.،|,\-–—_/\\]+|[:\s.،|,\-–—_/\\]+$/g;

function trimValue(text) {
  return String(text || "").replace(SPLIT_PUNCT, "").trim();
}

/** Group OCR lines into rows by vertical centre; each row ordered right to left. */
export function clusterRows(lines, tolFactor = 0.65) {
  if (!lines.length) return [];
  const heights = lines.map((l) => l.box[3]).sort((a, b) => a - b);
  const medH = heights[Math.floor(heights.length / 2)] || 20;
  const tol = Math.max(medH * tolFactor, 8);
  const rows = [];
  for (const line of [...lines].sort((a, b) => a.box[1] + a.box[3] / 2 - (b.box[1] + b.box[3] / 2))) {
    const cy = line.box[1] + line.box[3] / 2;
    let placed = false;
    for (const row of rows) {
      if (Math.abs(row.cy - cy) <= tol) {
        row.lines.push(line);
        row.cy = row.lines.reduce((s, l) => s + l.box[1] + l.box[3] / 2, 0) / row.lines.length;
        placed = true;
        break;
      }
    }
    if (!placed) rows.push({ cy, lines: [line] });
  }
  for (const row of rows) {
    row.lines.sort((a, b) => b.box[0] - a.box[0]);
    row.text = row.lines.map((l) => l.text.trim()).filter(Boolean).join(" ");
    row.conf = row.lines.reduce((s, l) => s + l.conf, 0) / row.lines.length;
  }
  rows.sort((a, b) => a.cy - b.cy);
  return rows;
}

export function guessSide(lines) {
  const text = normalizeAr(lines.map((l) => l.text).join(" "));
  let hits = 0;
  for (const marker of BACK_MARKERS) if (text.includes(normalizeAr(marker))) hits++;
  return hits >= 2 ? "back" : "front";
}

function looksLikeAnotherLabel(text) {
  const norm = normalizeAr(text);
  for (const labels of Object.values(LABELS)) {
    for (const label of labels) {
      const n = normalizeAr(label);
      if (n.length > 2 && norm.includes(n)) return true;
    }
  }
  return false;
}

function findLabel(text, labels) {
  for (const label of labels) {
    const idx = text.indexOf(label);
    if (idx >= 0) return text.slice(idx + label.length);
    const norm = normalizeAr(text);
    const nlabel = normalizeAr(label);
    if (nlabel && norm.includes(nlabel)) {
      const cut = norm.indexOf(nlabel) + nlabel.length;
      return norm.slice(cut);
    }
  }
  return null;
}

export function extractFields(lines, side = "auto") {
  const out = {};
  const rows = clusterRows(lines);
  if (!rows.length) return out;

  for (const [fname, labels] of Object.entries(LABELS)) {
    for (let i = 0; i < rows.length; i++) {
      const remainder = findLabel(rows[i].text, labels);
      if (remainder === null) continue;
      const value = trimValue(repairText(remainder));
      if (normalizeAr(value).length >= 2 && !looksLikeAnotherLabel(value)) {
        out[fname] = { value, confidence: rows[i].conf, method: "label-inline", raw: rows[i].text };
        break;
      }
      if (i + 1 < rows.length) {
        const next = trimValue(repairText(rows[i + 1].text));
        if (normalizeAr(next).length >= 2 && !looksLikeAnotherLabel(next)) {
          out[fname] = {
            value: next,
            confidence: rows[i + 1].conf * 0.75,
            method: "label-next-row",
            raw: rows[i].text,
          };
          break;
        }
      }
    }
  }

  const current = out.national_id;
  if (!current || digitsOnly(current.value).length !== 14) {
    for (const line of lines) {
      const digits = digitsOnly(line.text);
      if (digits.length >= 14) {
        out.national_id = {
          value: digits.slice(0, 14),
          confidence: line.conf * 0.9,
          method: "regex",
          raw: line.text,
        };
        break;
      }
    }
  }
  if (out.national_id && out.national_id.value) {
    out.national_id.value = digitsOnly(out.national_id.value).slice(0, 14);
  }
  return out;
}

export function missingRequired(fields, side = "auto") {
  const need = REQUIRED[side] || REQUIRED.auto;
  return need.filter((f) => !(fields[f] && fields[f].value));
}

/** How much trustworthy Arabic text a read produced (pipeline._score). */
export function scoreLines(lines) {
  let total = 0;
  for (const line of lines) {
    let arabic = 0;
    let digits = 0;
    for (const ch of line.text) {
      const code = ch.codePointAt(0);
      if (code >= 0x0600 && code <= 0x06ff) arabic++;
      else if (ch >= "0" && ch <= "9") digits++;
    }
    const weight = Math.min(line.text.length, 40) / 40;
    total += line.conf * weight * (1 + 0.15 * Math.min(arabic + digits, 10));
  }
  return total;
}

export const MIN_MEAN_CONF = 55;
export const MIN_FIELD_CONF = 50;

/**
 * Turn OCR lines into the same structured result the Python reader returns.
 * `opts.quadFound` says whether card detection succeeded; `opts.refined` lists
 * fields that were re-read from their own crop.
 */
export function buildResult(lines, side, opts = {}) {
  const fields = extractFields(lines, side);
  const meanConf = lines.length
    ? lines.reduce((s, l) => s + l.conf, 0) / lines.length
    : 0;
  const reasons = [];

  if (opts.quadFound === false) reasons.push("card edges not found, the whole photo was read");
  if (!lines.length) reasons.push("no text was found in the photo");
  else if (meanConf < MIN_MEAN_CONF) reasons.push(`text is too faint (mean confidence ${Math.round(meanConf)})`);

  const missing = missingRequired(fields, side);
  for (const f of missing) reasons.push(`required field '${f}' not found`);

  let parsed = null;
  const idIsRequired = (REQUIRED[side] || REQUIRED.auto).includes("national_id");
  if (fields.national_id && fields.national_id.value) {
    const repaired = best14(fields.national_id.value);
    if (repaired.digits && repaired.digits !== fields.national_id.value) {
      fields.national_id.value = repaired.digits;
      fields.national_id.repaired = repaired.repaired;
    }
    parsed = parseNationalId(fields.national_id.value);
    if (!parsed.valid) {
      reasons.push(`national ID: ${parsed.reasons.join("; ")}`);
    }
  } else if (idIsRequired) {
    reasons.push("national ID: no 14-digit run found");
  }

  for (const [name, field] of Object.entries(fields)) {
    if (field.value && field.confidence < MIN_FIELD_CONF) {
      field.low_confidence = true;
    }
  }

  return {
    side,
    fields,
    national_id: parsed,
    needs_better_photo: reasons.length > 0,
    reasons,
    quality: {
      mean_confidence: Math.round(meanConf * 10) / 10,
      line_count: lines.length,
      refined_fields: opts.refined || [],
      detection: opts.detection || "none",
    },
  };
}

/* ------------------------------------------------------------------ *
 * images and geometry (detect.py)
 * ------------------------------------------------------------------ */

export function makeImage(data, width, height) {
  return { data, width, height };
}

export function toGray(img) {
  const { data, width, height } = img;
  const out = new Uint8Array(width * height);
  for (let i = 0, p = 0; i < out.length; i++, p += 4) {
    out[i] = (data[p] * 299 + data[p + 1] * 587 + data[p + 2] * 114) / 1000;
  }
  return { data: out, width, height };
}

export function grayToImage(gray) {
  const { data, width, height } = gray;
  const out = new Uint8ClampedArray(width * height * 4);
  for (let i = 0, p = 0; i < data.length; i++, p += 4) {
    out[p] = out[p + 1] = out[p + 2] = data[i];
    out[p + 3] = 255;
  }
  return { data: out, width, height };
}

function boxBlur(gray, radius) {
  const { data, width, height } = gray;
  const tmp = new Uint8Array(data.length);
  const out = new Uint8Array(data.length);
  const span = radius * 2 + 1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let k = -radius; k <= radius; k++) {
        const xx = Math.min(width - 1, Math.max(0, x + k));
        sum += data[y * width + xx];
      }
      tmp[y * width + x] = sum / span;
    }
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let k = -radius; k <= radius; k++) {
        const yy = Math.min(height - 1, Math.max(0, y + k));
        sum += tmp[yy * width + x];
      }
      out[y * width + x] = sum / span;
    }
  }
  return { data: out, width, height };
}

function otsu(gray) {
  const hist = new Float64Array(256);
  for (const v of gray.data) hist[v]++;
  const total = gray.data.length;
  let sum = 0;
  for (let i = 0; i < 256; i++) sum += i * hist[i];
  let sumB = 0;
  let wB = 0;
  let best = 0;
  let threshold = 127;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (!wB) continue;
    const wF = total - wB;
    if (!wF) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > best) {
      best = between;
      threshold = t;
    }
  }
  return threshold;
}

export function orderQuad(pts) {
  const sums = pts.map(([x, y]) => x + y);
  const diffs = pts.map(([x, y]) => y - x);
  const at = (arr, fn) => arr.indexOf(fn(...arr));
  return [
    pts[at(sums, Math.min)],
    pts[at(diffs, Math.min)],
    pts[at(sums, Math.max)],
    pts[at(diffs, Math.max)],
  ];
}

function quadArea(quad) {
  let a = 0;
  for (let i = 0; i < 4; i++) {
    const [x1, y1] = quad[i];
    const [x2, y2] = quad[(i + 1) % 4];
    a += x1 * y2 - x2 * y1;
  }
  return Math.abs(a) / 2;
}

function quadSides(quad) {
  const dist = ([ax, ay], [bx, by]) => Math.hypot(ax - bx, ay - by);
  const w = (dist(quad[0], quad[1]) + dist(quad[2], quad[3])) / 2;
  const h = (dist(quad[1], quad[2]) + dist(quad[3], quad[0])) / 2;
  return [w, h];
}

/**
 * Find the card's four corners in a photo, or null when nothing plausible is
 * there. Mirrors detect.find_card_quad's rules (area, side length, aspect),
 * but works on an Otsu mask and its extreme points instead of Canny contours,
 * which keeps the browser version small.
 */
export function findCardQuad(img, opts = {}) {
  const { minAreaRatio = 0.06 } = opts;
  const maxSide = 480;
  const scale = Math.min(1, maxSide / img.width);
  const small = scale < 1 ? resizeNearest(img, Math.round(img.width * scale), Math.round(img.height * scale)) : img;
  const gray = boxBlur(toGray(small), 2);
  const t = otsu(gray);
  const imgArea = gray.width * gray.height;

  let best = null;
  for (const polarity of [1, -1]) {
    const mask = new Uint8Array(gray.data.length);
    for (let i = 0; i < mask.length; i++) {
      mask[i] = polarity > 0 ? (gray.data[i] > t ? 1 : 0) : gray.data[i] < t ? 1 : 0;
    }
    const comp = largestComponent(mask, gray.width, gray.height);
    if (!comp || comp.count < imgArea * minAreaRatio) continue;
    const quad = comp.quad;
    const area = quadArea(quad);
    const [w, h] = quadSides(quad);
    if (Math.min(w, h) < 20) continue;
    if (area < imgArea * minAreaRatio || area > imgArea * 0.98) continue;
    const ratio = Math.max(w, h) / Math.min(w, h);
    if (ratio < 1.1 || ratio > 2.6) continue;
    if (!best || comp.count > best.count) best = { quad, count: comp.count };
  }
  if (!best) return null;
  const inv = 1 / (scale < 1 ? scale : 1);
  return {
    quad: best.quad.map(([x, y]) => [x * inv, y * inv]),
    areaRatio: quadArea(best.quad) / imgArea,
    source: "mask",
  };
}

function largestComponent(mask, width, height) {
  const seen = new Uint8Array(mask.length);
  let best = null;
  const stack = [];
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || seen[start]) continue;
    stack.length = 0;
    stack.push(start);
    seen[start] = 1;
    let count = 0;
    let minSum = Infinity;
    let maxSum = -Infinity;
    let minDiff = Infinity;
    let maxDiff = -Infinity;
    let pMinSum = null;
    let pMaxSum = null;
    let pMinDiff = null;
    let pMaxDiff = null;
    while (stack.length) {
      const idx = stack.pop();
      const x = idx % width;
      const y = (idx - x) / width;
      count++;
      const sum = x + y;
      const diff = y - x;
      if (sum < minSum) { minSum = sum; pMinSum = [x, y]; }
      if (sum > maxSum) { maxSum = sum; pMaxSum = [x, y]; }
      if (diff < minDiff) { minDiff = diff; pMinDiff = [x, y]; }
      if (diff > maxDiff) { maxDiff = diff; pMaxDiff = [x, y]; }
      if (x > 0 && mask[idx - 1] && !seen[idx - 1]) { seen[idx - 1] = 1; stack.push(idx - 1); }
      if (x < width - 1 && mask[idx + 1] && !seen[idx + 1]) { seen[idx + 1] = 1; stack.push(idx + 1); }
      if (y > 0 && mask[idx - width] && !seen[idx - width]) { seen[idx - width] = 1; stack.push(idx - width); }
      if (y < height - 1 && mask[idx + width] && !seen[idx + width]) { seen[idx + width] = 1; stack.push(idx + width); }
    }
    if (!best || count > best.count) {
      const pts = [pMinSum, pMinDiff, pMaxSum, pMaxDiff].filter(Boolean);
      if (pts.length === 4) best = { count, quad: orderQuad(pts) };
    }
  }
  return best;
}

export function resizeNearest(img, width, height) {
  const out = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const sy = Math.min(img.height - 1, Math.floor((y * img.height) / height));
    for (let x = 0; x < width; x++) {
      const sx = Math.min(img.width - 1, Math.floor((x * img.width) / width));
      const s = (sy * img.width + sx) * 4;
      const d = (y * width + x) * 4;
      out[d] = img.data[s];
      out[d + 1] = img.data[s + 1];
      out[d + 2] = img.data[s + 2];
      out[d + 3] = img.data[s + 3];
    }
  }
  return { data: out, width, height };
}

export function resizeBilinear(img, width, height) {
  const out = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const fy = ((y + 0.5) * img.height) / height - 0.5;
    const y0 = Math.max(0, Math.floor(fy));
    const y1 = Math.min(img.height - 1, y0 + 1);
    const wy = Math.min(1, Math.max(0, fy - y0));
    for (let x = 0; x < width; x++) {
      const fx = ((x + 0.5) * img.width) / width - 0.5;
      const x0 = Math.max(0, Math.floor(fx));
      const x1 = Math.min(img.width - 1, x0 + 1);
      const wx = Math.min(1, Math.max(0, fx - x0));
      const d = (y * width + x) * 4;
      for (let c = 0; c < 4; c++) {
        const p00 = img.data[(y0 * img.width + x0) * 4 + c];
        const p10 = img.data[(y0 * img.width + x1) * 4 + c];
        const p01 = img.data[(y1 * img.width + x0) * 4 + c];
        const p11 = img.data[(y1 * img.width + x1) * 4 + c];
        out[d + c] = p00 * (1 - wx) * (1 - wy) + p10 * wx * (1 - wy) + p01 * (1 - wx) * wy + p11 * wx * wy;
      }
    }
  }
  return { data: out, width, height };
}

function solveLinear(A, b) {
  const n = b.length;
  const m = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(m[r][col]) > Math.abs(m[pivot][col])) pivot = r;
    if (Math.abs(m[pivot][col]) < 1e-12) return null;
    [m[col], m[pivot]] = [m[pivot], m[col]];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = m[r][col] / m[col][col];
      for (let c = col; c <= n; c++) m[r][c] -= f * m[col][c];
    }
  }
  return m.map((row, i) => row[n] / row[i]);
}

/** Homography from the destination rectangle back to the source quad. */
export function inverseHomography(quad, outW, outH) {
  const dst = [[0, 0], [outW, 0], [outW, outH], [0, outH]];
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = dst[i];
    const [sx, sy] = quad[i];
    A.push([x, y, 1, 0, 0, 0, -x * sx, -y * sx]);
    b.push(sx);
    A.push([0, 0, 0, x, y, 1, -x * sy, -y * sy]);
    b.push(sy);
  }
  return solveLinear(A, b);
}

/** Perspective-correct the card into a straight outW x outH image. */
export function warpCard(img, quad, outW = 1000, outH = 630) {
  const h = inverseHomography(quad, outW, outH);
  const out = new Uint8ClampedArray(outW * outH * 4);
  if (!h) return resizeBilinear(img, outW, outH);
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const den = h[6] * x + h[7] * y + 1;
      const sx = (h[0] * x + h[1] * y + h[2]) / den;
      const sy = (h[3] * x + h[4] * y + h[5]) / den;
      const d = (y * outW + x) * 4;
      if (sx < 0 || sy < 0 || sx >= img.width - 1 || sy >= img.height - 1) {
        out[d] = out[d + 1] = out[d + 2] = 255;
        out[d + 3] = 255;
        continue;
      }
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const wx = sx - x0;
      const wy = sy - y0;
      for (let c = 0; c < 4; c++) {
        const p00 = img.data[(y0 * img.width + x0) * 4 + c];
        const p10 = img.data[(y0 * img.width + x0 + 1) * 4 + c];
        const p01 = img.data[((y0 + 1) * img.width + x0) * 4 + c];
        const p11 = img.data[((y0 + 1) * img.width + x0 + 1) * 4 + c];
        out[d + c] = p00 * (1 - wx) * (1 - wy) + p10 * wx * (1 - wy) + p01 * (1 - wx) * wy + p11 * wx * wy;
      }
    }
  }
  return { data: out, width: outW, height: outH };
}

/** Rotate by 90, 180 or 270 degrees clockwise. */
export function rotateImage(img, degrees) {
  const deg = ((degrees % 360) + 360) % 360;
  if (deg === 0) return img;
  const { width, height, data } = img;
  if (deg === 180) {
    const out = new Uint8ClampedArray(data.length);
    for (let i = 0, j = data.length - 4; i < data.length; i += 4, j -= 4) {
      out[i] = data[j];
      out[i + 1] = data[j + 1];
      out[i + 2] = data[j + 2];
      out[i + 3] = data[j + 3];
    }
    return { data: out, width, height };
  }
  const out = new Uint8ClampedArray(data.length);
  const nw = height;
  const nh = width;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const s = (y * width + x) * 4;
      const nx = deg === 90 ? height - 1 - y : y;
      const ny = deg === 90 ? x : width - 1 - x;
      const d = (ny * nw + nx) * 4;
      out[d] = data[s];
      out[d + 1] = data[s + 1];
      out[d + 2] = data[s + 2];
      out[d + 3] = data[s + 3];
    }
  }
  return { data: out, width: nw, height: nh };
}

export function cropImage(img, x, y, w, h) {
  const x0 = Math.max(0, Math.floor(x));
  const y0 = Math.max(0, Math.floor(y));
  const x1 = Math.min(img.width, Math.ceil(x + w));
  const y1 = Math.min(img.height, Math.ceil(y + h));
  const cw = Math.max(1, x1 - x0);
  const ch = Math.max(1, y1 - y0);
  const out = new Uint8ClampedArray(cw * ch * 4);
  for (let row = 0; row < ch; row++) {
    const src = ((y0 + row) * img.width + x0) * 4;
    out.set(img.data.subarray(src, src + cw * 4), row * cw * 4);
  }
  return { data: out, width: cw, height: ch };
}

/** Grey, contrast-stretched copy: what the refine pass reads. */
export function enhanceForOcr(img) {
  const gray = toGray(img);
  let lo = 255;
  let hi = 0;
  for (const v of gray.data) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const span = Math.max(1, hi - lo);
  const out = new Uint8ClampedArray(gray.data.length * 4);
  for (let i = 0, p = 0; i < gray.data.length; i++, p += 4) {
    const v = Math.round(((gray.data[i] - lo) * 255) / span);
    out[p] = out[p + 1] = out[p + 2] = v;
    out[p + 3] = 255;
  }
  return { data: out, width: gray.width, height: gray.height };
}

/**
 * The row that most likely carries the national ID number, with padding.
 * Used by the digit refine pass when the whole-card read lost the number.
 */
export function idRowBox(lines, padRatio = 0.35) {
  const rows = clusterRows(lines);
  let best = null;
  for (const row of rows) {
    const digits = digitsOnly(row.text).length;
    const hasLabel = /الرقم\s*القوم/.test(normalizeAr(row.text));
    const score = digits + (hasLabel ? 6 : 0);
    if (!best || score > best.score) best = { score, row };
  }
  if (!best || best.score < 4) return null;
  const box = best.row.lines.reduce(
    (acc, l) => [
      Math.min(acc[0], l.box[0]),
      Math.min(acc[1], l.box[1]),
      Math.max(acc[2], l.box[0] + l.box[2]),
      Math.max(acc[3], l.box[1] + l.box[3]),
    ],
    [Infinity, Infinity, -Infinity, -Infinity]
  );
  const pad = Math.max((box[3] - box[1]) * padRatio, 8);
  return { x: box[0] - pad, y: box[1] - pad, w: box[2] - box[0] + pad * 2, h: box[3] - box[1] + pad * 2 };
}

/* ------------------------------------------------------------------ *
 * the OCR recipe, shared by the page and the measuring script
 * ------------------------------------------------------------------ */

export const OCR = {
  lang: "ara",
  /** whole-card pass */
  card: { tessedit_pageseg_mode: "6" },
  /** digit-only pass on one crop */
  digits: {
    tessedit_pageseg_mode: "7",
    tessedit_char_whitelist: "٠١٢٣٤٥٦٧٨٩0123456789",
  },
  cardWidth: 1000,
  cardHeight: 630,
  /** below this text score the page tries the card upside down */
  rotateRetryBelow: 400,
};
