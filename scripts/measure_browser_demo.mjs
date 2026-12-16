#!/usr/bin/env node
/**
 * measure_browser_demo.mjs -- measure the browser demo, on the same photos and
 * with the same scoring rules as scripts/benchmark.py.
 *
 * It imports docs/demo-core.js (the exact module the page uses) and drives the
 * same tesseract.js recipe the page uses, so the number it prints is the number
 * the demo actually earns -- not an estimate and not the local ensemble's.
 *
 *   npm install tesseract.js@5 pngjs jpeg-js
 *   node scripts/measure_browser_demo.mjs --samples /tmp/gen --cards 2
 *
 * Output: benchmarks/browser-demo-results.json plus a printed table.
 */
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { PNG } from "pngjs";
import jpeg from "jpeg-js";
import * as core from "../docs/demo-core.js";

const require = createRequire(import.meta.url);
const { createWorker } = require("tesseract.js");

const args = process.argv.slice(2);
const argOf = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};

const SAMPLES = argOf("samples", "data/samples");
const CARDS = Number(argOf("cards", "2"));
const AUGS = argOf("augs", "clean,skew,lowlight").split(",");
const OUT = argOf("out", "benchmarks/browser-demo-results.json");

const SIDE_FIELDS = {
  front: ["name", "address", "national_id", "birth_date", "governorate", "gender"],
  back: ["address", "marital_status", "religion", "profession"],
};

function decode(file) {
  const buf = fs.readFileSync(file);
  if (file.toLowerCase().endsWith(".png")) {
    const png = PNG.sync.read(buf);
    return { data: new Uint8ClampedArray(png.data), width: png.width, height: png.height };
  }
  const img = jpeg.decode(buf, { useTArray: true, formatAsRGBA: true });
  return { data: new Uint8ClampedArray(img.data), width: img.width, height: img.height };
}

function toPngBuffer(img) {
  const png = new PNG({ width: img.width, height: img.height });
  png.data = Buffer.from(img.data);
  return PNG.sync.write(png);
}

/** The demo's own flow: detect, warp, read, retry upside down, refine digits. */
async function readCard(worker, photo) {
  let card;
  let detection = "none";
  const found = core.findCardQuad(photo);
  if (found) {
    detection = "mask";
    const q = found.quad;
    const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    const w = (dist(q[0], q[1]) + dist(q[2], q[3])) / 2;
    const h = (dist(q[1], q[2]) + dist(q[3], q[0])) / 2;
    if (h > w) {
      const tall = core.warpCard(photo, q, core.OCR.cardHeight, core.OCR.cardWidth);
      card = core.rotateImage(tall, 90);
    } else {
      card = core.warpCard(photo, q, core.OCR.cardWidth, core.OCR.cardHeight);
    }
  } else {
    const scale = Math.min(1, 1400 / Math.max(photo.width, photo.height));
    card = scale < 1
      ? core.resizeBilinear(photo, Math.round(photo.width * scale), Math.round(photo.height * scale))
      : photo;
  }

  await worker.setParameters({ tessedit_pageseg_mode: "3", tessedit_char_whitelist: "" });
  const linesOf = (page) => (page.lines || [])
    .map((l) => ({
      text: String(l.text || "").replace(/\s+/g, " ").trim(),
      conf: l.confidence || 0,
      box: [l.bbox.x0, l.bbox.y0, l.bbox.x1 - l.bbox.x0, l.bbox.y1 - l.bbox.y0],
    }))
    .filter((l) => l.text.length > 0);

  const first = linesOf((await worker.recognize(toPngBuffer(card), {}, { blocks: true })).data);
  let lines = first;
  let rotation = 0;
  let score = core.scoreLines(first);
  if (score < core.OCR.rotateRetryBelow) {
    const flipped = core.rotateImage(card, 180);
    const second = linesOf((await worker.recognize(toPngBuffer(flipped), {}, { blocks: true })).data);
    if (core.scoreLines(second) > score) {
      lines = second;
      rotation = 180;
    }
  }

  const side = core.guessSide(lines);
  const result = core.buildResult(lines, side, { quadFound: Boolean(found), detection });

  if (!result.national_id || !result.national_id.valid) {
    const box = core.idRowBox(lines);
    if (box) {
      const crop = core.cropImage(card, box.x, box.y, box.w, box.h);
      const big = core.resizeBilinear(crop, crop.width * 3, crop.height * 3);
      const prepared = core.enhanceForOcr(big);
      await worker.setParameters(core.OCR.digits);
      const page = (await worker.recognize(toPngBuffer(prepared), {}, { blocks: true })).data;
      await worker.setParameters({ tessedit_pageseg_mode: "3", tessedit_char_whitelist: "" });
      const digits = core.digitsOnly(page.text || "");
      const repaired = core.best14(digits);
      if (repaired.digits) {
        const parsed = core.parseNationalId(repaired.digits);
        result.fields.national_id = {
          value: repaired.digits,
          confidence: page.confidence || 0,
          method: "refine-digits",
          raw: digits,
        };
        result.national_id = parsed;
        result.quality.refined_fields = ["national_id"];
      }
    }
  }
  return { result, side, detection, rotation, lines };
}

function truthFor(entry) {
  const truth = { ...entry.fields };
  if (truth.national_id) {
    const parsed = core.parseNationalId(truth.national_id);
    truth.birth_date = parsed.birth_date;
    truth.governorate = parsed.governorate_ar;
    truth.gender = parsed.gender;
  }
  const keep = SIDE_FIELDS[entry.side] || [];
  return Object.fromEntries(Object.entries(truth).filter(([k]) => keep.includes(k)));
}

function scoreFields(result, truth) {
  const got = {};
  for (const [k, v] of Object.entries(result.fields)) got[k] = v.value;
  const id = result.national_id;
  if (id && id.valid) {
    got.birth_date = id.birth_date;
    got.governorate = id.governorate_ar;
    got.gender = id.gender;
  }
  const out = {};
  for (const [key, want] of Object.entries(truth)) {
    if (want === null || want === "") continue;
    const value = got[key];
    if (value === null || value === undefined || value === "") out[key] = false;
    else if (key === "national_id") out[key] = core.normalizeAr(value) === core.normalizeAr(want);
    else if (key === "gender") out[key] = String(value).trim().toLowerCase() === String(want).trim().toLowerCase();
    else out[key] = core.normalizeAr(value, true) === core.normalizeAr(want, true);
  }
  return out;
}

(async () => {
  const labels = JSON.parse(fs.readFileSync(path.join(SAMPLES, "labels.json"), "utf8"));
  const wanted = [];
  for (let i = 0; i < CARDS; i++) {
    for (const side of ["front", "back"]) {
      for (const aug of AUGS) {
        const image = `${side}_0${i}_${aug}.jpg`;
        const entry = labels.find((l) => l.image === image);
        if (entry && fs.existsSync(path.join(SAMPLES, image))) wanted.push(entry);
      }
    }
  }
  console.log(`measuring ${wanted.length} photos from ${SAMPLES}`);

  const worker = await createWorker(core.OCR.lang, 1, { logger: () => {} });
  const records = [];
  const perField = {};
  for (const entry of wanted) {
    const t0 = Date.now();
    const photo = decode(path.join(SAMPLES, entry.image));
    const { result, side, detection, rotation, lines } = await readCard(worker, photo);
    const seconds = (Date.now() - t0) / 1000;
    const scored = scoreFields(result, truthFor(entry));
    for (const [k, ok] of Object.entries(scored)) (perField[k] ||= []).push(ok);
    const good = Object.values(scored).filter(Boolean).length;
    console.log(
      `  ${entry.image.padEnd(26)} ${seconds.toFixed(1)}s  ${good}/${Object.keys(scored).length}` +
        `  side=${side} detect=${detection} rot=${rotation} lines=${lines.length}`
    );
    records.push({
      image: entry.image,
      side,
      augmentation: entry.augmentation,
      seconds: Math.round(seconds * 10) / 10,
      detection,
      rotation,
      scored,
      fields: Object.fromEntries(Object.entries(result.fields).map(([k, v]) => [k, v.value])),
      reasons: result.reasons,
    });
  }
  await worker.terminate();

  const total = Object.values(perField).flat();
  const overall = (100 * total.filter(Boolean).length) / total.length;
  const fields = {};
  for (const [k, v] of Object.entries(perField)) {
    fields[k] = { accuracy: Math.round((1000 * v.filter(Boolean).length) / v.length) / 10, n: v.length };
  }
  const times = records.map((r) => r.seconds).sort((a, b) => a - b);
  const summary = {
    engine: "tesseract.js 5 (Arabic traineddata), browser demo pipeline",
    photos: records.length,
    overall_accuracy: Math.round(overall * 10) / 10,
    readings: total.length,
    readings_exact: total.filter(Boolean).length,
    median_seconds: times[Math.floor(times.length / 2)],
    fields,
    images: records,
  };
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, JSON.stringify(summary, null, 1), "utf8");

  console.log(`\noverall ${summary.overall_accuracy}%  (${summary.readings_exact}/${summary.readings} readings exact, ${records.length} photos, median ${summary.median_seconds}s)`);
  for (const [k, v] of Object.entries(fields)) {
    console.log(`  ${k.padEnd(15)} ${String(v.accuracy).padStart(5)}%  (n=${v.n})`);
  }
  console.log(`\nwrote ${OUT}`);
})().catch((err) => {
  console.error("failed:", err && err.stack ? err.stack : err);
  process.exit(1);
});
