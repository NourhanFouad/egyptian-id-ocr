/**
 * app.js -- the page wiring: photo in, structured fields out, all in this tab.
 *
 * The OCR engine is tesseract.js (Tesseract compiled to WebAssembly) running in
 * a Web Worker, with the Arabic traineddata. The image is handed to the worker
 * as pixels from a canvas; it is never sent anywhere. There is no fetch of the
 * photo, no analytics, no storage: the only network requests this page makes are
 * the downloads of the engine and the language data from the CDN.
 */
import Tesseract from "https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/tesseract.esm.min.js";
import * as core from "./demo-core.js?v=3";

// the ESM build exports the namespace as default, not named exports
const { createWorker } = Tesseract;

const CDN = "https://cdn.jsdelivr.net/npm";
const LANGS = "https://tessdata.projectnaptha.com/4.0.0";

const el = (id) => document.getElementById(id);
const state = {
  worker: null,
  busy: false,
  lastRequests: [],
};

/* ---------------------------------------------------------------- worker */

function progressText(m) {
  if (m.status === "loading tesseract core") return "تحميل محرك القراءة";
  if (m.status === "initializing tesseract") return "تشغيل المحرك";
  if (m.status === "loading language traineddata") return "تحميل بيانات اللغة العربية";
  if (m.status === "initializing api") return "تجهيز المحرك";
  if (m.status === "recognizing text") return "قراءة النص";
  return m.status || "";
}

async function getWorker() {
  if (state.worker) return state.worker;
  const worker = await createWorker(core.OCR.lang, 1, {
    workerPath: `${CDN}/tesseract.js@5.1.1/dist/worker.min.js`,
    corePath: `${CDN}/tesseract.js-core@5.1.1`,
    langPath: LANGS,
    logger: (m) => {
      const label = progressText(m);
      if (label && typeof m.progress === "number") {
        setStatus(`${label} ${Math.round(m.progress * 100)}%`);
      }
    },
  });
  state.worker = worker;
  return worker;
}

/* ---------------------------------------------------------------- pixels */

function imageDataOf(img, maxSide = 1600) {
  const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
  const w = Math.round(img.width * scale);
  const h = Math.round(img.height * scale);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;
  return { data: new Uint8ClampedArray(data), width: w, height: h };
}

function toCanvas(img) {
  const canvas = document.createElement("canvas");
  canvas.width = img.width;
  canvas.height = img.height;
  canvas.getContext("2d").putImageData(new ImageData(img.data, img.width, img.height), 0, 0);
  return canvas;
}

function loadFile(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("could not read that image"));
    };
    img.src = url;
  });
}

/* ---------------------------------------------------------------- OCR */

function linesOf(page) {
  return (page.lines || [])
    .map((line) => ({
      text: String(line.text || "").replace(/\s+/g, " ").trim(),
      conf: typeof line.confidence === "number" ? line.confidence : 0,
      box: [line.bbox.x0, line.bbox.y0, line.bbox.x1 - line.bbox.x0, line.bbox.y1 - line.bbox.y0],
    }))
    .filter((line) => line.text.length > 0);
}

async function readCard(worker, card) {
  const canvas = toCanvas(card);
  await worker.setParameters({ tessedit_pageseg_mode: "3", tessedit_char_whitelist: "" });
  const first = linesOf((await worker.recognize(canvas, {}, { blocks: true })).data);
  let best = { lines: first, rotation: 0, score: core.scoreLines(first) };
  if (best.score < core.OCR.rotateRetryBelow) {
    const flipped = core.rotateImage(card, 180);
    const second = linesOf((await worker.recognize(toCanvas(flipped), {}, { blocks: true })).data);
    const score = core.scoreLines(second);
    if (score > best.score) best = { lines: second, rotation: 180, score };
  }
  return best;
}

async function refineDigits(worker, card, lines) {
  const box = core.idRowBox(lines);
  if (!box) return null;
  const crop = core.cropImage(card, box.x, box.y, box.w, box.h);
  const big = core.resizeBilinear(crop, crop.width * 3, crop.height * 3);
  const prepared = core.enhanceForOcr(big);
  await worker.setParameters(core.OCR.digits);
  const page = (await worker.recognize(toCanvas(prepared), {}, { blocks: true })).data;
  await worker.setParameters({ tessedit_pageseg_mode: "3", tessedit_char_whitelist: "" });
  const digits = core.digitsOnly(page.text || "");
  const confidence = typeof page.confidence === "number" ? page.confidence : 0;
  if (digits.length < 12) return null;
  const repaired = core.best14(digits);
  if (!repaired.digits) return null;
  const parsed = core.parseNationalId(repaired.digits);
  return { digits: repaired.digits, parsed, confidence, repaired: repaired.repaired };
}

/* ---------------------------------------------------------------- render */

const FIELD_LABELS = {
  name: ["الاسم", "Full name"],
  address: ["العنوان", "Address"],
  national_id: ["الرقم القومي", "National ID"],
  birth_place: ["محل الميلاد", "Birth place"],
  marital_status: ["الحالة الاجتماعية", "Marital status"],
  religion: ["الديانة", "Religion"],
  profession: ["الوظيفة", "Profession"],
  issue_office: ["جهة الإصدار", "Issue office"],
};

const GENDER = { male: ["ذكر", "male"], female: ["أنثى", "female"] };

const REASON_TEXT = [
  [/^card edges not found/, "حواف البطاقة مش واضحة، فاتقرت الصورة كلها"],
  [/^no text was found/, "مفيش نص ظاهر في الصورة"],
  [/^text is too faint \(mean confidence ([\d.]+)\)/, (m) => `النص باهت (متوسط الثقة ${Math.round(Number(m[1]))}%)`],
  [/^required field '([a-z_]+)' not found/, (m) => `حقل مطلوب مش مقروء: ${(FIELD_LABELS[m[1]] || [m[1]])[0]}`],
  [/^national ID: no 14-digit run found/, "الرقم القومي: مفيش ١٤ رقم متصلين"],
  [/^national ID: (.*)$/, (m) => `الرقم القومي: ${m[1]}`],
];

function reasonText(reason) {
  for (const [pattern, out] of REASON_TEXT) {
    const m = reason.match(pattern);
    if (m) return typeof out === "function" ? out(m) : out;
  }
  return reason;
}

function setStatus(text) {
  const node = el("statusText") || el("status");
  if (node) node.textContent = text || "";
}

function confClass(conf) {
  if (conf >= 80) return "high";
  if (conf >= 55) return "mid";
  return "low";
}

function renderResult(result, card, meta) {
  const host = el("result");
  host.hidden = false;

  const banner = el("verdict");
  const idOnly =
    result.reasons.length > 0 && result.reasons.every((r) => r.startsWith("national ID"));
  if (result.needs_better_photo && idOnly) {
    banner.className = "verdict warn";
    banner.innerHTML =
      '<strong>الحقول اتقرت، والرقم القومي لأ</strong><span>المحرك اللي شغال في المتصفح مابيقراش الأرقام العربية (٠١٢٣) اللي الرقم مطبوع بيها، فمش بندّي تاريخ ميلاد ولا محافظة بدل ما نخمّن. النسخة المحلية بتقراه بـ EasyOCR.</span>';
  } else if (result.needs_better_photo) {
    banner.className = "verdict warn";
    banner.innerHTML =
      '<strong>الصورة مش واضحة كفاية</strong><span>الحقول اللي تحت اتقرت، والباقي سابه فاضي بدل ما يخمّن.</span>';
  } else {
    banner.className = "verdict ok";
    banner.innerHTML = "<strong>القراءة كاملة</strong><span>كل الحقول المطلوبة اتقرت.</span>";
  }

  const reasons = el("reasons");
  reasons.innerHTML = "";
  if (result.reasons.length) {
    const ul = document.createElement("ul");
    for (const reason of result.reasons) {
      const li = document.createElement("li");
      li.textContent = reasonText(reason);
      ul.appendChild(li);
    }
    reasons.appendChild(ul);
  }

  // corrected card
  const canvas = el("card");
  canvas.width = card.width;
  canvas.height = card.height;
  canvas.getContext("2d").putImageData(new ImageData(card.data, card.width, card.height), 0, 0);
  el("cardCaption").textContent = meta.detection === "mask"
    ? `اتقصت من الصورة واتعدلت (${card.width}×${card.height}) — دوران ${meta.rotation}°`
    : `مفيش حواف واضحة للبطاقة، فاتقرت الصورة كلها — دوران ${meta.rotation}°`;

  // fields
  const table = el("fields");
  table.innerHTML = "";
  const order = ["name", "national_id", "address", "birth_place", "marital_status", "religion", "profession", "issue_office"];
  for (const key of order) {
    const field = result.fields[key];
    if (!field || !field.value) continue;
    // a 9-digit "number" is not a national ID: show the miss in the derived
    // panel instead of passing a wrong value off as a field
    if (key === "national_id" && core.digitsOnly(field.value).length !== 14) continue;
    const [ar, en] = FIELD_LABELS[key] || [key, key];
    const row = document.createElement("div");
    row.className = "field";
    const conf = Math.round(field.confidence);
    row.innerHTML = `
      <div class="fhead"><span class="flabel">${ar}<em>${en}</em></span>
        <span class="conf ${confClass(conf)}">${conf}%</span></div>
      <div class="fvalue"></div>
      <div class="bar"><i style="width:${Math.max(4, Math.min(100, conf))}%"></i></div>`;
    row.querySelector(".fvalue").textContent = field.value;
    table.appendChild(row);
  }
  if (!table.children.length) {
    table.innerHTML = '<p class="muted">مفيش أي حقل اتقرأ. جرّب صورة أوضح أو قريبة أكتر.</p>';
  }

  // derived from the 14 digits
  const id = result.national_id;
  const derived = el("derived");
  derived.innerHTML = "";
  if (id && id.digits) {
    const rows = [
      ["الرقم", id.digits],
      ["سنة الميلاد", id.birth_date || "—"],
      ["المحافظة", id.governorate_ar ? `${id.governorate_ar} (${id.governorate_code})` : "—"],
      ["النوع", id.gender ? GENDER[id.gender][0] : "—"],
      ["صالح", id.valid ? "أيوه" : "لأ: " + id.reasons.join("؛ ")],
    ];
    for (const [k, v] of rows) {
      const row = document.createElement("div");
      row.className = "drow";
      row.innerHTML = `<span>${k}</span><b></b>`;
      row.querySelector("b").textContent = v;
      derived.appendChild(row);
    }
  } else {
    const rawId = result.fields.national_id && result.fields.national_id.value;
    const found = rawId ? core.digitsOnly(rawId) : "";
    if (result.side === "back" && !found) {
      derived.innerHTML = '<p class="muted">دي ضهر البطاقة: الرقم القومي مطبوع على الوش، فمفيش منه تاريخ ميلاد ولا محافظة هنا.</p>';
    } else if (found) {
      derived.innerHTML = `<p class="muted">الرقم القومي ماقراش كامل: المحرك لقى ${found.length} أرقام بس (${found}). ١٤ رقم مطلوبين عشان نطلع تاريخ الميلاد والمحافظة.</p>`;
    } else {
      derived.innerHTML = '<p class="muted">الرقم القومي ماقراش، فمفيش تاريخ ميلاد ولا محافظة.</p>';
    }
  }

  // raw lines, for anyone who wants to check the OCR
  const raw = el("raw");
  raw.innerHTML = "";
  for (const line of meta.lines) {
    const div = document.createElement("div");
    div.className = "rawline";
    div.innerHTML = `<span class="conf ${confClass(line.conf)}">${Math.round(line.conf)}%</span>`;
    const text = document.createElement("span");
    text.textContent = line.text;
    div.appendChild(text);
    raw.appendChild(div);
  }
}

function resetView() {
  el("result").hidden = true;
  el("verdict").className = "verdict";
  el("fields").innerHTML = "";
  el("derived").innerHTML = "";
  el("raw").innerHTML = "";
  el("reasons").innerHTML = "";
}

/* ---------------------------------------------------------------- flow */

async function run(source) {
  if (state.busy) return;
  state.busy = true;
  el("spinner").hidden = false;
  resetView();
  const started = performance.now();
  try {
    setStatus("تحميل المحرك…");
    const worker = await getWorker();

    setStatus("قراءة الصورة…");
    const img = source instanceof Blob ? await loadFile(source) : source;
    const photo = imageDataOf(img);

    let card;
    let detection = "none";
    const found = core.findCardQuad(photo);
    if (found) {
      detection = "mask";
      const q = found.quad;
      const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
      const sideW = (dist(q[0], q[1]) + dist(q[2], q[3])) / 2;
      const sideH = (dist(q[1], q[2]) + dist(q[3], q[0])) / 2;
      if (sideH > sideW) {
        // the card is sideways in the photo: warp tall, then turn it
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

    setStatus("قراءة النص…");
    const read = await readCard(worker, card);
    const lines = read.lines;
    const side = core.guessSide(lines);
    const result = core.buildResult(lines, side, { quadFound: Boolean(found), detection });

    // the 14 digits get a second, digit-only pass from their own crop
    const refined = [];
    if (!result.national_id || !result.national_id.valid) {
      setStatus("إعادة قراءة الرقم القومي…");
      const again = await refineDigits(worker, card, lines);
      if (again) {
        result.fields.national_id = {
          value: again.digits,
          confidence: again.confidence,
          method: "refine-digits",
          raw: again.digits,
        };
        result.national_id = again.parsed;
        result.reasons = result.reasons.filter((r) => !r.startsWith("national ID"));
        if (!again.parsed.valid) {
          result.reasons.push(`national ID: ${again.parsed.reasons.join("; ")}`);
        }
        refined.push("national_id");
        result.quality.refined_fields = refined;
        result.needs_better_photo = result.reasons.length > 0;
      }
    }

    result.side = side;
    result.quality.seconds = Math.round((performance.now() - started) / 100) / 10;
    renderResult(result, card, { detection, rotation: read.rotation, lines });
    setStatus(`خلصت في ${result.quality.seconds} ثانية`);
    window.__lastResult = result; // for the checks in the console, not used by the UI
  } catch (err) {
    setStatus("حصل خطأ: " + (err && err.message ? err.message : String(err)));
  } finally {
    state.busy = false;
    el("spinner").hidden = true;
  }
}

/* ---------------------------------------------------------------- wiring */

el("file").addEventListener("change", (event) => {
  const file = event.target.files && event.target.files[0];
  if (file) run(file);
  event.target.value = "";
});

el("camera").addEventListener("change", (event) => {
  const file = event.target.files && event.target.files[0];
  if (file) run(file);
  event.target.value = "";
});

for (const button of document.querySelectorAll("[data-sample]")) {
  button.addEventListener("click", async () => {
    const url = button.getAttribute("data-sample");
    setStatus("تحميل البطاقة التجريبية…");
    const img = new Image();
    img.src = url;
    await img.decode();
    run(img);
  });
}

el("netcheck").addEventListener("click", () => {
  const entries = performance.getEntriesByType("resource").map((e) => e.name);
  const box = el("netlist");
  box.innerHTML = "";
  const lines = entries.length ? entries : ["(لسه مفيش أي طلب شبكة)"];
  for (const name of lines) {
    const div = document.createElement("div");
    div.className = "rawline";
    div.textContent = name.replace(/^https:\/\//, "");
    box.appendChild(div);
  }
  el("netcount").textContent = String(entries.length);
});
