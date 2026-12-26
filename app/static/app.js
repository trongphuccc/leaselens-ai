"use strict";

const $ = (id) => document.getElementById(id);

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const SEVERITIES = ["low", "medium", "high"];
const SEVERITY_TAGS = { low: "LOW", medium: "MED", high: "HIGH" };
const RISKS = { FAIR: "FAIR", CAUTION: "CAUTION", HIGH_RISK: "HIGH RISK" };
const MODES = { rag: "Hybrid RAG", no_rag: "No-RAG Baseline" };
const PII_LABELS = { CCCD: ["CCCD", "CCCD"], PHONE: ["PHONE", "PHONE"], BANK_ACCOUNT: ["BANK", "BANK"], EMAIL: ["EMAIL", "EMAIL"], NAME: ["NAME", "NAMES"] };

const CATEGORIES = {
  UNFAIR_DEPOSIT_FORFEITURE: "Mất cọc vô lý",
  ARBITRARY_LANDLORD_TERMINATION: "Chủ nhà tự ý chấm dứt hợp đồng",
  NO_NOTICE_RENT_INCREASE: "Tăng giá không báo trước",
  NORMAL_WEAR_DEDUCTION: "Trừ tiền hao mòn tự nhiên",
  EXCESSIVE_UTILITY_MARKUP: "Giá điện, nước cao hơn quy định",
  LANDLORD_UNANNOUNCED_ENTRY: "Chủ nhà tự ý vào phòng",
  RESIDENCE_REGISTRATION_BAN: "Cấm đăng ký tạm trú",
  HIDDEN_OR_UNFAIR_PENALTY: "Phạt ẩn hoặc bất hợp lý",
  VALID_STANDARD_CLAUSE: "Điều khoản hợp lệ",
};

// Verifier status -> [short label, what it means]
const CITATION_STATUS = {
  verified: ["Verified", "The cited article matches this excerpt."],
  wrong_law_version: ["Outdated", "This law or circular has been replaced by a newer one."],
  nonexistent_article: ["Unverified", "The law has no article with this number."],
  not_in_corpus: ["Unverified", "This article is not in the 25-excerpt corpus, so it could not be confirmed. Look it up before you rely on it."],
  unreadable_reference: ["Unverified", "The reference does not name one known law, year and article."],
  chunk_not_retrieved: ["Unverified", "The cited excerpt was not among those given to the model."],
  article_ref_mismatch: ["Unverified", "The article name does not match the cited excerpt."],
};

const SOURCES = {
  text: { privacy: "Names, CCCD, phone and account numbers are masked locally before the text is sent to Gemini." },
  pdf: {
    accept: "application/pdf,.pdf", types: ["application/pdf"], drop: "Drop a PDF here or choose a file", limits: "Selectable text / max 15 pages / 10 MB",
    wrongType: "Choose a PDF file, or switch to Upload Photo.",
    privacy: "The text is extracted and its PII masked locally, before anything is sent to Gemini.",
  },
  image: {
    accept: "image/png,image/jpeg,image/webp", types: ["image/png", "image/jpeg", "image/webp"], drop: "Drop a contract photo here or choose a file", limits: "PNG, JPG, WEBP / max 10 MB",
    wrongType: "Choose a PNG, JPG or WEBP image, or switch to Upload PDF.",
    privacy: "The original photo goes to Gemini Vision for transcription first. Cover ID numbers before you take the picture. PII is masked in the transcript.",
  },
};

const PIPELINE = [
  ["Input", "Pasted text, a PDF with selectable text, or a contract photo", "browser"],
  ["Local PII redactor", "Masks names, CCCD, phones, accounts and emails. Photos are transcribed first", "server"],
  ["Hybrid retriever", "BM25 and embeddings per clause, merged with RRF into 12 excerpts", "server + google api"],
  ["Gemini", "Reads photos, then audits the masked text against the excerpts", "google api"],
  ["Citation verifier", "Checks each cited article and clause in code, not with a model", "server"],
  ["Audit report", "Risk score, quoted clauses, law excerpts and counter-clauses", "browser"],
];

const PREVIEW_FILE = "/samples/sample_risky_lease.pdf";

// --- DOM helpers. Text always goes through text nodes, so contracts are never parsed as HTML. ---

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value !== null && value !== undefined) node.setAttribute(name, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

function icon(name) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  node.setAttribute("class", "icon");
  node.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`);
  node.append(use);
  return node;
}

const code = (text) => el("span", { class: "code" }, text);
const clauseNumber = (index) => String(index + 1).padStart(2, "0");
const linkButton = (label, onclick) => el("button", { type: "button", class: "link", onclick }, label);

function status(name) {
  const good = name === "verified";
  return el("span", { class: `status ${good ? "verified" : "unverified"}` }, icon(good ? "check" : "cross"), CITATION_STATUS[name][0]);
}

function copyButton(label, text) {
  const button = linkButton(label, async () => {
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Copy failed";
    }
    setTimeout(() => { button.textContent = label; }, 1800);
  });
  return button;
}

/** Bring a clause into view and outline it, so the eye finds it again after the jump. */
function jumpTo(target) {
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  target.scrollIntoView({ block: "center", behavior: still ? "auto" : "smooth" });
  target.focus({ preventScroll: true });
  target.animate([{ boxShadow: "0 0 0 2px var(--ink)" }, { boxShadow: "0 0 0 2px var(--ink)", offset: 0.6 }, { boxShadow: "0 0 0 2px transparent" }], 1600);
}

async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Cannot reach the LeaseLens server. Check that it is running.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new Error(body?.detail || `The server answered with an error (HTTP ${response.status}).`);
  return body;
}

// --- Tabs ---

const tabs = [...document.querySelectorAll("[role=tab]")];

function showTab(name) {
  const active = tabs.find((tab) => tab.getAttribute("aria-controls") === name) || tabs[0];
  for (const tab of tabs) {
    const selected = tab === active;
    tab.setAttribute("aria-selected", selected);
    tab.tabIndex = selected ? 0 : -1;
    $(tab.getAttribute("aria-controls")).hidden = !selected;
  }
  if (active.id === "tab-benchmark") loadBenchmark();
}

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener("click", () => { location.hash = tab.getAttribute("aria-controls"); });
  tab.addEventListener("keydown", (event) => {
    const target = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: -1 }[event.key];
    if (target === undefined) return;
    event.preventDefault();
    const next = tabs[(target + tabs.length) % tabs.length];
    next.focus();
    next.click();
  });
}
window.addEventListener("hashchange", () => {
  showTab(location.hash.slice(1));
  window.scrollTo(0, 0);
});

// --- Input ---

const form = $("audit-form");
const files = { pdf: null, image: null };

const source = () => form.elements.source.value;

/** Show an input problem under the field. Pass the field to mark it invalid and move focus to it. */
function inputError(message, field = null) {
  $("input-error").textContent = message;
  for (const input of [$("contract"), $("file")]) input.setAttribute("aria-invalid", input === field);
  field?.focus();
}

function setSource(value) {
  inputError("");
  form.elements.source.value = value;
  $("privacy").textContent = SOURCES[value].privacy;
  $("text-pane").hidden = value !== "text";
  $("file-pane").hidden = value === "text";
  if (value !== "text") showFile();
}

function updateCounter() {
  $("counter").textContent = `${$("contract").value.length.toLocaleString("en")} / 30,000`;
}

let previewUrl = null;

function showFile() {
  const type = source();
  const file = files[type];
  $("file").accept = SOURCES[type].accept;
  $("file").value = "";
  $("drop-text").textContent = SOURCES[type].drop;
  $("drop-limits").textContent = SOURCES[type].limits;
  $("dropzone").hidden = Boolean(file);
  $("preview").hidden = !file;
  URL.revokeObjectURL(previewUrl);
  previewUrl = file && URL.createObjectURL(file);
  $("preview-body").replaceChildren(...(!file ? [] : type === "image"
    ? [el("img", { src: previewUrl, alt: "Contract photo to audit" })]
    : [el("iframe", { src: `${previewUrl}#toolbar=0&navpanes=0&view=FitH`, title: "PDF to audit" })]));
  $("preview-name").textContent = file ? `${file.name} (${Math.ceil(file.size / 1024).toLocaleString("en")} KB)` : "";
}

function setFile(file) {
  const type = source();
  if (file && !SOURCES[type].types.includes(file.type)) return inputError(SOURCES[type].wrongType);
  if (file && file.size > MAX_UPLOAD_BYTES) return inputError("The file is larger than 10 MB.");
  inputError("");
  files[type] = file;
  showFile();
}

for (const radio of form.elements.source) radio.addEventListener("change", () => setSource(source()));
$("contract").addEventListener("input", () => {
  inputError("");
  updateCounter();
});
$("contract").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) form.requestSubmit();
});
$("file").addEventListener("change", (event) => event.target.files[0] && setFile(event.target.files[0]));
$("remove-file").addEventListener("click", () => setFile(null));
$("dropzone").addEventListener("dragover", (event) => {
  event.preventDefault();
  $("dropzone").classList.add("over");
});
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("over"));
$("dropzone").addEventListener("drop", (event) => {
  event.preventDefault();
  $("dropzone").classList.remove("over");
  if (event.dataTransfer.files[0]) setFile(event.dataTransfer.files[0]);
});

async function loadFile(url, type) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("The test contract could not be loaded.");
  const blob = await response.blob();
  files[type] = new File([blob], url.split("/").pop(), { type: blob.type });
  setSource(type);
}

function useSample(sample) {
  if (sample.url) return loadFile(sample.url, sample.source_type).catch((error) => inputError(error.message));
  setSource("text");
  $("contract").value = sample.text;
  $("contract").scrollTop = 0;
  updateCounter();
}

async function loadSamples() {
  const samples = await api("/api/samples");
  const row = (sample, type) => el("li", {}, el("button", { type: "button", onclick: () => useSample(sample) },
    el("span", {}, sample.label), el("small", {}, type), el("small", { class: sample.kind }, sample.kind.toUpperCase())));
  $("sample-list").append(
    ...samples.files.map((sample) => row(sample, sample.source_type === "pdf" ? "PDF" : "IMG")),
    ...samples.texts.map((sample) => row(sample, "TXT")));
  $("samples").hidden = false;
}

// --- Audit ---

let currentRequest = null;

function showState(name) {
  for (const state of ["empty", "loading", "error", "result"]) $(`state-${state}`).hidden = state !== name;
  $("report").setAttribute("aria-busy", name === "loading");
  $("audit").disabled = name === "loading";
}

function showError(message) {
  $("error-text").textContent = message;
  $("announcer").textContent = `Audit failed. ${message}`;
  showState("error");
}

/** Show the elapsed seconds, and return the timer so the caller can stop it. */
function startClock(type) {
  const started = performance.now();
  const steps = type === "image" ? "Transcribing the photo, then auditing the text." : "Masking PII, retrieving law excerpts and auditing.";
  const tick = () => {
    const seconds = (performance.now() - started) / 1000;
    $("elapsed").textContent = `${seconds.toFixed(1)} s`;
    $("loading-note").textContent = seconds < 15 ? `${steps} Usually 3 to 10 seconds.` : "Gemini is slow or busy. The server retries automatically.";
  };
  tick();
  return setInterval(tick, 100);
}

async function audit() {
  const type = source();
  const text = $("contract").value.trim();
  if (type === "text" && !text) return inputError("Paste a contract first, or load a test contract.", $("contract"));
  if (type !== "text" && !files[type]) return inputError("Choose a file first, or load a test contract.", $("file"));
  inputError("");

  const mode = form.elements.mode.value;
  let path = "/api/audit/text";
  let request = { headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, mode }) };
  if (type !== "text") {
    const body = new FormData();
    body.append("file", files[type]);
    body.append("mode", mode);
    path = "/api/audit/file";
    request = { body };
  }

  currentRequest?.abort();
  const controller = currentRequest = new AbortController();
  $("announcer").textContent = "Audit running.";
  const clock = startClock(type);
  showState("loading");
  // On a narrow screen the report sits below the form. On a wide one, start at its top.
  const { top } = $("report").getBoundingClientRect();
  if (top < 0 || top > innerHeight * 0.6) $("report").scrollIntoView();
  try {
    const result = await api(path, { method: "POST", signal: controller.signal, ...request });
    if (controller !== currentRequest) return;
    renderResult(result);
    $("announcer").textContent = `${RISKS[result.overall_risk]}, risk score ${result.risk_score} of 100, ${result.findings.length} flagged clauses.`;
  } catch (error) {
    if (controller === currentRequest) showError(error.message);
  } finally {
    clearInterval(clock);
  }
}

function reset() {
  currentRequest?.abort();
  currentRequest = null;
  $("contract").value = "";
  updateCounter();
  files.pdf = files.image = null;
  setSource(source());
  showState("empty");
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  audit();
});
$("retry").addEventListener("click", audit);

// --- Redacted transcript ---

const TOKEN = /\[(CCCD|PHONE|BANK_ACCOUNT|EMAIL|NAME)_\d+\]/g;

function occurrences(text, quote) {
  const words = quote.trim().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  // A space in a quote may be a line break in the contract.
  const pattern = words.map((word) => word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("\\s+");
  return [...text.matchAll(new RegExp(pattern, "gu"))].map((m) => [m.index, m.index + m[0].length]);
}

/** Split the text where any quote or PII token starts or ends, so overlapping quotes stay correct. */
function highlight(redactedText, findings) {
  const text = redactedText.normalize("NFC");
  const tokens = [...text.matchAll(TOKEN)].map((m) => [m.index, m.index + m[0].length]);
  const quotes = findings.flatMap((finding) =>
    occurrences(text, finding.clause_quote.normalize("NFC")).map(([start, end]) => ({ start, end, finding })));
  const cuts = [...new Set([0, text.length, ...tokens.flat(), ...quotes.flatMap((q) => [q.start, q.end])])].sort((a, b) => a - b);

  const nodes = cuts.slice(0, -1).map((start, index) => {
    const part = text.slice(start, cuts[index + 1]);
    const content = tokens.some(([from]) => from === start) ? el("span", { class: "token" }, part) : part;
    const covering = quotes.filter((q) => q.start <= start && start < q.end).map((q) => q.finding);
    if (!covering.length) return content;
    const severity = SEVERITIES[Math.max(...covering.map((finding) => SEVERITIES.indexOf(finding.severity)))];
    const starting = quotes.filter((q) => q.start === start).map((q) => findings.indexOf(q.finding));
    return el("mark", { class: `sev-${severity}`, title: covering.map((finding) => CATEGORIES[finding.category]).join(", ") },
      ...starting.map((number) => el("button", {
        type: "button", class: "clause-ref", id: `mark-${number + 1}`, "aria-label": `Go to flagged clause ${number + 1}`,
        onclick: () => jumpTo($(`finding-${number + 1}`)),
      }, clauseNumber(number))), content);
  });
  return { nodes, found: new Set(quotes.map((quote) => quote.finding)) };
}

function redactionStrip(result, nodes, open) {
  // Distinct values. A name that appears twice keeps the same placeholder.
  const distinct = new Set([...result.redacted_text.matchAll(TOKEN)].map((m) => m[0]));
  const counts = Object.entries(PII_LABELS).map(([kind, [one, many]]) => {
    const count = [...distinct].filter((token) => token.startsWith(`[${kind}_`)).length;
    return count ? `${count} ${count === 1 ? one : many}` : null;
  }).filter(Boolean);
  const label = result.source_type === "image" ? "PII REDACTED AFTER VISION OCR" : "PII REDACTED LOCALLY";
  const toggle = el("span", {}, "Redacted contract", icon("chevron"));
  const transcript = el("div", { class: "transcript", tabindex: "0", role: "region", "aria-label": "Redacted contract" }, ...nodes);
  // Skip the title lines and start at the first masked value or flagged clause.
  const start = () => { transcript.scrollTop = (transcript.querySelector(".token, mark")?.offsetTop ?? 0) - 3; };
  return el("details", { class: "pii", open: open ? "" : null, ontoggle: start },
    el("summary", {}, el("span", {}, counts.length ? `${label}: ${counts.join(" · ")}` : "NO PII DETECTED"), toggle), transcript);
}

/** Jump from a flagged clause to its place in the redacted contract, opening the contract if needed. */
function showInContract(index) {
  const details = document.querySelector(".pii");
  const jump = () => jumpTo($(`mark-${index + 1}`));
  if (details.open) return jump();
  // Opening scrolls the contract to its start, so wait for that before the jump.
  details.addEventListener("toggle", jump, { once: true });
  details.open = true;
}

// --- Law excerpts ---

let corpusRequest = null;
const loadCorpus = () => (corpusRequest ??= api("/api/corpus").catch((error) => {
  corpusRequest = null;
  throw error;
}));

const excerpt = (chunk) => el("section", { class: "excerpt" },
  el("h3", {}, chunk.article_ref),
  el("p", { class: "law-text" }, chunk.text),
  el("small", { class: "mono" }, `${chunk.chunk_id} · ${chunk.law_code}`),
  el("small", {}, chunk.note));

async function openCitation(citation, check) {
  $("law-title").textContent = citation.article_ref;
  const [, meaning] = CITATION_STATUS[check.status];
  const summary = el("div", { class: `law-status ${citation.verified ? "verified" : "unverified"}` }, status(check.status), meaning);
  const note = el("p", {}, citation.relevance_note);
  $("law-body").replaceChildren(summary, el("div", { class: "excerpt" }, el("h3", {}, "Why the model cited it"), note));
  $("law-dialog").showModal();
  try {
    const corpus = await loadCorpus();
    // The baseline cites whole articles without a chunk_id, so show every excerpt of that article.
    const chunks = corpus.filter((chunk) => citation.chunk_id ? chunk.chunk_id === citation.chunk_id : chunk.article_key === check.article_key);
    $("law-body").append(...chunks.map(excerpt));
  } catch (error) {
    $("law-body").append(el("p", {}, error.message));
  }
}
$("law-dialog").addEventListener("click", (event) => event.target === $("law-dialog") && $("law-dialog").close());

// --- Report ---

/** 50 segments, so each one stands for 2 points of risk. */
function scoreBar(score) {
  const filled = Math.round(score / 2);
  return el("div", { class: "segments", "aria-hidden": "true" },
    ...Array.from({ length: 50 }, (_, index) => el("i", { class: index < filled ? "on" : null })));
}

function citationBadge({ total, verified }) {
  if (!total) return el("span", { class: "code" }, "No citations");
  const good = verified === total;
  return el("span", { class: `status ${good ? "verified" : "unverified"}` }, icon(good ? "check" : "cross"),
    good ? `${verified} / ${total} citations verified` : `${total - verified} / ${total} citations unverified`);
}

function findingCard(finding, index, checks, wasFound) {
  return el("li", { class: `finding sev-${finding.severity}`, id: `finding-${index + 1}`, tabindex: "-1" },
    el("header", {},
      el("span", { class: "index" }, clauseNumber(index)),
      el("h3", { lang: "vi" }, CATEGORIES[finding.category]),
      code(finding.category),
      wasFound ? linkButton("Show in contract", () => showInContract(index)) : null,
      el("span", { class: "severity" }, SEVERITY_TAGS[finding.severity])),
    el("blockquote", { lang: "vi" }, finding.clause_quote),
    wasFound ? null : el("p", {}, "This quote does not match the contract word for word."),
    el("p", { lang: "vi" }, finding.explanation),
    el("div", { class: "citations" }, ...(finding.citations.length
      ? finding.citations.map((citation, position) => el("button", {
        type: "button", class: "citation", title: "Open the law excerpt", onclick: () => openCitation(citation, checks[position]),
      }, el("span", { lang: "vi" }, citation.article_ref), status(checks[position].status)))
      : [code("No retrieved excerpt supports this finding, so no law is cited.")])),
    el("div", { class: "revision" },
      el("h4", { class: "label" }, "Suggested revision"),
      copyButton("Copy", finding.suggested_revision),
      el("p", { lang: "vi" }, finding.suggested_revision)));
}

function renderResult(result, isPreview = false) {
  const { nodes, found } = highlight(result.redacted_text, result.findings);
  // The checks list every citation in the order of the findings.
  const checks = [...result.citation_verification_summary.checks];
  const cards = result.findings.map((finding, index) =>
    findingCard(finding, index, checks.splice(0, finding.citations.length), found.has(finding)));
  const tokens = result.input_tokens === null || result.output_tokens === null
    ? "n/a" : (result.input_tokens + result.output_tokens).toLocaleString("en");

  $("state-result").replaceChildren(
    ...(isPreview ? [el("div", { class: "preview-strip" },
      el("span", {}, el("b", {}, "SAMPLE PREVIEW"), " · Click Audit Contract for a live check"),
      linkButton("Clear", reset))] : []),
    el("div", { class: `verdict ${result.overall_risk}` },
      el("div", { class: "verdict-row" },
        el("p", { class: "score" }, el("strong", {}, String(result.risk_score)), " / 100"),
        el("div", {}, el("p", { class: "verdict-label" }, RISKS[result.overall_risk]), citationBadge(result.citation_verification_summary)),
        el("div", { class: "verdict-actions" }, copyButton("Copy JSON", JSON.stringify(result, null, 2)), isPreview ? null : linkButton("Reset", reset))),
      scoreBar(result.risk_score),
      el("p", { lang: "vi" }, result.summary)),
    redactionStrip(result, nodes, isPreview),
    el("div", { class: "section-title" }, el("h2", {}, `Flagged clauses (${cards.length})`)),
    cards.length ? el("ol", {}, ...cards) : el("p", { class: "finding" }, "No unfair clause was found."),
    ...(result.missing_protections.length ? [el("div", { class: "missing" },
      el("h2", {}, "Missing protections"),
      el("ul", { lang: "vi" }, ...result.missing_protections.map((item) => el("li", {}, icon("box"), item))))] : []),
    el("p", { class: "telemetry" }, ...[
      `mode: ${result.mode}`, result.model_name, `${Math.round(result.latency_ms).toLocaleString("en")} ms`,
      `${tokens} tokens`, `${result.retrieved_chunks.length} chunks retrieved`,
    ].map((item) => el("span", {}, item))));
  showState("result");
}

// --- Benchmark ---

const percent = (value) => (value === null ? "n/a" : `${(value * 100).toFixed(1)}%`);
const whole = (unit) => (value) => `${Math.round(value).toLocaleString("en")}${unit}`;
const AUDIT_METRICS = [
  ["citation_grounding_rate", "Citation grounding", percent, "up"],
  ["citation_accuracy", "Citation accuracy", percent, "up"],
  ["gold_article_recall", "Gold law article recall", percent, "up"],
  ["hallucinated_law_rate", "Hallucinated laws (unconfirmed)", percent, "down"],
  ["proven_wrong_law_rate", "Proven outdated law", percent, "down"],
  ["risk_accuracy", "Contract risk accuracy", percent, "up"],
  ["category_f1", "Clause category F1", percent, "up"],
  ["fpr", "False positive rate", percent, "down"],
  ["schema_validity_rate", "Schema validity", percent, "up"],
  ["mean_latency_ms", "Mean latency", whole(" ms"), "down"],
  ["p95_latency_ms", "P95 latency", whole(" ms"), "down"],
  ["avg_total_tokens", "Average tokens", whole(""), "down"],
];
const RETRIEVAL_METRICS = [["recall_at_3", "Recall@3", percent], ["recall_at_5", "Recall@5", percent], ["mrr", "MRR", (value) => value.toFixed(3)]];

/** Compare one metric: points for shares, percent for latency and tokens. */
function compare([key, label, format, better], before, after) {
  const isShare = format === percent;
  const change = isShare ? (after[key] - before[key]) * 100 : (after[key] / before[key] - 1) * 100;
  const rounded = Number(change.toFixed(1));
  return {
    label, from: format(before[key]), to: format(after[key]),
    delta: `${rounded > 0 ? "+" : rounded < 0 ? "−" : ""}${Math.abs(rounded).toFixed(1)}${isShare ? " pts" : "%"}`,
    tone: rounded === 0 ? "" : (rounded > 0) === (better === "up") ? "better" : "worse",
  };
}

const headlineCell = (label, values, delta, tone, note) => el("div", {},
  el("dt", {}, label), el("dd", { class: "values" }, ...values), el("dd", {}, el("span", { class: tone }, delta), ` ${note}`));

/** One row per wrong article and clause category. Outdated law first, then by frequency. */
function groupErrors(errors) {
  const groups = new Map();
  for (const error of errors) {
    const key = `${error.article_key ?? error.no_rag_ref}|${error.category}`;
    const group = groups.get(key) ?? { ...error, contracts: [], rag: new Set() };
    group.contracts.push(error.contract_id.replace("risky_", ""));
    for (const ref of error.rag_refs) group.rag.add(ref);
    groups.set(key, group);
  }
  const outdated = (group) => group.status === "wrong_law_version";
  return [...groups.values()].sort((a, b) => outdated(b) - outdated(a) || b.contracts.length - a.contracts.length);
}

function renderErrors(errors) {
  const visible = 6;
  const rows = groupErrors(errors).map((group, index) => {
    // The labels show on narrow screens, where each row becomes a block.
    const row = el("tr", {},
      el("td", {}, group.category),
      el("td", { lang: "vi", "data-label": "No-RAG" }, group.no_rag_ref),
      el("td", { "data-label": "Verifier" }, status(group.status)),
      el("td", { lang: "vi", "data-label": "Hybrid RAG" }, ...(group.rag.size ? [...group.rag].map((ref) => el("div", {}, ref)) : ["None: no citation given"])),
      el("td", { "data-label": "Contracts" }, group.contracts.join(", ")));
    row.hidden = index >= visible;
    return row;
  });
  $("citation-errors").replaceChildren(...rows);
  const more = $("more-errors");
  more.textContent = `Show all ${rows.length} error groups`;
  more.hidden = rows.length <= visible;
  more.onclick = () => {
    for (const row of rows) row.hidden = false;
    more.hidden = true;
  };
}

const notes = (...items) => items.map(([title, text]) => el("p", {}, el("strong", {}, `${title} `), text));

let benchmarkLoaded = false;

async function loadBenchmark() {
  if (benchmarkLoaded) return;
  benchmarkLoaded = true;
  try {
    const { metadata, retrieval_summary: retrieval, audit_summary: summary, citation_errors: errors, uncited_findings: uncited } = await api("/api/benchmark");
    const { no_rag: base, rag } = summary;
    $("benchmark-meta").textContent = `${metadata.n_contracts} synthetic contracts and ${retrieval.hybrid_rrf.n_queries} retrieval queries, run on ${metadata.created_at.slice(0, 10)} with ${metadata.configured_model} at temperature ${metadata.temperature} and ${metadata.embedding_model}, ${metadata.top_k} excerpts per contract.`;

    const rows = Object.fromEntries(AUDIT_METRICS.map((metric) => [metric[0], compare(metric, base, rag)]));
    const { citation_grounding_rate: grounding, citation_accuracy: accuracy, hallucinated_law_rate: hallucinated, mean_latency_ms: latency } = rows;
    const change = ({ from, to }) => [el("span", {}, `${from} → `), to];
    const outdated = base.citation_status_counts.wrong_law_version;
    $("headline").replaceChildren(
      headlineCell("Citation Grounding", change(grounding), grounding.delta, grounding.tone, `${rag.citation_status_counts.verified} / ${rag.n_citations} confirmed`),
      headlineCell("Citation Accuracy", change(accuracy), accuracy.delta, accuracy.tone, "expected article"),
      headlineCell("Hallucinated Laws", change(hallucinated), hallucinated.delta, hallucinated.tone, `${errors.length} unconfirmed, ${outdated} outdated`),
      headlineCell("Overhead (RAG)", [`${latency.delta} latency`], `${(rag.avg_total_tokens / base.avg_total_tokens).toFixed(2)}×`, latency.tone, "tokens per contract"));
    $("audit-metrics").replaceChildren(...Object.values(rows).map(({ label, from, to, delta, tone }) =>
      el("tr", {}, el("td", {}, label), el("td", {}, from), el("td", {}, to), el("td", { class: tone }, delta))));
    $("benchmark-note").replaceChildren(...notes(
      ["Ceiling.", "Both modes find every risky clause in this set. The gain from RAG is in the citations, not in detection."],
      ["Definition.", `“Hallucinated” means the verifier could not confirm the citation. ${outdated} of ${base.n_citations} No-RAG citations are proven outdated. The rest could not be matched to the corpus.`]));

    $("retrieval-metrics").replaceChildren(...RETRIEVAL_METRICS.map(([key, label, format]) =>
      el("tr", {}, el("td", {}, label), ...["bm25_only", "dense_only", "hybrid_rrf"].map((method) => el("td", {}, format(retrieval[method][key]))))));
    $("retrieval-note").replaceChildren(...notes(
      ["Hybrid does not beat dense here.", `On ${retrieval.hybrid_rrf.n_queries} single-topic queries dense retrieval alone is as good or slightly better. RRF keeps exact-term matching as a second signal.`],
      ["TOP_K was tuned on this set.", `${metadata.top_k} of 25 excerpts go to the model for each contract. That value was picked on the same ${metadata.n_contracts} contracts, so context recall is optimistic.`]));

    renderErrors(errors);
    $("errors-note").replaceChildren(...notes(
      [`Context recall = ${percent(rag.context_recall)}.`, `A whole contract shares one budget of TOP_K = ${metadata.top_k} excerpts, so contracts with several unfair clauses lose some of the law they need. This is the main reason gold article recall stops at ${percent(rag.gold_article_recall)}.`],
      ["Missing law stays missing.", `In ${uncited.map((item) => item.contract_id).join(", ")} the right excerpt was not retrieved. RAG reported the clause with an empty citation list instead of inventing an article.`],
      ["Verified does not mean relevant.", "In risky_14 the termination article was not retrieved either, and RAG cited Điều 22 Hiến pháp 2013 instead: a real, retrieved article that fits the clause poorly."]));
    $("benchmark-body").hidden = false;
  } catch (error) {
    benchmarkLoaded = false;
    $("benchmark-meta").textContent = error.message;
  }
}

// --- Law corpus and architecture ---

$("pipeline").append(...PIPELINE.map(([title, note, place], index) =>
  el("li", {},
    el("span", { class: "index" }, String(index + 1).padStart(2, "0")),
    el("strong", {}, title), el("p", {}, note), el("small", {}, place),
    index < PIPELINE.length - 1 ? icon("arrow") : null)));

/** Lowercase without diacritics, so "tien coc" finds "tiền cọc". */
const fold = (text) => text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().replaceAll("đ", "d");

async function renderCorpus() {
  const corpus = await loadCorpus();
  const rows = corpus.map((chunk) => {
    const id = `law-${chunk.chunk_id}`;
    const detail = el("tr", { class: "detail", id }, el("td", { colspan: "5", lang: "vi" }, excerpt(chunk)));
    detail.hidden = true;
    const toggle = el("button", { type: "button", class: "toggle", "aria-expanded": "false", "aria-controls": id, "aria-label": `Full text of ${chunk.article_ref}` }, icon("chevron"));
    // The whole row is a target. Clicks on the button bubble up to it.
    const setOpen = (open) => {
      detail.hidden = !open;
      toggle.setAttribute("aria-expanded", open);
    };
    const row = el("tr", { class: "row", onclick: () => setOpen(detail.hidden) },
      el("td", {}, chunk.chunk_id), el("td", { lang: "vi" }, chunk.article_ref), el("td", {}, chunk.law_code), el("td", { lang: "vi" }, chunk.text), el("td", {}, toggle));
    return { chunk, row, detail, setOpen, text: fold([chunk.chunk_id, chunk.article_ref, chunk.law_code, ...chunk.keywords, chunk.text].join(" ")) };
  });
  $("corpus-rows").replaceChildren(...rows.flatMap(({ row, detail }) => [row, detail]));
  $("law-filter").append(...[...new Set(corpus.map((chunk) => chunk.law_name))].map((law) => el("option", { value: law }, law)));

  const filter = () => {
    const words = fold($("corpus-search").value).split(/\s+/).filter(Boolean);
    const law = $("law-filter").value;
    let count = 0;
    for (const { chunk, row, setOpen, text } of rows) {
      row.hidden = Boolean(law && chunk.law_name !== law) || !words.every((word) => text.includes(word));
      if (row.hidden) setOpen(false);
      else count += 1;
    }
    $("corpus-count").textContent = `${count} / ${rows.length}`;
  };
  $("corpus-search").addEventListener("input", filter);
  $("law-filter").addEventListener("change", filter);
  filter();
}

// --- Start ---

async function loadHealth() {
  const health = $("health");
  try {
    const { model, corpus_chunks: count, api_key_configured: ready } = await api("/api/health");
    health.className = `health ${ready ? "ok" : "problem"}`;
    health.textContent = ready ? `${model} · ${count} excerpts · ready` : "API key missing on the server";
    if (!ready) health.title = "Set GEMINI_API_KEY, then restart the server.";
  } catch (error) {
    health.className = "health problem";
    health.textContent = error.message;
  }
}

/** Show the saved live report of the sample PDF, with that PDF as the input. */
async function showPreview() {
  renderResult(await api("/static/sample_preview.json"), true);
  if (!$("contract").value) await loadFile(PREVIEW_FILE, "pdf"); // Keep a draft the browser restored.
}

showTab(location.hash.slice(1));
setSource(source());
updateCounter();
loadHealth();
loadSamples().catch(() => {});
renderCorpus().catch((error) => { $("corpus-count").textContent = error.message; });
showPreview().catch(() => {});
