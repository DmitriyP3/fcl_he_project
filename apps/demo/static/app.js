"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const NS = "http://www.w3.org/2000/svg";
const S = { cfg: null, ds: "blood", n: 150, t: 3, lam: 0.01, setup: null, history: [], gallery: [], task: 0, done: false,
  busy: false, sel: null };

/* ------------------------------------------------------------------ helpers */
function esc(x) { return String(x).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
const pct = v => (100 * v).toFixed(1).replace(".", ",") + " %";
const num = (v, d = 3) => v.toFixed(d).replace(".", ",");
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("on"); setTimeout(() => t.classList.remove("on"), 5000); }
function status(text, kind = "") { $("#status-text").textContent = text; $("#status").className = "status " + kind; }

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({ error: "сервер не ответил" }));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function logTo(el, lines) {
  const have = el.children.length;
  lines.slice(have).forEach((l, i) => {
    const d = document.createElement("div");
    d.style.animationDelay = (i * 60) + "ms";
    d.innerHTML = `<span class="t">${esc(l.t)}</span>${esc(l.text)}`;
    el.appendChild(d);
  });
  el.scrollTop = el.scrollHeight;
}

/* poll /api/progress while a long request runs */
async function poller(onTick) {
  let stop = false;
  let base = -1;
  try { base = (await api("/api/progress")).seq; } catch (e) { /* ignore */ }
  (async function loop() {
    while (!stop) {
      try { const p = await api("/api/progress"); if (!stop && p.seq > base) onTick(p); } catch (e) { /* ignore */ }
      await new Promise(r => setTimeout(r, 350));
    }
  })();
  return () => { stop = true; };
}

async function busy(label, btns, fn) {
  if (S.busy) return;
  S.busy = true;
  const old = btns.map(b => b.innerHTML);
  btns.forEach(b => { b.disabled = true; });
  if (btns[0]) btns[0].innerHTML = `<span class="spin"></span>${esc(label)}`;
  status(label, "busy");
  try { await fn(); status("Готово", ""); }
  catch (e) { status("Ошибка", "err"); toast(e.message); }
  finally {
    btns.forEach((b, i) => { b.innerHTML = old[i]; b.disabled = false; });
    S.busy = false;
    refreshButtons();
  }
}

/* ------------------------------------------------------------------ navigation */
function go(step) {
  $$(".step").forEach(b => b.classList.toggle("active", b.dataset.step == step));
  $$(".panel").forEach(p => p.classList.toggle("active", p.id == "p" + step));
  window.scrollTo({ top: 0, behavior: "smooth" });
  if (step == 3) renderGallery();
  if (step == 5) loadAudit();
}
$$(".step").forEach(b => b.addEventListener("click", () => !b.disabled && go(b.dataset.step)));
$$("[data-goto]").forEach(b => b.addEventListener("click", () => go(b.dataset.goto)));

function enableSteps() {
  const st = $$(".step");
  st[1].disabled = !S.setup;
  st[2].disabled = st[3].disabled = !S.history.length;
  st[0].classList.toggle("done", !!S.setup);
  st[1].classList.toggle("done", S.done);
}

function segs(id, key, cast = Number) {
  $$(`#${id} button`).forEach(b => b.addEventListener("click", () => {
    if (S.busy) return;
    $$(`#${id} button`).forEach(x => x.classList.toggle("on", x === b));
    S[key] = cast(b.dataset.v);
  }));
}
segs("seg-n", "n"); segs("seg-t", "t"); segs("seg-lam", "lam", parseFloat);

/* ------------------------------------------------------------------ step 1 */
async function init() {
  S.cfg = await api("/api/config");
  if (!S.cfg.mhe) toast("Не найден mhe.exe: соберите его командой python scripts/build_mhe.py");
  const box = $("#ds-choices");
  box.innerHTML = Object.entries(S.cfg.datasets).map(([k, d]) =>
    `<button class="choice ${k === S.ds ? "on" : ""}" data-k="${k}"><b>${esc(d.title)}</b>
     <small>${esc(d.modality)} · ${d.classes.length} диагнозов</small><div class="thumbs" id="th-${k}"></div></button>`).join("");
  $$(".choice", box).forEach(b => b.addEventListener("click", () => {
    if (S.busy) return;
    S.ds = b.dataset.k; $$(".choice", box).forEach(x => x.classList.toggle("on", x === b));
  }));
  for (const k of Object.keys(S.cfg.datasets)) {
    api("/api/gallery?ds=" + k).then(g => {
      const seen = new Set(); const pick = [];
      for (const it of g.items) if (!seen.has(it.label) && pick.length < 6) { seen.add(it.label); pick.push(it); }
      $("#th-" + k).innerHTML = pick.map(it => `<img src="${it.png}" alt="">`).join("");
    }).catch(() => {});
  }
}

$("#btn-setup").addEventListener("click", () => busy("Создаю ключи…", [$("#btn-setup")], async () => {
  $("#log1").innerHTML = "";
  const stop = await poller(p => logTo($("#log1"), p.log));
  try {
    const r = await api("/api/setup", { dataset: S.ds, n: S.n, t: S.t });
    S.setup = r; S.trained = S.ds; S.history = []; S.task = 0; S.done = false; S.gallery = []; S.sel = null;
    $("#setup-result").classList.remove("hidden");
    logTo($("#log1"), r.log);
    drawArch(r);
    $("#no-secret").className = "check " + (r.secret_on_server ? "bad" : "ok");
    $("#no-secret").textContent = r.secret_on_server ? "На сервере найден секретный ключ!" :
      "Секретного ключа на сервере нет — только публичные данные";
    $("#server-files").innerHTML = r.server_files.map(f => `<li><code>${esc(f.name)}</code><span>${esc(f.size)} ${fileTag(f.name)}</span></li>`).join("");
    $("#task-plan").innerHTML = r.tasks.map(t => `<div class="task" data-k="${t.k}"><div class="k">Задача ${t.k}</div>
      <div class="chips">${t.classes.map(c => `<span class="chip">${esc(c)}</span>`).join("")}</div></div>`).join("");
    resetTaskPanel();
    $("#pred-card").innerHTML = '<div class="muted">Выберите снимок слева.</div>';
    $("#leak-nums").innerHTML = ""; $("#roc-chart").innerHTML = "";
    $("#server-view").innerHTML = '<div class="muted small">Появится после атаки.</div>';
    $("#leak-conclusion").textContent = "Проведите атаку.";
  } finally { stop(); }
  enableSteps();
}));

function fileTag(n) {
  if (n.includes("cpk")) return '<span class="tag">общий публичный ключ</span>';
  if (n.includes("ckg")) return '<span class="tag">публичная доля</span>';
  if (n.includes("box")) return '<span class="tag">ключ для пересылки</span>';
  if (n.includes("tshare")) return '<span class="tag">зашифрованная доля Шамира</span>';
  if (n.includes("params")) return '<span class="tag">параметры</span>';
  return "";
}

function el(tag, attrs = {}, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

function drawArch(r) {
  const svg = $("#arch"); svg.innerHTML = "";
  const defs = el("defs", {}, svg);
  const m = el("marker", { id: "ah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
  el("path", { d: "M0,0 L10,5 L0,10 z", fill: "#5b6b77" }, m);
  // server
  el("rect", { x: 150, y: 10, width: 260, height: 92, rx: 12, fill: "#e3f1f2", stroke: "#0d5c63", "stroke-width": 1.5 }, svg);
  el("text", { x: 280, y: 34, "text-anchor": "middle", "font-weight": 700, "font-size": 15, fill: "#16232d" }, svg, "Сервер (агрегатор)");
  el("text", { x: 280, y: 56, "text-anchor": "middle", "font-size": 13, fill: "#16232d" }, svg, "общий публичный ключ, шифртексты");
  el("text", { x: 280, y: 80, "text-anchor": "middle", "font-size": 13, fill: "#b3261e", "font-weight": 600 }, svg, "секретного ключа нет");
  const xs = [80, 280, 480];
  r.clinics.forEach((c, i) => {
    const x = xs[i];
    el("line", { x1: x, y1: 196, x2: 280 + (i - 1) * 70, y2: 106, stroke: "#5b6b77", "stroke-width": 1.5, "marker-end": "url(#ah)" }, svg);
    el("rect", { x: x - 78, y: 198, width: 156, height: 96, rx: 12, fill: "#fff", stroke: "#dde4ea", "stroke-width": 1.5 }, svg);
    el("text", { x, y: 222, "text-anchor": "middle", "font-weight": 700, "font-size": 14, fill: "#16232d" }, svg, c.name);
    el("text", { x, y: 244, "text-anchor": "middle", "font-size": 12.5, fill: "#5b6b77" }, svg, `${r.dataset.n} снимков (остаются)`);
    el("text", { x, y: 264, "text-anchor": "middle", "font-size": 12.5, fill: "#0b7a3e", "font-weight": 600 }, svg, "доля секретного ключа");
    el("text", { x, y: 283, "text-anchor": "middle", "font-size": 12, fill: "#5b6b77" }, svg, "шлёт только шифртексты");
  });
  el("text", { x: 280, y: 150, "text-anchor": "middle", "font-size": 12.5, fill: "#16232d", stroke: "#fff", "stroke-width": 5,
    "paint-order": "stroke", "font-weight": 600 }, svg,
    r.dataset.t < 3 ? `расшифровка: любые ${r.dataset.t} из 3 клиник` : "расшифровка: все 3 клиники вместе");
}

/* ------------------------------------------------------------------ step 2 */
function resetTaskPanel() {
  $("#clinic-cards").innerHTML = ""; $("#task-facts").innerHTML = ""; $("#log2").innerHTML = "";
  $("#acc-card").classList.add("hidden");
  $$(".stage").forEach(s => s.className = "stage");
  refreshButtons();
}

function refreshButtons() {
  const total = S.setup ? S.setup.tasks.length : 3;
  const b = $("#btn-task"), a = $("#btn-all");
  if (!S.busy) {
    b.disabled = !S.setup || S.done; a.disabled = !S.setup || S.done;
    b.textContent = S.done ? "Все задачи пройдены" : `Запустить задачу ${S.task + 1}`;
  }
  $("#taskhead").textContent = S.done ? `Пройдено задач: ${total} из ${total}` : `Задача ${S.task + 1} из ${total}`;
  $$("#task-plan .task").forEach(t => {
    const k = +t.dataset.k;
    t.classList.toggle("done", k <= S.task); t.classList.toggle("cur", k === S.task + 1 && !S.done);
  });
}

function setStage(st) {
  $$(".stage").forEach(s => {
    const i = +s.dataset.s;
    s.className = "stage " + (i < st ? "ok" : i === st ? "run" : "");
  });
}

async function runOne() {
  $("#log2").innerHTML = "";
  setStage(0);
  const stop = await poller(p => { if (p.stage >= 0) setStage(p.stage); logTo($("#log2"), p.log); });
  let r;
  try { r = await api("/api/task", {}); } finally { stop(); }
  setStage(5);
  logTo($("#log2"), r.log);
  S.history = r.history; S.task = r.history.length; S.done = r.done;
  $("#clinic-cards").innerHTML = r.clinics.map(c => `<div class="clinic"><h3>${esc(c.clinic)}</h3>
    <div class="kv"><span>Снимков в задаче</span><span>${c.images}</span></div>
    <div class="kv"><span>Чисел в суммах</span><span>${c.values.toLocaleString("ru")}</span></div>
    <div class="kv"><span>Открытые суммы</span><span>${esc(c.plain_bytes)}</span></div>
    <div class="kv"><span>Шифртекст</span><span>${esc(c.ct_bytes)}</span></div>
    <div class="kv"><span>Шифрование</span><span>${(c.enc_ms / 1000).toFixed(1).replace(".", ",")} с</span></div>
    <div class="hex" title="Так шифртекст видит сервер">${esc(c.ct_hex)} …</div></div>`).join("");
  $("#task-facts").innerHTML = [
    [r.new_classes.join(", "), "новые диагнозы этой задачи"],
    [(r.add_ms / 1000).toFixed(1).replace(".", ",") + " с", "сложение на сервере"],
    [(r.dec_ms / 1000).toFixed(1).replace(".", ",") + " с", `расшифровка (${r.decrypting.join(", ")})`],
    [r.rel_err.toExponential(1).replace(".", ","), "отличие от точной суммы (шум CKKS)"],
  ].map(([v, l], i) => `<div class="fact"><div class="v" style="${i === 0 ? "font-size:15px" : ""}">${esc(v)}</div><div class="l">${esc(l)}</div></div>`).join("");
  drawAcc();
  enableSteps();
}

$("#btn-task").addEventListener("click", () => busy("Обучаю задачу…", [$("#btn-task"), $("#btn-all")], runOne));
$("#btn-all").addEventListener("click", () => busy("Обучаю задачи…", [$("#btn-all"), $("#btn-task")], async () => {
  while (!S.done) await runOne();
}));

function drawAcc() {
  $("#acc-card").classList.remove("hidden");
  const H = S.history, total = S.setup.tasks.length;
  const series = [
    { name: "Общая модель (суммы под шифрованием)", color: "var(--s1)", hex: "#257de0", get: h => h.acc_fed, w: 2.5 },
    { name: "Все снимки в одном месте (без защиты)", color: "#c3ccd4", hex: "#c3ccd4", get: h => h.acc_pool, w: 9, halo: true },
    { name: "Клиника одна (среднее трёх)", color: "var(--s2)", hex: "#f47230", get: h => mean(h.acc_alone), w: 2.5 },
  ];
  $("#acc-legend").innerHTML = series.map(s => `<span><i style="background:${s.color};${s.halo ? "height:8px" : ""}"></i>${esc(s.name)}</span>`).join("")
    + `<span><i style="background:rgba(244,114,48,.22);height:10px"></i>разброс трёх клиник</span>`;
  const all = H.flatMap(h => [h.acc_fed, h.acc_pool, ...h.acc_alone]);
  const lo = Math.max(0, Math.floor((Math.min(...all) - 0.03) * 20) / 20), hi = 1;
  const W = 560, Hh = 290, m = { l: 46, r: 16, t: 12, b: 38 };
  const x = i => m.l + (total === 1 ? 0.5 : i / (total - 1)) * (W - m.l - m.r);
  const y = v => m.t + (hi - v) / (hi - lo) * (Hh - m.t - m.b);
  const box = $("#acc-chart"); box.innerHTML = "";
  const svg = el("svg", { viewBox: `0 0 ${W} ${Hh}`, role: "img", "aria-label": "Точность по задачам" }, box);
  for (let v = lo; v <= hi + 1e-9; v += 0.05) {
    el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: "gridl" }, svg);
    el("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, svg, Math.round(v * 100) + "%");
  }
  for (let i = 0; i < total; i++) el("text", { x: x(i), y: Hh - 12, "text-anchor": "middle" }, svg, `после задачи ${i + 1}`);
  // band of clinics alone
  if (H.length) {
    const up = H.map((h, i) => `${x(i)},${y(Math.max(...h.acc_alone))}`), dn = H.map((h, i) => `${x(i)},${y(Math.min(...h.acc_alone))}`).reverse();
    el("polygon", { points: up.concat(dn).join(" "), fill: "rgba(244,114,48,.16)" }, svg);
  }
  for (const s of [series[1], series[0], series[2]]) {
    el("polyline", { points: H.map((h, i) => `${x(i)},${y(s.get(h))}`).join(" "), fill: "none", stroke: s.hex,
      "stroke-width": s.w, "stroke-dasharray": s.dash || "", "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
    if (!s.halo) H.forEach((h, i) => el("circle", { cx: x(i), cy: y(s.get(h)), r: 5, fill: s.hex, stroke: "#fff", "stroke-width": 2 }, svg));
  }
  // labels at the last point
  const last = H[H.length - 1], li = H.length - 1;
  const lf = last.acc_fed, la = mean(last.acc_alone);
  el("text", { x: x(li) + (li === total - 1 ? -10 : 10), y: y(lf) - 10, "text-anchor": li === total - 1 ? "end" : "start", style: "fill:#16232d;font-weight:650" }, svg, pct(lf));
  el("text", { x: x(li) + (li === total - 1 ? -10 : 10), y: y(la) + 20, "text-anchor": li === total - 1 ? "end" : "start", style: "fill:#16232d;font-weight:650" }, svg, pct(la));
  // hover
  const tip = document.createElement("div"); tip.className = "tip"; box.appendChild(tip);
  H.forEach((h, i) => {
    const hit = el("rect", { x: x(i) - 40, y: m.t, width: 80, height: Hh - m.t - m.b, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", () => {
      tip.innerHTML = `<b>После задачи ${i + 1}</b><br>Общая модель: ${pct(h.acc_fed)}<br>Все снимки вместе: ${pct(h.acc_pool)}<br>`
        + h.acc_alone.map((a, c) => `Клиника ${c + 1} одна: ${pct(a)}`).join("<br>");
      const r = box.getBoundingClientRect(), k = r.width / W;
      tip.style.left = (x(i) * k) + "px"; tip.style.top = (y(h.acc_fed) * k) + "px"; tip.classList.add("on");
    });
    hit.addEventListener("mouseleave", () => tip.classList.remove("on"));
  });
  $("#acc-big").innerHTML = `${pct(lf)}<small>точность общей модели на ${last.seen.length} изученных диагнозах</small>`;
  const gap = Math.abs(lf - last.acc_pool);
  $("#acc-text").innerHTML = `Модель из зашифрованных сумм ${gap < 0.0005 ? "<b>совпала</b>" : "почти совпала"} с моделью, обученной на всех снимках в одном месте `
    + `(${pct(last.acc_pool)}). Клиника в одиночку: ${pct(Math.min(...last.acc_alone))}–${pct(Math.max(...last.acc_alone))}. `
    + `Старые диагнозы не забываются: суммы прошлых задач просто остаются в модели.`;
  $("#acc-table").innerHTML = `<tr><th>Задача</th><th class="num">Точность на её диагнозах сейчас</th></tr>` +
    last.per_task.map((a, k) => `<tr><td>Задача ${k + 1}</td><td class="num">${pct(a)}</td></tr>`).join("");
}
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;

/* ------------------------------------------------------------------ step 3 */
async function renderGallery() {
  if (!S.setup) return;
  if (!S.gallery.length) {
    $("#gallery").innerHTML = '<div class="muted">Загружаю снимки…</div>';
    S.gallery = (await api("/api/gallery?ds=" + S.trained)).items;
  }
  const seen = new Set(S.history.length ? S.history[S.history.length - 1].seen : []);
  const names = S.cfg.datasets[S.trained].classes;
  const items = [...S.gallery].sort((a, b) => (seen.has(names[b.label]) - seen.has(names[a.label])) || a.label - b.label);
  $("#gallery").innerHTML = items.map(it => `<button class="g ${seen.has(names[it.label]) ? "" : "unseen"} ${S.sel === it.row ? "sel" : ""}" data-row="${it.row}">
    <img src="${it.png}" alt="${esc(names[it.label])}"><span>${esc(names[it.label])}</span></button>`).join("");
  $$("#gallery .g").forEach(b => b.addEventListener("click", () => predict(+b.dataset.row)));
}

async function predict(row) {
  S.sel = row;
  $$("#gallery .g").forEach(b => b.classList.toggle("sel", +b.dataset.row === row));
  let p;
  try { p = await api("/api/predict", { row }); } catch (e) { toast(e.message); return; }
  const it = S.gallery.find(g => g.row === row);
  const order = p.seen.slice().sort((a, b) => p.fed[b] - p.fed[a]);
  const top = order[0], topA = p.seen.slice().sort((a, b) => p.alone[b] - p.alone[a])[0];
  const ok = top === p.true, okA = topA === p.true;
  $("#pred-card").innerHTML = `<div class="pred-head"><img src="${it.png}" alt="">
     <div><div class="muted small">Верный диагноз</div><div style="font-size:19px;font-weight:700">${esc(p.true_name)}</div>
     ${p.known ? "" : '<div class="verdict bad" style="margin-top:6px">Этот диагноз ещё не изучен — модель его не знает</div>'}</div></div>
     <div class="legend"><span><i style="background:var(--s1)"></i>Общая модель</span><span><i style="background:var(--s2)"></i>Клиника 1 одна</span></div>
     <div class="bars">${order.map(k => `<div class="bar ${k === p.true ? "true" : ""}">
        <span class="name">${esc(p.classes[k])}</span>
        <span class="track"><span class="f" style="width:${(100 * p.fed[k]).toFixed(1)}%"></span><span class="a" style="width:${(100 * p.alone[k]).toFixed(1)}%"></span></span>
        <span class="v">${Math.round(100 * p.fed[k])}%<br>${Math.round(100 * p.alone[k])}%</span></div>`).join("")}</div>
     <div class="muted small" style="margin-top:8px">Вероятности откалиброваны на отложенных обучающих снимках, которых нет ни в клиниках, ни в тесте.</div>
     <div class="verdict ${ok ? "ok" : "bad"}">Общая модель: ${esc(p.classes[top])} — ${ok ? "верно" : "ошибка"}</div>
     <div class="verdict ${okA ? "ok" : "bad"}" style="margin-top:6px">Клиника 1 одна: ${esc(p.classes[topA])} — ${okA ? "верно" : "ошибка"}</div>`;
}

/* ------------------------------------------------------------------ step 4 */
$("#btn-leak").addEventListener("click", () => busy("Провожу атаку…", [$("#btn-leak")], async () => {
  const r = await api("/api/leak", { lam: S.lam });
  drawServer(r); drawRoc(r);
  const cls = r.auc >= 0.8 ? "hi" : r.auc >= 0.6 ? "mid" : "lo";
  $("#leak-nums").innerHTML = `<div class="muted small">AUC атаки участника</div><div class="leaknum ${cls}">${num(r.auc, 2)}</div>
    <div class="kvs">
      <div><span>Прогноз P2 до обмена</span><b>${r.pred_p2 == null ? "—" : num(r.pred_p2, 2)}</b></div>
      <div><span>Снимков в чужой сумме</span><b>${r.n_others}</b></div>
      <div><span>Проверено снимков</span><b>${r.members} + ${r.members}</b></div>
      <div><span>Эталонных снимков для прогноза</span><b>${r.reference}</b></div>
    </div>`;
  const diff = r.pred_p2 - r.auc;
  const predTxt = Math.abs(diff) < 0.03 ? `и прогноз совпал (${num(r.pred_p2, 2)})`
    : diff > 0 ? `а прогноз дал ${num(r.pred_p2, 2)} — завысил утечку на ${num(diff, 2)}, то есть ошибся в безопасную сторону; `
      + `эталонных снимков здесь ${r.reference}, а прогнозу нужно около тысячи и больше`
    : `а прогноз дал ${num(r.pred_p2, 2)} — занизил утечку на ${num(-diff, 2)}`;
  $("#leak-conclusion").innerHTML = `Сервер получает только шифртексты, а ключа для их расшифровки у него нет. Клиника-участник по расшифрованной сумме `
    + `узнаёт чужие снимки с AUC <b>${num(r.auc, 2)}</b> (${r.verdict} утечка) при ${r.n_others} снимках двух других клиник. `
    + `Прогноз P2 считается <b>до обмена</b> только по эталонным снимкам, ${predTxt}. `
    + `Чем меньше снимков в сумме, тем сильнее утечка: клинике до обмена стоит посчитать прогноз и решить, участвовать ли.`;
}));

function drawRoc(r) {
  const box = $("#roc-chart"); box.innerHTML = "";
  const W = 300, H = 300, m = { l: 58, r: 10, t: 10, b: 38 };
  const x = v => m.l + v * (W - m.l - m.r), y = v => m.t + (1 - v) * (H - m.t - m.b);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "ROC-кривая атаки" }, box);
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    el("line", { x1: x(0), x2: x(1), y1: y(v), y2: y(v), class: "gridl" }, svg);
    el("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }, svg, v.toFixed(2).replace(".", ","));
    el("text", { x: x(v), y: H - 18, "text-anchor": "middle" }, svg, v.toFixed(2).replace(".", ","));
  }
  el("text", { x: (m.l + W - m.r) / 2, y: H - 2, "text-anchor": "middle" }, svg, "ложные срабатывания");
  el("text", { x: 12, y: (m.t + H - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})` }, svg, "узнанные снимки");
  el("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "#8795a1", "stroke-dasharray": "4 4", "stroke-width": 1.5 }, svg);
  el("text", { x: x(0.62), y: y(0.5), "text-anchor": "start", style: "fill:#8795a1" }, svg, "угадывание");
  const pts = r.roc.map(([f, t]) => `${x(f)},${y(t)}`);
  el("polygon", { points: pts.concat([`${x(1)},${y(0)}`]).join(" "), fill: "rgba(37,125,224,.12)" }, svg);
  el("polyline", { points: pts.join(" "), fill: "none", stroke: "#257de0", "stroke-width": 2.5, "stroke-linejoin": "round" }, svg);
}

function drawServer(r) {
  $("#server-view").innerHTML = `
    <figure><img src="${r.g_png}" alt="Открытая матрица G"><figcaption><b>Открытые суммы</b> · ${esc(r.g_size)}<br>матрица G 384 × 384</figcaption></figure>
    <figure><img src="${r.ct_png}" alt="Байты шифртекста"><figcaption><b>Шифртекст</b> · ${esc(r.ct_size)}<br>байты, как их видит сервер (полосы — формат записи чисел)</figcaption></figure>
    <div class="check ok wide">Зашифровали те же суммы ещё раз — изменилось ${pct(r.reenc_changed)} байтов. Сервер не может даже понять, что данные те же.</div>`;
}

/* ------------------------------------------------------------------ step 5 */
let auditLoaded = false;
async function loadAudit() {
  if (auditLoaded) return;
  const a = await api("/api/audit");
  $("#audit").innerHTML = `<tr><th>Атака</th><th>До исправления</th><th>Исправление</th><th>После</th><th class="num">Цена</th></tr>` +
    a.rows.map(r => `<tr><td>${esc(r.attack)}</td><td>${esc(r.before)}</td><td>${esc(r.fix)}</td><td>${esc(r.after)}</td><td class="num">${esc(r.cost)}</td></tr>`).join("");
  $("#audit-note").textContent = a.note;
  auditLoaded = true;
}

init().catch(e => toast(e.message));
refreshButtons();

/* ------------------------------------------------------------------ autoplay: #auto=N runs the demo up to step N */
(async function autoplay() {
  const m = location.hash.match(/auto=(\d)/);
  if (!m) return;
  const target = +m[1];
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const idle = async () => { while (S.busy) await wait(200); };
  while (!S.cfg) await wait(100);
  const q = new URLSearchParams(location.hash.slice(1));
  if (q.get("ds")) $(`.choice[data-k="${q.get("ds")}"]`).click();
  if (q.get("n")) $(`#seg-n button[data-v="${q.get("n")}"]`).click();
  if (q.get("t")) $(`#seg-t button[data-v="${q.get("t")}"]`).click();
  if (q.get("lam")) $(`#seg-lam button[data-v="${q.get("lam")}"]`).click();
  $("#btn-setup").click(); await wait(100); await idle();
  if (target >= 2) { go(2); $("#btn-all").click(); await wait(100); await idle(); }
  if (target >= 3) { go(3); await renderGallery(); const b = $("#gallery .g:not(.unseen)"); if (b) await predict(+b.dataset.row); }
  if (target >= 4) { go(4); $("#btn-leak").click(); await wait(100); await idle(); }
  if (target >= 5) go(5);
  else go(target);
  document.title = "READY";
})();
