// Clinic node in a browser tab: images -> frozen ViT-S (ONNX Runtime Web, WASM) -> sums G, C, n -> the same mhe,
// pairmask and pq programs as the native clinics, compiled from the same Go sources to WASM (GOOS=js), running on an
// in-memory file system (memfs.js). The page itself is static and is served from its own origin; the aggregator
// (?agg=URL, another origin) only relays files: /api/* (jobs of the experiment's coordinator) and /srv/* (the
// server's folder). The clinic's state (/state: key share, box, signing and ML-KEM keys) and plaintext (/p) stay
// in the page's memory.
//
// A measurement harness, not a clinic: it runs whatever program the coordinator's job names. It therefore starts
// only when the page and the aggregator are on the loopback interface (a coordinator on the same machine) and
// otherwise refuses, reporting that to its own origin only; names listed by the aggregator must be single plain
// components. The clinic for real use is app.html (clinic_app.js), which carries the protocol itself.
"use strict";
const Q = new URLSearchParams(location.search);
const party = Number(Q.get("party") || 0);
const AGG = (Q.get("agg") || "").replace(/\/$/, "");     // aggregator base URL; empty = same origin
const logEl = document.getElementById("log");
const say = (s) => { logEl.textContent += s + "\n"; console.log(s); };
const modules = {};
const seen = new Map();          // server file -> "size:mtime" already copied into /srv
const LOOP = /^(127\.\d+\.\d+\.\d+|localhost|\[::1\])$/;
const loopback = (u) => { try { return LOOP.test(new URL(u, location.href).hostname); } catch (e) { return false; } };
const plainName = (n) => /^[A-Za-z0-9_.-]+$/.test(String(n)) && !/^\.+$/.test(String(n));
let session = null;

async function loadModules() {
  for (const b of ["mhe", "pairmask", "pq"]) modules[b] = await WebAssembly.compileStreaming(fetch(`/build/${b}.wasm`));
}

async function runGo(bin, args) {
  const go = new Go(); go.argv = [bin, ...args]; go.env = { HOME: "/" };
  let code = 0; go.exit = (c) => { code = c; };
  const inst = await WebAssembly.instantiate(modules[bin], go.importObject);
  await go.run(inst);
  return code;
}

async function syncIn(exclude) {
  const list = await (await fetch(AGG + "/api/list")).json();
  const re = exclude ? new RegExp(exclude) : null; let n = 0, bytes = 0;
  for (const f of list) {
    const tag = `${f.size}:${f.mtime}`;
    if (!plainName(f.name) || (re && re.test(f.name)) || seen.get(f.name) === tag) continue;   // never outside /srv
    const b = new Uint8Array(await (await fetch(AGG + "/srv/" + encodeURIComponent(f.name))).arrayBuffer());
    fs.put("/srv/" + f.name, b); seen.set(f.name, tag); n++; bytes += b.length;
  }
  return { fetched: n, bytes };
}

async function syncOut() {
  const out = [];
  for (const p of fs.dirtyUnder("/srv")) {
    const name = p.substring(5); const b = fs.get(p);
    const r = await fetch(AGG + "/srv/" + encodeURIComponent(name), { method: "PUT", body: b });
    const info = await r.json(); seen.set(name, `${info.size}:${info.mtime}`); fs.clean(p); out.push([name, b.length]);
  }
  return out;
}

async function features(job) {
  const t0 = performance.now();
  if (!session) {
    ort.env.wasm.wasmPaths = "/build/"; ort.env.wasm.numThreads = job.threads || navigator.hardwareConcurrency;
    session = await ort.InferenceSession.create("/build/vit_small_patch16_224.onnx", { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  }
  const tLoad = performance.now();
  const man = await (await fetch("/data/manifest.json")).json();
  const files = man.clinics[job.clinic], K = man.K, d = 384, B = 16;
  const G = new Float64Array(d * d), Cm = new Float64Array(d * K), cnt = new Float64Array(K);
  const canvas = new OffscreenCanvas(224, 224), ctx = canvas.getContext("2d", { willReadFrequently: true });
  const feats = [];
  for (let s = 0; s < files.length; s += B) {
    const chunk = files.slice(s, s + B), x = new Float32Array(chunk.length * 3 * 224 * 224);
    for (let i = 0; i < chunk.length; i++) {
      const blob = await (await fetch(`/data/${job.clinic}/${chunk[i].file}`)).blob();   // a local file picker in real use
      const bmp = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      ctx.drawImage(bmp, 0, 0, 224, 224); const px = ctx.getImageData(0, 0, 224, 224).data;
      const o = i * 3 * 50176;
      for (let k = 0; k < 50176; k++) {
        x[o + k] = (px[4 * k] / 255 - 0.5) / 0.5; x[o + 50176 + k] = (px[4 * k + 1] / 255 - 0.5) / 0.5; x[o + 100352 + k] = (px[4 * k + 2] / 255 - 0.5) / 0.5;
      }
    }
    const out = await session.run({ x: new ort.Tensor("float32", x, [chunk.length, 3, 224, 224]) });
    const f = out.f.data;
    for (let i = 0; i < chunk.length; i++) {
      const v = new Float64Array(d); let nn = 0;
      for (let a = 0; a < d; a++) { v[a] = f[i * d + a]; nn += v[a] * v[a]; }
      nn = Math.sqrt(nn) + 1e-12; for (let a = 0; a < d; a++) v[a] /= nn;
      const y = chunk[i].label; cnt[y] += 1;
      for (let a = 0; a < d; a++) { const va = v[a]; Cm[a * K + y] += va; const row = a * d; for (let b = a; b < d; b++) G[row + b] += va * v[b]; }
      feats.push(v);
    }
  }
  // pack(G, C) as core/analytic.py: upper triangle (row-major), off-diagonal * sqrt(2); then C (d x K row-major); then counts
  const nG = d * (d + 1) / 2, vec = new Float64Array(nG + d * K + K); let p = 0;
  for (let a = 0; a < d; a++) for (let b = a; b < d; b++) vec[p++] = a === b ? G[a * d + b] : G[a * d + b] * Math.SQRT2;
  vec.set(Cm, p); p += d * K; vec.set(cnt, p);
  fs.put(job.out, new Uint8Array(vec.buffer));
  if (job.debug_feats) {     // test only (page origin, not the aggregator): the experiment compares the features with the Python ones
    const all = new Float64Array(feats.length * d); feats.forEach((v, i) => all.set(v, i * d));
    await fetch("/debug/" + job.debug_feats, { method: "PUT", body: new Uint8Array(all.buffer) });
  }
  return { images: files.length, model_load_ms: tLoad - t0, features_ms: performance.now() - tLoad, vec_len: vec.length };
}

async function doJob(job) {
  const t0 = performance.now(); const res = { id: job.id };
  try {
    if (job.kind === "run") {
      const si = await syncIn(job.exclude); const t1 = performance.now();
      res.code = await runGo(job.bin, job.args); const t2 = performance.now();
      res.uploaded = await syncOut(); res.sync_in = si; res.run_ms = t2 - t1;
    } else if (job.kind === "features") {
      Object.assign(res, await features(job));
    } else if (job.kind === "cp") {
      fs.put(job.to, fs.get(job.from).slice());
      if (job.to.startsWith("/srv/")) await syncOutOne(job.to);
    } else if (job.kind === "debug_upload") {        // test only (page origin, not the aggregator): values to check, secrets to search for
      for (const [path, name] of job.files) await fetch("/debug/" + name, { method: "PUT", body: fs.get(path) });
    } else if (job.kind === "memory") {
      res.state_files = fs.list("/state"); res.p_files = fs.list("/p"); res.srv_files = fs.list("/srv");
      if (performance.memory) res.js_heap_mb = performance.memory.usedJSHeapSize / 1e6;
    }
  } catch (e) { res.error = String(e && e.stack || e); }
  res.ms = performance.now() - t0; res.log = fs.log.splice(0);
  await fetch(AGG + "/api/done", { method: "POST", body: JSON.stringify(res) });
}

async function syncOutOne(path) {
  const name = path.substring(5); const b = fs.get(path);
  const info = await (await fetch(AGG + "/srv/" + encodeURIComponent(name), { method: "PUT", body: b })).json();
  seen.set(name, `${info.size}:${info.mtime}`); fs.clean(path);
}

(async () => {
  if (!loopback(location.href) || !loopback(AGG || location.href)) {
    say("measurement harness: runs only with a page and an aggregator on this machine (loopback); use app.html");
    await fetch("/debug/harness_refused.json", { method: "PUT", body: JSON.stringify({ page: location.origin, agg: AGG }) }).catch(() => {});
    return;
  }
  fs.mkdirp("/srv"); fs.mkdirp("/state"); fs.mkdirp("/p");
  say(`clinic ${party}; crossOriginIsolated=${crossOriginIsolated}; cores=${navigator.hardwareConcurrency}`);
  const t0 = performance.now(); await loadModules(); say(`wasm compiled in ${(performance.now() - t0).toFixed(0)} ms`);
  await fetch(AGG + "/api/hello", { method: "POST", body: JSON.stringify({ party, coi: crossOriginIsolated, cores: navigator.hardwareConcurrency, ua: navigator.userAgent, compile_ms: performance.now() - t0 }) });
  for (;;) {
    const r = await fetch(`${AGG}/api/job?party=${party}`);
    if (r.status === 204) { await new Promise((ok) => setTimeout(ok, 100)); continue; }
    const job = await r.json(); if (job.kind === "quit") { say("done"); break; }
    say(`job ${job.id}: ${job.kind} ${job.bin || ""} ${(job.args || []).join(" ")}`); await doJob(job);
  }
})();
