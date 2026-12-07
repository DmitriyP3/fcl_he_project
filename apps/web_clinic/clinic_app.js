// Browser clinic as a clinic: the page itself carries the protocol of apps/clinic_tool.py (method 2, threshold
// CKKS, N-of-N, pairwise masks, optional ML-KEM layer and hybrid Ed25519 + ML-DSA-65 signatures) and accepts only
// the steps of that protocol. It never runs a command it is sent and never publishes a state or plaintext file; the
// aggregator (?agg=URL, another origin) only relays files. Files written are the same as clinic_tool's (signed key
// share, update and share .npz files), so a browser clinic and clinic_tool clinics form one consortium.
//
// Before key material is used (pqpair, pqopen, encrypt, decshare, apply) the page checks, as apps/key_auth.py does:
// the consortium description equals the one recorded at keyshare; every clinic's box key and key share carry the
// signature of its pinned key(s); the collective public key is the combination of the verified shares. Every
// verified file is recorded by hash; a file that changes afterwards is refused.
//
// The steps (jobs) come from whoever drives the page - buttons in real use, the experiment's coordinator here; each
// is checked by the page, so a driver that is not trusted cannot make it decrypt or publish anything else.
// The fingerprints that pin trusts come from the clinic's staff (typed into the page or a file on the clinic's own
// disk), never through the job channel. Names of server files are single plain components, so nothing the
// aggregator lists or names can reach the clinic's state. ?sim=1 allows pin without fingerprints (a simulation on one
// machine); ?test=1 copies the tab's files to the page's own origin (/debug, the experiment's checks), never to the
// aggregator.
"use strict";
const Q = new URLSearchParams(location.search);
const P = Number(Q.get("party") || 0);
const AGG = (Q.get("agg") || "").replace(/\/$/, "");
const TEST = Q.get("test") === "1", SIM = Q.get("sim") === "1";
const logEl = document.getElementById("log");
const say = (s) => { logEl.textContent += s + "\n"; console.log(s); };
const enc = new TextEncoder(), dec = new TextDecoder();
const modules = {}, seen = new Map(), ignored = [];
let session = null;

class Refused extends Error {}
const refuse = (m) => { throw new Refused(m); };

// ------------------------------------------------------------------------------------------- files and programs
const has = (p) => fs.get(p) !== null;
const rd = (p) => { const b = fs.get(p); if (b === null) refuse(`missing ${p}`); return b; };
const put = (p, b) => fs.put(p, Uint8Array.from(b));
const rdJSON = (p) => JSON.parse(dec.decode(rd(p)));
const putJSON = (p, o) => put(p, enc.encode(JSON.stringify(o, null, 1)));
const hex = (b) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, "0")).join("");
const unhex = (s) => Uint8Array.from(s.match(/../g) || [], (x) => parseInt(x, 16));
const sha = async (b) => hex(await crypto.subtle.digest("SHA-256", b));
const shaFile = async (p) => (has(p) ? sha(fs.get(p)) : null);
const rmdir = (d) => { for (const [p] of fs.list(d)) fs.unlink(p, () => {}); };
const names = (d) => fs.list(d).map(([p]) => p.substring(d.length + 1));
// a file name of the server's folder: one plain component, so that no listed or requested name reaches /state or /p
const plain = (n) => { n = String(n); if (!/^[A-Za-z0-9_.-]+$/.test(n) || /^\.+$/.test(n)) refuse(`not a plain file name: ${n}`); return n; };
const srv = (n) => "/srv/" + plain(n);

async function loadModules() {
  for (const b of ["mhe", "pairmask", "pq", "sig"]) modules[b] = await WebAssembly.compileStreaming(fetch(`/build/${b}.wasm`));
}

async function go(bin, args) {
  const g = new Go(); g.argv = [bin, ...args.map(String)]; g.env = { HOME: "/" };
  let code = 0; g.exit = (c) => { code = c; };
  const start = fs.log.length;
  await g.run(await WebAssembly.instantiate(modules[bin], g.importObject));
  return { code, out: fs.log.slice(start).join("\n") };
}

async function must(bin, args, what) {
  const r = await go(bin, args);
  if (r.code !== 0) refuse(`${what || bin + " " + args[0]}: ${r.out.split("\n").slice(-2).join(" | ")}`);
  return r.out;
}

async function syncIn() {
  const list = await (await fetch(AGG + "/api/list")).json();
  for (const f of list) {
    const tag = `${f.size}:${f.mtime}`;
    if (!/^[A-Za-z0-9_.-]+$/.test(String(f.name)) || /^\.+$/.test(f.name)) { ignored.push(String(f.name)); continue; }
    if (seen.get(f.name) === tag) continue;
    const b = new Uint8Array(await (await fetch(AGG + "/srv/" + encodeURIComponent(f.name))).arrayBuffer());
    fs.put("/srv/" + f.name, b); seen.set(f.name, tag);
  }
}

async function publish(list, allowed) {
  for (const n of list) {
    if (!allowed.some((re) => re.test(n))) refuse(`not a public file of this clinic: ${n}`);
    const r = await fetch(AGG + "/srv/" + encodeURIComponent(n), { method: "PUT", body: rd("/srv/" + n) });
    const info = await r.json(); seen.set(n, `${info.size}:${info.mtime}`);
  }
  return list;
}

// ------------------------------------------------------------------------------------------- .npz as numpy writes it
const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(b) { let c = 0xffffffff; for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }

function npy(data) {      // 1-d uint8 array, format 1.0
  let h = `{'descr': '|u1', 'fortran_order': False, 'shape': (${data.length},), }`;
  h += " ".repeat((64 - ((10 + h.length + 1) % 64)) % 64) + "\n";
  const out = new Uint8Array(10 + h.length + data.length);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]); new DataView(out.buffer).setUint16(8, h.length, true);
  out.set(enc.encode(h), 10); out.set(data, 10 + h.length);
  return out;
}

function npyData(b) {
  if (b[0] !== 0x93 || dec.decode(b.subarray(1, 6)) !== "NUMPY") refuse("not a .npy entry");
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength), v1 = b[6] === 1;
  const s = v1 ? 10 : 12, hl = v1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
  if (!/'descr':\s*'\|u1'/.test(dec.decode(b.subarray(s, s + hl)))) refuse("a .npy entry that is not bytes");
  return b.subarray(s + hl);
}

function zip(files) {
  const parts = [], cen = []; let off = 0;
  for (const [name, data] of files) {
    const nb = enc.encode(name), crc = crc32(data), lh = new Uint8Array(30 + nb.length), v = new DataView(lh.buffer);
    v.setUint32(0, 0x04034b50, true); v.setUint16(4, 20, true); v.setUint16(12, 0x21, true); v.setUint32(14, crc, true);
    v.setUint32(18, data.length, true); v.setUint32(22, data.length, true); v.setUint16(26, nb.length, true); lh.set(nb, 30);
    const ch = new Uint8Array(46 + nb.length), w = new DataView(ch.buffer);
    w.setUint32(0, 0x02014b50, true); w.setUint16(4, 20, true); w.setUint16(6, 20, true); w.setUint16(14, 0x21, true);
    w.setUint32(16, crc, true); w.setUint32(20, data.length, true); w.setUint32(24, data.length, true);
    w.setUint16(28, nb.length, true); w.setUint32(42, off, true); ch.set(nb, 46);
    parts.push(lh, data); cen.push(ch); off += lh.length + data.length;
  }
  const cs = cen.reduce((s, c) => s + c.length, 0), end = new Uint8Array(22), e = new DataView(end.buffer);
  e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true);
  e.setUint32(12, cs, true); e.setUint32(16, off, true);
  const all = [...parts, ...cen, end], out = new Uint8Array(all.reduce((s, c) => s + c.length, 0)); let p = 0;
  for (const c of all) { out.set(c, p); p += c.length; }
  return out;
}

function unzip(b) {       // stored entries (numpy.savez), zip64 extra fields as numpy writes them
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength); let eo = -1;
  for (let i = b.length - 22; i >= Math.max(0, b.length - 65557); i--) if (dv.getUint32(i, true) === 0x06054b50) { eo = i; break; }
  if (eo < 0) refuse("not a zip file");
  let n = dv.getUint16(eo + 10, true), p = dv.getUint32(eo + 16, true);
  if ((n === 0xffff || p === 0xffffffff) && eo >= 20 && dv.getUint32(eo - 20, true) === 0x07064b50) {
    const z = Number(dv.getBigUint64(eo - 12, true)); n = Number(dv.getBigUint64(z + 32, true)); p = Number(dv.getBigUint64(z + 48, true));
  }
  const out = {};
  for (let k = 0; k < n; k++) {
    if (dv.getUint32(p, true) !== 0x02014b50) refuse("damaged zip directory");
    let cs = dv.getUint32(p + 20, true), us = dv.getUint32(p + 24, true), off = dv.getUint32(p + 42, true);
    const nl = dv.getUint16(p + 28, true), xl = dv.getUint16(p + 30, true), cl = dv.getUint16(p + 32, true);
    if (dv.getUint16(p + 10, true) !== 0) refuse("compressed zip entry");
    const name = dec.decode(b.subarray(p + 46, p + 46 + nl));
    for (let x = p + 46 + nl; x + 4 <= p + 46 + nl + xl;) {
      const id = dv.getUint16(x, true), sz = dv.getUint16(x + 2, true); let q = x + 4;
      if (id === 1) {
        if (us === 0xffffffff) { us = Number(dv.getBigUint64(q, true)); q += 8; }
        if (cs === 0xffffffff) { cs = Number(dv.getBigUint64(q, true)); q += 8; }
        if (off === 0xffffffff) { off = Number(dv.getBigUint64(q, true)); }
      }
      x += 4 + sz;
    }
    const s = off + 30 + dv.getUint16(off + 26, true) + dv.getUint16(off + 28, true);
    out[name] = b.subarray(s, s + cs);
    p += 46 + nl + xl + cl;
  }
  return out;
}

const saveUpdate = (blobs, meta) => zip([...blobs.map((b, i) => [`ct${i}.npy`, npy(b)]), ["meta.npy", npy(enc.encode(JSON.stringify(meta)))]]);
function loadUpdate(b) {
  const z = unzip(b);
  if (!z["meta.npy"]) refuse("no meta in the update file");
  const blobs = []; for (let i = 0; z[`ct${i}.npy`]; i++) blobs.push(npyData(z[`ct${i}.npy`]));
  return { blobs, meta: JSON.parse(dec.decode(npyData(z["meta.npy"]))) };
}

// ------------------------------------------------------------------------------------------- key authentication
const fileContext = (q, name) => `file|party=${q}|name=${name}`;
const updContext = (q, r) => `update|party=${q}|round=${r}`;

async function attest(dir, name) {
  await must("sig", ["sign", "-state", "/state", "-in", `${dir}/${name}`, "-context", fileContext(P, name), "-out", `${dir}/${name}.mldsa`]);
}

async function consortium() {      // the description, refused if it changed after keyshare
  if (!has("/state/consortium_pin.json")) refuse("no key-authentication record: run keyshare first");
  const rec = rdJSON("/state/consortium_pin.json");
  for (const n of ["consortium.json", "mhe_params.json"])
    if ((await shaFile("/srv/" + n)) !== rec[n]) refuse(`INVALID ${n}: it changed after this clinic ran keyshare`);
  const c = rdJSON("/srv/consortium.json");
  if (!!c.pqsig !== rec.pqsig) refuse("INVALID consortium description: hybrid signatures were switched");
  return c;
}

async function keycheck({ cpk = true, pq = null, pairs = false } = {}) {
  const c = await consortium(), rec = rdJSON("/state/consortium_pin.json"), n = c.parties;
  pq = pq === null ? !!c.pq : pq;
  const ver = has("/state/verified_keys.json") ? rdJSON("/state/verified_keys.json") : {};
  const todo = [];
  for (let q = 0; q < n; q++) {
    todo.push([q, `mhe_box_${q}.pub`, `mhe_box_${q}.sig`, `box|party=${q}`]);
    if (cpk) todo.push([q, `mhe_ckg_${q}.bin`, `mhe_ckg_${q}.sig`, `ckg|party=${q}`]);
    if (pq) todo.push([q, `mhe_pq_${q}.pub`, null, null]);         // its Ed25519 signature is checked by pq
    if (pairs && q !== P && c.pqsig && has(`/srv/mhe_pqpair_${q}_to_${P}.bin`)) todo.push([q, `mhe_pqpair_${q}_to_${P}.bin`, null, null]);
  }
  let changed = false;
  for (const [q, name, edSig, ctx] of todo) {
    const path = "/srv/" + name, h = await shaFile(path);
    if (h === null) refuse(`missing ${name} of clinic ${q}`);
    if (name in ver) { if (ver[name] !== h) refuse(`INVALID ${name}: it changed after this clinic verified it`); continue; }
    if (edSig && (await go("mhe", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", path, "-context", ctx, "-sig", "/srv/" + edSig])).code !== 0)
      refuse(`INVALID ${name}: not signed by clinic ${q} (Ed25519)`);
    if (c.pqsig && (await go("sig", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", path, "-context", fileContext(q, name), "-sig", path + ".mldsa"])).code !== 0)
      refuse(`INVALID ${name}: not signed by clinic ${q} (ML-DSA)`);
    if (name === `mhe_ckg_${P}.bin` && h !== rec.own_ckg_sha256) refuse(`INVALID ${name}: not the key share this clinic generated`);
    ver[name] = h; changed = true;
  }
  if (cpk) {
    const h = await shaFile("/srv/mhe_cpk.bin");
    if ("mhe_cpk.bin" in ver) { if (ver["mhe_cpk.bin"] !== h) refuse("INVALID collective public key: it changed after this clinic verified it"); }
    else {
      rmdir("/chk"); fs.mkdirp("/chk"); put("/chk/mhe_params.json", rd("/srv/mhe_params.json"));
      for (let q = 0; q < n; q++) put(`/chk/mhe_ckg_${q}.bin`, rd(`/srv/mhe_ckg_${q}.bin`));
      await must("mhe", ["combinekeys", "-dir", "/chk"]);
      const mine = await shaFile("/chk/mhe_cpk.bin"); rmdir("/chk");
      if (h === null || mine !== h) refuse("INVALID collective public key: it is not the combination of the clinics' signed key shares");
      ver["mhe_cpk.bin"] = h; changed = true;
    }
  }
  if (changed) putJSON("/state/verified_keys.json", ver);
  return c;
}

// ------------------------------------------------------------------------------------------- setup steps
async function jobKeyshare() {
  await syncIn();
  if (has("/state/consortium_pin.json")) refuse("this clinic has run keyshare already");
  const c = rdJSON("/srv/consortium.json");
  if (c.scheme !== "threshold" || (c.threshold_t && c.threshold_t !== c.parties) || !c.pairmask)
    refuse("the browser clinic takes part in N-of-N threshold consortia with pairwise masks only");
  rmdir("/ks"); fs.mkdirp("/ks");
  for (const f of ["mhe_params.json", "consortium.json"]) put("/ks/" + f, rd("/srv/" + f));
  let out = await must("mhe", ["keyshare", "-dir", "/ks", "-state", "/state", "-party", P]);
  out += "\n" + await must("mhe", ["signkey", "-dir", "/ks", "-state", "/state", "-party", P]);
  put("/state/party.txt", enc.encode(String(P)));
  await must("mhe", ["sign", "-state", "/state", "-in", `/ks/mhe_ckg_${P}.bin`, "-context", `ckg|party=${P}`, "-out", `/ks/mhe_ckg_${P}.sig`]);
  if (c.pqsig) {
    out += "\n" + await must("sig", ["keygen", "-dir", "/ks", "-state", "/state", "-party", P]);
    for (const n of [`mhe_ckg_${P}.bin`, `mhe_box_${P}.pub`, `mhe_sig_${P}.pub`]) await attest("/ks", n);
  }
  putJSON("/state/consortium_pin.json", { "consortium.json": await shaFile("/ks/consortium.json"),
    "mhe_params.json": await shaFile("/ks/mhe_params.json"), own_ckg_sha256: await shaFile(`/ks/mhe_ckg_${P}.bin`), pqsig: !!c.pqsig });
  const pub = names("/ks").filter((n) => n !== "mhe_params.json" && n !== "consortium.json");
  for (const n of pub) put("/srv/" + n, rd("/ks/" + n));
  rmdir("/ks");
  await publish(pub, [new RegExp(`^mhe_(ckg|box|sig|mldsa)_${P}\\.(bin|pub|sig)(\\.mldsa)?$`)]);
  return { published: pub, fingerprint: (out.match(/fingerprint ([0-9a-f]{16})/) || [])[1],
           mldsa_fingerprint: (out.match(/ML-DSA fingerprint ([0-9a-f]+)/) || [])[1] };
}

async function localFingerprints() {
  // the trust root comes from the clinic's staff, never through the job channel (which the aggregator carries):
  // typed into the page, or a file on the clinic's own disk (/data, a file picker in real use)
  const box = document.getElementById("fps");
  if (box && box.value.trim()) return JSON.parse(box.value);
  const r = await fetch("/data/fingerprints.json");
  if (!r.ok) refuse("pin needs the fingerprints of all clinics, entered at this clinic (obtained outside the server's channel)");
  return r.json();
}

async function jobPin(job) {
  await syncIn();
  const c = await consortium();
  let how;
  if (job.trust_dir) { if (!SIM) refuse("pin without fingerprints only in a simulation (?sim=1)"); how = () => ["-trust-dir"]; }
  else {
    const f = await localFingerprints();
    how = (k) => (Array.isArray(f[k]) && f[k].length === c.parties ? ["-fingerprints", f[k].join(",")] : refuse(`no ${k} for all ${c.parties} clinics`));
  }
  await must("mhe", ["pin", "-dir", "/srv", "-state", "/state", ...how("fingerprints")]);
  if (c.pqsig) await must("sig", ["pin", "-dir", "/srv", "-state", "/state", ...how("mldsa_fingerprints")]);
  return {};
}

async function jobPq(job) {
  await syncIn();
  const c = await consortium();
  if (!c.pq) refuse("the consortium has no ML-KEM layer");
  if (job.kind === "pqkey") {
    if (!has("/state/mhe_pins.json")) refuse("pin the clinics' keys first");
    await must("pq", ["keygen", "-dir", "/srv", "-state", "/state"]);
    if (c.pqsig) await attest("/srv", `mhe_pq_${P}.pub`);
    return { published: await publish([`mhe_pq_${P}.pub`, `mhe_pq_${P}.pub.sig`, ...(c.pqsig ? [`mhe_pq_${P}.pub.mldsa`] : [])],
                                      [new RegExp(`^mhe_pq_${P}\\.pub(\\.sig|\\.mldsa)?$`)]) };
  }
  if (job.kind === "pqpair") {
    await keycheck({ cpk: false, pq: true });
    await must("pq", ["pairgen", "-dir", "/srv", "-state", "/state"]);
    const pub = [];
    for (let j = P + 1; j < c.parties; j++) {
      const n = `mhe_pqpair_${P}_to_${j}.bin`;
      if (!has("/srv/" + n)) continue;
      if (c.pqsig) await attest("/srv", n);
      pub.push(n, n + ".sig", ...(c.pqsig ? [n + ".mldsa"] : []));
    }
    return { published: await publish(pub, [new RegExp(`^mhe_pqpair_${P}_to_\\d+\\.bin(\\.sig|\\.mldsa)?$`)]) };
  }
  await keycheck({ cpk: false, pq: true, pairs: true });
  await must("pq", ["pairopen", "-dir", "/srv", "-state", "/state"]);
  return {};
}

// ------------------------------------------------------------------------------------------- a round
const model = () => (has("/state/model.json") ? rdJSON("/state/model.json") : { rounds: 0, applied: [] });

async function stats(c, job) {      // images -> frozen ViT-S -> pack(G, C) as core/analytic.py (no counts, as clinic_tool)
  const d = c.feature_dim, K = c.classes.length;
  if (!session) {
    ort.env.wasm.wasmPaths = "/build/"; ort.env.wasm.numThreads = job.threads || navigator.hardwareConcurrency;
    session = await ort.InferenceSession.create("/build/vit_small_patch16_224.onnx", { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  }
  const man = await (await fetch("/data/manifest.json")).json();        // the clinic's own disk (a file picker in real use)
  if (man.K !== K) refuse("the images' classes differ from the consortium's");
  const spent = new Set(has("/state/submitted.json") ? rdJSON("/state/submitted.json") : []);
  const G = new Float64Array(d * d), Cm = new Float64Array(d * K), canvas = new OffscreenCanvas(224, 224);
  const ctx = canvas.getContext("2d", { willReadFrequently: true }), fresh = [], B = 16;
  const files = [];
  const own = `clinic${P}`;                // the clinic's own images (a file picker in real use), whatever the job says
  for (const f of man.clinics[own]) {
    const blob = await (await fetch(`/data/${own}/${plain(f.file)}`)).blob();
    const h = await sha(await blob.arrayBuffer());
    if (spent.has(h) || fresh.includes(h)) continue;        // every image enters the statistics once
    fresh.push(h); files.push([blob, f.label]);
  }
  for (let s = 0; s < files.length; s += B) {
    const chunk = files.slice(s, s + B), x = new Float32Array(chunk.length * 3 * 50176);
    for (let i = 0; i < chunk.length; i++) {
      const bmp = await createImageBitmap(chunk[i][0], { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      ctx.drawImage(bmp, 0, 0, 224, 224); const px = ctx.getImageData(0, 0, 224, 224).data, o = i * 3 * 50176;
      for (let k = 0; k < 50176; k++) { x[o + k] = (px[4 * k] / 255 - 0.5) / 0.5; x[o + 50176 + k] = (px[4 * k + 1] / 255 - 0.5) / 0.5; x[o + 100352 + k] = (px[4 * k + 2] / 255 - 0.5) / 0.5; }
    }
    const f = (await session.run({ x: new ort.Tensor("float32", x, [chunk.length, 3, 224, 224]) })).f.data;
    for (let i = 0; i < chunk.length; i++) {
      const v = new Float64Array(d); let nn = 0;
      for (let a = 0; a < d; a++) { v[a] = f[i * d + a]; nn += v[a] * v[a]; }
      nn = Math.sqrt(nn) + 1e-12; for (let a = 0; a < d; a++) v[a] /= nn;
      const y = chunk[i][1];
      for (let a = 0; a < d; a++) { const va = v[a]; Cm[a * K + y] += va; const row = a * d; for (let b = a; b < d; b++) G[row + b] += va * v[b]; }
    }
  }
  const nG = d * (d + 1) / 2, vec = new Float64Array(nG + d * K); let p = 0;
  for (let a = 0; a < d; a++) for (let b = a; b < d; b++) vec[p++] = a === b ? G[a * d + b] : G[a * d + b] * Math.SQRT2;
  vec.set(Cm, p);
  return { vec, fresh };
}

async function jobEncrypt(job) {
  await syncIn();
  const tc = performance.now();
  const c = await keycheck(), r = model().rounds + 1, n = c.parties, check_ms = performance.now() - tc;
  const peers = Array.from({ length: n }, (_, i) => i);
  const name = `upd_${P}_r${r}.npz`;
  if (has(`/state/upd_r${r}.npz`)) {          // the update of this round exists: send the same file again
    put("/srv/" + name, rd(`/state/upd_r${r}.npz`));
    return { published: await publish([name], [new RegExp(`^upd_${P}_r\\d+\\.npz$`)]), resent: true };
  }
  const t0 = performance.now();
  const { vec, fresh } = await stats(c, job);
  const tFeat = performance.now();
  put("/p/v.f64", new Uint8Array(vec.buffer));
  await must("mhe", ["encrypt", "-dir", "/srv", "-in", "/p/v.f64", "-out", "/p/u.ct"]);
  await must("pairmask", ["-dir", "/srv", "-state", "/state", "-round", r, "-peers", peers.join(","), "-in", "/p/u.ct", "-out", "/p/u.ct"]);
  if (c.pq) {
    for (let q = 0; q < n; q++) if (q !== P && !has(`/state/mhe_pqpair_${q}.key`)) refuse("ML-KEM layer not set up (pqkey, pqpair, pqopen)");
    await must("pq", ["mask", "-dir", "/srv", "-state", "/state", "-round", r, "-peers", peers.join(","), "-in", "/p/u.ct", "-out", "/p/u.ct"]);
  }
  await must("mhe", ["sign", "-state", "/state", "-in", "/p/u.ct", "-context", updContext(P, r), "-out", "/p/u.sig"]);
  const meta = { n_floats: vec.length, feature_dim: c.feature_dim, n_classes: c.classes.length, dp: null,
                 created: new Date().toISOString().replace("T", " ").substring(0, 19), scheme: "threshold", party: P, round: r };
  if (c.pqsig) {
    await must("sig", ["sign", "-state", "/state", "-in", "/p/u.ct", "-context", "mldsa|" + updContext(P, r), "-out", "/p/u.mldsa"]);
    meta.mldsa = hex(rd("/p/u.mldsa"));
  }
  const file = saveUpdate([rd("/p/u.ct"), rd("/p/u.sig")], meta);
  put(`/state/upd_r${r}.npz`, file); put("/srv/" + name, file);
  putJSON("/state/last_update.json", { round: r, sha256: await sha(rd("/p/u.ct")), peers });
  putJSON("/state/submitted.json", [...(has("/state/submitted.json") ? rdJSON("/state/submitted.json") : []), ...fresh]);
  await publish([name], [new RegExp(`^upd_${P}_r\\d+\\.npz$`)]);
  return { published: [name], images: fresh.length, round: r, check_ms, features_ms: tFeat - t0, crypto_ms: performance.now() - tFeat, update_bytes: file.length };
}

async function verifiedSum(c, files, r) {   // as clinic_tool._mhe_sum (+ ML-DSA): signatures, all clinics, one round
  const n = c.parties, K = c.classes.length, d = c.feature_dim;
  if (!Array.isArray(files) || files.length !== n) refuse(`updates of ALL ${n} clinics are required`);
  rmdir("/d"); fs.mkdirp("/d");
  const parties = new Set(), hashes = [], cts = [];
  for (let i = 0; i < n; i++) {
    const { blobs, meta } = loadUpdate(rd(srv(files[i])));
    if (meta.scheme !== "threshold" || blobs.length !== 2) refuse(`${files[i]}: not a threshold-mode update`);
    const q = meta.party;
    if (!Number.isInteger(q) || q < 0 || q >= n || parties.has(q)) refuse(`${files[i]}: clinic ${q} missing or twice`);
    if (meta.round !== r) refuse(`${files[i]}: round ${meta.round}, this clinic is at round ${r}`);
    if (meta.n_floats !== d * (d + 1) / 2 + d * K || meta.feature_dim !== d || meta.n_classes !== K) refuse(`${files[i]}: incompatible update`);
    put(`/d/u${i}.ct`, blobs[0]); put(`/d/u${i}.sig`, blobs[1]);
    if ((await go("mhe", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", `/d/u${i}.ct`, "-context", updContext(q, r), "-sig", `/d/u${i}.sig`])).code !== 0)
      refuse(`${files[i]}: invalid Ed25519 signature of clinic ${q}`);
    if (c.pqsig) {
      if (!meta.mldsa) refuse(`${files[i]}: no ML-DSA signature (the consortium uses hybrid signatures)`);
      put(`/d/u${i}.mldsa`, unhex(meta.mldsa));
      if ((await go("sig", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", `/d/u${i}.ct`, "-context", "mldsa|" + updContext(q, r), "-sig", `/d/u${i}.mldsa`])).code !== 0)
        refuse(`${files[i]}: invalid ML-DSA signature of clinic ${q}`);
    }
    parties.add(q); hashes.push(await sha(blobs[0])); cts.push(`/d/u${i}.ct`);
  }
  await must("mhe", ["add", "-dir", "/srv", "-out", "/d/sum.ct", ...cts]);
  return { digest: await sha(rd("/d/sum.ct")), hashes, parties: [...parties].sort((a, b) => a - b) };
}

async function jobDecshare(job) {
  await syncIn();
  const c = await keycheck(), r = model().rounds + 1;
  const v = await verifiedSum(c, job.updates, r);
  const own = has("/state/last_update.json") ? rdJSON("/state/last_update.json") : null;
  if (!own || own.round !== r) refuse("this clinic has not sent an update in the current round");
  if (!v.hashes.includes(own.sha256)) refuse("this clinic's own update is not in the sum; no share issued");
  if (v.parties.join(",") !== own.peers.join(",")) refuse("the sum holds other clinics than this clinic masked for");
  const mark = `/state/share_round_${r}.txt`;
  if (has(mark) && dec.decode(rd(mark)) !== v.digest) refuse("a share for a DIFFERENT sum was already issued in this round");
  put(mark, enc.encode(v.digest));
  if (c.pq) {
    await must("mhe", ["decshare", "-dir", "/srv", "-state", "/state", "-in", "/d/sum.ct", "-out", "/d/plain.bin"]);
    await must("pq", ["hseal", "-dir", "/srv", "-state", "/state", "-to", "all", "-in", "/d/plain.bin", "-out", "/d/sh.bin"]);
    fs.unlink("/d/plain.bin", () => {});
  } else {
    await must("mhe", ["decshare", "-dir", "/srv", "-state", "/state", "-in", "/d/sum.ct", "-out", "/d/sh.bin", "-seal"]);
  }
  const name = `share_${P}_r${r}.npz`;
  put("/srv/" + name, saveUpdate([rd("/d/sh.bin")], { scheme: "threshold", sum_sha256: v.digest, pq: !!c.pq,
                                                      created: new Date().toISOString().replace("T", " ").substring(0, 19) }));
  return { published: await publish([name], [new RegExp(`^share_${P}_r\\d+\\.npz$`)]), sum_sha256: v.digest };
}

async function jobApply(job) {
  await syncIn();
  const c = await keycheck(), m = model(), r = m.rounds + 1;
  const v = await verifiedSum(c, job.updates, r);
  if (m.applied.includes(v.digest)) refuse("this sum was already applied");
  if (!Array.isArray(job.shares) || job.shares.length !== c.parties) refuse(`exactly ${c.parties} decryption shares are required`);
  const sh = [];
  for (let i = 0; i < job.shares.length; i++) {
    const { blobs, meta } = loadUpdate(rd(srv(job.shares[i])));
    if (meta.sum_sha256 !== v.digest) refuse(`${job.shares[i]}: share issued for a different sum`);
    if (!!meta.pq !== !!c.pq) refuse(`${job.shares[i]}: share with the wrong sealing`);
    put(`/d/s${i}.bin`, blobs[0]);
    if (c.pq) { await must("pq", ["hopen", "-state", "/state", "-in", `/d/s${i}.bin`, "-out", `/d/s${i}.open`]); sh.push(`/d/s${i}.open`); }
    else sh.push(`/d/s${i}.bin`);
  }
  await must("mhe", ["combinedec", "-dir", "/srv", ...(c.pq ? [] : ["-state", "/state"]), "-in", "/d/sum.ct", "-out", "/p/sum.f64", ...sh]);
  rmdir("/d");
  const b = rd("/p/sum.f64"), nf = c.feature_dim * (c.feature_dim + 1) / 2 + c.feature_dim * c.classes.length;
  const x = new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + 8 * nf));
  let big = 0; for (const t of x) big = Number.isFinite(t) ? Math.max(big, Math.abs(t)) : Infinity;
  // every image adds at most 1 to each statistic; a sum that is not the honest sum of the round is noise of 2^80
  if (big > 1e9) { fs.unlink("/p/sum.f64", () => {}); refuse(`the sum does not decrypt to statistics (values up to ${big.toExponential(1)}); nothing applied`); }
  const acc = has("/state/model.f64") ? new Float64Array(rd("/state/model.f64").slice().buffer) : new Float64Array(nf);
  for (let i = 0; i < nf; i++) acc[i] += x[i];
  put("/state/model.f64", new Uint8Array(acc.buffer));
  putJSON("/state/model.json", { rounds: r, applied: [...m.applied, v.digest] });
  return { round: r, max_abs: big };
}

// ------------------------------------------------------------------------------------------- the job loop
async function doJob(job) {
  const t0 = performance.now(); const res = { id: job.id, kind: job.kind };
  try {
    if (job.kind === "keyshare") Object.assign(res, await jobKeyshare());
    else if (job.kind === "pin") Object.assign(res, await jobPin(job));
    else if (["pqkey", "pqpair", "pqopen"].includes(job.kind)) Object.assign(res, await jobPq(job));
    else if (job.kind === "encrypt") Object.assign(res, await jobEncrypt(job));
    else if (job.kind === "decshare") Object.assign(res, await jobDecshare(job));
    else if (job.kind === "apply") Object.assign(res, await jobApply(job));
    else if (job.kind === "memory" && TEST) {             // experiment only: which files the tab holds
      const st = fs.list("/state"), pf = fs.list("/p");
      for (const [path, name] of [...st, ...pf].map(([p]) => [p, p.replace(/\//g, "__")]))   // to the page's own origin
        await fetch("/debug/" + name, { method: "PUT", body: rd(path) });
      await fetch("/debug/memory.json", { method: "PUT", body: enc.encode(JSON.stringify({ state: st, p: pf })) });
    } else refuse(`job '${job.kind}' is not a step of the clinic protocol`);
  } catch (e) {
    res.refused = e instanceof Refused; res.error = e instanceof Refused ? e.message : String(e && e.stack || e);
  }
  rmdir("/ks"); rmdir("/chk"); rmdir("/d");
  if (ignored.length) res.ignored_names = ignored.splice(0);
  res.ms = performance.now() - t0; res.log = fs.log.splice(0).slice(-20);      // what the programs printed (no key or plaintext values)
  say(`job ${job.id} ${job.kind}: ${res.error ? "REFUSED " + res.error : "ok"} (${res.ms.toFixed(0)} ms)`);
  await fetch(AGG + "/api/done", { method: "POST", body: JSON.stringify(res) });
}

(async () => {
  fs.mkdirp("/srv"); fs.mkdirp("/state"); fs.mkdirp("/p");
  say(`clinic ${P}; crossOriginIsolated=${crossOriginIsolated}; test=${TEST}; sim=${SIM}`);
  const t0 = performance.now(); await loadModules();
  await fetch(AGG + "/api/hello", { method: "POST", body: JSON.stringify({ party: P, app: true, coi: crossOriginIsolated, cores: navigator.hardwareConcurrency, ua: navigator.userAgent, compile_ms: performance.now() - t0 }) });
  for (;;) {
    const r = await fetch(`${AGG}/api/job?party=${P}`);
    if (r.status === 204) { await new Promise((ok) => setTimeout(ok, 100)); continue; }
    const job = await r.json(); if (job.kind === "quit") { say("done"); break; }
    await doJob(job);
  }
})();
