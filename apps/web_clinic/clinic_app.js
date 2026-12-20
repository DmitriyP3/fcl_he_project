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
//
// Checks against a participant (consortia made with participant checks, as apps/clinic_tool.py): every update
// declares its number of images, bound into its signatures; announce signs the number of new images before a round,
// and encrypt refuses (nothing spent) a round in which some clinic's statistics would reach another clinic (nearly)
// alone; decshare refuses such a sum; after decryption trace(G) must equal the declared total, otherwise nothing is
// applied and the clinic blocks itself; with hold-out images on the clinic's own disk (manifest 'holdout') the joint
// model of a round is kept only if it is not worse on them than the model of the clinic's own data.
//
// The state is kept in the page origin's IndexedDB after every step and loaded when the page opens; backup seals it
// under a password typed into the page (PBKDF2-SHA256, 600000 iterations -> AES-256-GCM) for download, restore
// opens such a file into an empty state and refuses a backup older than this clinic's latest update on the server.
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
// with participant checks the declared number of images is bound into the signature of an update
const updContext = (c, q, r, n) => `update|party=${q}|round=${r}` + (c.participant_checks ? `|n=${n}` : "");
const annContext = (q, r) => `announce|party=${q}|round=${r}`;
const minOthers = (c) => (Number.isInteger(c.min_others) ? c.min_others : 1);

function declared(meta, what) {
  const n = meta.n_images;
  if (!Number.isInteger(n) || n < 0) refuse(`${what || "update"} of clinic ${meta.party}: no valid declared number of images (n_images)`);
  return n;
}

// (v, j, rest) if the clinics other than a clinic v with images and another clinic j hold fewer than m images: j would
// learn v's statistics (nearly) alone from the decrypted sum
function isolated(counts, nParties, m) {
  const tot = Object.values(counts).reduce((a, b) => a + b, 0);
  for (const [vs, nv] of Object.entries(counts).sort((a, b) => a[0] - b[0])) {
    const v = Number(vs);
    if (nv <= 0) continue;
    for (let j = 0; j < nParties; j++) if (j !== v && tot - nv - (counts[j] || 0) < m) return [v, j, tot - nv - (counts[j] || 0)];
  }
  return null;
}
const isoMsg = ([v, j, rest], m) => `clinic ${j} would get the statistics of clinic ${v} (nearly) alone: the other clinics declared ${rest} images, fewer than min_others = ${m}`;

function notBlocked() {
  if (has("/state/blocked.json")) {
    const b = rdJSON("/state/blocked.json");
    refuse(`this clinic is blocked: ${b.reason} (round ${b.round}). Some clinic sent statistics that do not match what it declared; the consortium has to be set up again`);
  }
}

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
  return { published: pub, fingerprint: (out.match(/fingerprint ([0-9a-f]{64})/) || [])[1],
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
const f64 = (p) => { const b = rd(p); return new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
const nPacked = (c) => c.feature_dim * (c.feature_dim + 1) / 2 + c.feature_dim * c.classes.length;

async function manifest(c) {     // the clinic's own disk (a file picker in real use)
  const man = await (await fetch("/data/manifest.json")).json();
  if (man.K !== c.classes.length) refuse("the images' classes differ from the consortium's");
  return man;
}

async function freshImages(c) {       // the clinic's own images not sent before (every image enters the statistics once)
  const man = await manifest(c), own = `clinic${P}`;       // its own folder, whatever the job says
  const spent = new Set(has("/state/submitted.json") ? rdJSON("/state/submitted.json") : []);
  const files = [], fresh = [];
  for (const f of man.clinics[own] || []) {
    const blob = await (await fetch(`/data/${own}/${plain(f.file)}`)).blob();
    const h = await sha(await blob.arrayBuffer());
    if (spent.has(h) || fresh.includes(h)) continue;
    fresh.push(h); files.push([blob, f.label]);
  }
  return { files, fresh };
}

async function featuresOf(c, files, job, each) {   // images -> frozen ViT-S -> unit-norm CLS features, one call per image
  const d = c.feature_dim, B = 16;
  if (!session) {
    ort.env.wasm.wasmPaths = "/build/"; ort.env.wasm.numThreads = (job && job.threads) || navigator.hardwareConcurrency;
    session = await ort.InferenceSession.create("/build/vit_small_patch16_224.onnx", { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  }
  const canvas = new OffscreenCanvas(224, 224), ctx = canvas.getContext("2d", { willReadFrequently: true });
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
      each(v, chunk[i][1]);
    }
  }
}

async function stats(c, files, job) {      // pack(G, C) as core/analytic.py (no counts, as clinic_tool)
  const d = c.feature_dim, K = c.classes.length;
  const G = new Float64Array(d * d), Cm = new Float64Array(d * K);
  await featuresOf(c, files, job, (v, y) => {
    for (let a = 0; a < d; a++) { const va = v[a]; Cm[a * K + y] += va; const row = a * d; for (let b = a; b < d; b++) G[row + b] += va * v[b]; }
  });
  const vec = new Float64Array(nPacked(c)); let p = 0;
  for (let a = 0; a < d; a++) for (let b = a; b < d; b++) vec[p++] = a === b ? G[a * d + b] : G[a * d + b] * Math.SQRT2;
  vec.set(Cm, p);
  return vec;
}

function unpackVec(c, vec) {       // core/analytic.unpack: full symmetric G (d x d) and C (d x K), row-major
  const d = c.feature_dim, K = c.classes.length, G = new Float64Array(d * d); let p = 0;
  for (let a = 0; a < d; a++) for (let b = a; b < d; b++) { const g = a === b ? vec[p] : vec[p] / Math.SQRT2; G[a * d + b] = g; G[b * d + a] = g; p++; }
  return { G, C: vec.subarray(p, p + d * K) };
}

function traceOf(c, vec) {
  const d = c.feature_dim; let t = 0, p = 0;
  for (let a = 0; a < d; a++) { t += vec[p]; p += d - a; }
  return t;
}

function cholSolver(G, d, ridge) {    // Cholesky of G + ridge I; returns a solver of (G + ridge I) z = b
  const L = Float64Array.from(G); for (let a = 0; a < d; a++) L[a * d + a] += ridge;
  for (let j = 0; j < d; j++) {
    let s = L[j * d + j]; for (let k = 0; k < j; k++) s -= L[j * d + k] * L[j * d + k];
    if (!(s > 0)) return null;
    L[j * d + j] = Math.sqrt(s);
    for (let i = j + 1; i < d; i++) { let t = L[i * d + j]; for (let k = 0; k < j; k++) t -= L[i * d + k] * L[j * d + k]; L[i * d + j] = t / L[j * d + j]; }
  }
  return (bvec) => {
    const z = new Float64Array(d);
    for (let i = 0; i < d; i++) { let t = bvec[i]; for (let q = 0; q < i; q++) t -= L[i * d + q] * z[q]; z[i] = t / L[i * d + i]; }
    for (let i = d - 1; i >= 0; i--) { let t = z[i]; for (let q = i + 1; q < d; q++) t -= L[q * d + i] * z[q]; z[i] = t / L[i * d + i]; }
    return z;
  };
}

function sumCheck(c, vec, N, noiseVar) {  // core/sumcheck.check_sum: C consistent with G and the declared count
  const d = c.feature_dim, K = c.classes.length, { G, C } = unpackVec(c, vec), Z = 6;
  const sigma = Math.sqrt(Math.max(noiseVar, 0));
  const col = (k) => { const v = new Float64Array(d); for (let a = 0; a < d; a++) v[a] = C[a * K + k]; return v; };
  let colSum = 0;
  for (let k = 0; k < K; k++) { let s = 0; for (let a = 0; a < d; a++) s += C[a * K + k] ** 2; colSum += Math.sqrt(s); }
  const tolA = 1e-6 * N + 1e-3 + K * sigma * (Math.sqrt(d) + Z);
  // (sum_check amendment 3) G must be positive semidefinite: Cholesky of G + tolE I succeeds iff lambda_min(G) > -tolE;
  // the quadratic form uses G + 2 tolE I, positive definite whenever that passes (as core/sumcheck.check_sum)
  const tolE = 1e-6 * N + 1e-4 + Z / 2 * sigma * 2 * Math.sqrt(d), eps = 2 * tolE;
  const psdOk = cholSolver(G, d, tolE) !== null;
  const solveA = psdOk ? cholSolver(G, d, eps) : null;
  if (!solveA) return { ok: false, psd_ok: psdOk, tol_eig: tolE, col_norm_sum: colSum, quad: Infinity, tol_col_norm: tolA, tol_quad: 0, declared: N, eps };
  let quad = 0, ac2 = 0;
  for (let k = 0; k < K; k++) { const ck = col(k), z = solveA(ck); for (let a = 0; a < d; a++) { quad += ck[a] * z[a]; ac2 += z[a] * z[a]; } }
  let tolB = 1e-6 * N + 1e-3;
  if (sigma > 0) {                       // E with sd sigma: tr(E^T A E) and the cross term, as in core/sumcheck.py
    let trA = 0, fro2 = 0;
    for (let i = 0; i < d; i++) { const e = new Float64Array(d); e[i] = 1; const z = solveA(e); trA += z[i]; for (let a = 0; a < d; a++) fro2 += z[a] * z[a]; }
    tolB += sigma ** 2 * K * trA + Z * sigma ** 2 * Math.sqrt(2 * K) * Math.sqrt(fro2) + Z * 2 * sigma * Math.sqrt(ac2);
  }
  return { ok: colSum <= N + tolA && quad <= N + tolB, psd_ok: true, tol_eig: tolE, col_norm_sum: colSum, quad, tol_col_norm: tolA, tol_quad: tolB, declared: N, eps };
}

function ridgeAccuracy(c, vec, lam, H) {   // core/analytic.solve on the classes seen, accuracy on the hold-out features
  const d = c.feature_dim, K = c.classes.length, { G, C } = unpackVec(c, vec);
  const known = []; for (let k = 0; k < K; k++) { let s = 0; for (let a = 0; a < d; a++) s += Math.abs(C[a * K + k]); if (s > 1e-9) known.push(k); }
  if (!known.length) return 0;
  const L = Float64Array.from(G); for (let a = 0; a < d; a++) L[a * d + a] += lam;
  for (let j = 0; j < d; j++) {          // Cholesky, lower triangle in place
    let s = L[j * d + j]; for (let k = 0; k < j; k++) s -= L[j * d + k] * L[j * d + k];
    if (!(s > 0)) refuse("hold-out check: the statistics are not positive definite");
    L[j * d + j] = Math.sqrt(s);
    for (let i = j + 1; i < d; i++) { let t = L[i * d + j]; for (let k = 0; k < j; k++) t -= L[i * d + k] * L[j * d + k]; L[i * d + j] = t / L[j * d + j]; }
  }
  const W = known.map((k) => {
    const z = new Float64Array(d);
    for (let i = 0; i < d; i++) { let t = C[i * K + k]; for (let q = 0; q < i; q++) t -= L[i * d + q] * z[q]; z[i] = t / L[i * d + i]; }
    for (let i = d - 1; i >= 0; i--) { let t = z[i]; for (let q = i + 1; q < d; q++) t -= L[q * d + i] * z[q]; z[i] = t / L[i * d + i]; }
    return z;
  });
  let right = 0;
  for (const [f, y] of H) {
    let best = -Infinity, arg = -1;
    W.forEach((w, i) => { let s = 0; for (let a = 0; a < d; a++) s += f[a] * w[a]; if (s > best) { best = s; arg = known[i]; } });
    right += arg === y;
  }
  return right / H.length;
}

async function holdout(c, man) {        // the clinic's own labelled hold-out images (cached in the state by their hashes)
  const list = (man.holdout || {})[`clinic${P}`];
  if (!Array.isArray(list) || !list.length) return null;
  const files = [], hs = [];
  for (const f of list) {
    const blob = await (await fetch(`/data/clinic${P}_holdout/${plain(f.file)}`)).blob();
    hs.push(await sha(await blob.arrayBuffer())); files.push([blob, f.label]);
  }
  const key = await sha(enc.encode(hs.join(",")));
  if (has("/state/holdout.json") && rdJSON("/state/holdout.json").key === key) {
    const F = f64("/state/holdout.f64"), y = rdJSON("/state/holdout.json").y, d = c.feature_dim;
    return y.map((l, i) => [F.subarray(i * d, (i + 1) * d), l]);
  }
  const H = [];
  await featuresOf(c, files, null, (v, y) => H.push([v, y]));
  const all = new Float64Array(H.length * c.feature_dim); H.forEach(([v], i) => all.set(v, i * c.feature_dim));
  put("/state/holdout.f64", new Uint8Array(all.buffer)); putJSON("/state/holdout.json", { key, y: H.map(([, y]) => y) });
  return H;
}

async function verifyAnnouncements(c, r, nOwn, list) {
  if (!Array.isArray(list) || !list.length) refuse("no announcements given");
  const counts = {};
  rmdir("/a"); fs.mkdirp("/a");
  for (const f of list) {
    let rec;
    try { rec = JSON.parse(dec.decode(rd(srv(f)))); } catch (e) { if (e instanceof Refused) throw e; refuse(`${f}: not an announcement`); }
    const q = rec.party;
    if (!Number.isInteger(q) || q < 0 || q >= c.parties) refuse(`${f}: no clinic ${q} in the consortium`);
    if (rec.round !== r) refuse(`${f}: announcement of round ${rec.round}, this clinic is at round ${r}`);
    if (q in counts) refuse(`two announcements of clinic ${q}`);
    const n = declared({ n_images: rec.n_images, party: q }, "announcement");
    put(`/a/${q}.txt`, enc.encode(`n=${n}`)); put(`/a/${q}.sig`, unhex(String(rec.sig || "")));
    if ((await go("mhe", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", `/a/${q}.txt`, "-context", annContext(q, r), "-sig", `/a/${q}.sig`])).code !== 0)
      refuse(`${f}: invalid signature of clinic ${q}`);
    if (c.pqsig) {
      put(`/a/${q}.mldsa`, unhex(String(rec.mldsa || "")));
      if ((await go("sig", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", `/a/${q}.txt`, "-context", "mldsa|" + annContext(q, r), "-sig", `/a/${q}.mldsa`])).code !== 0)
        refuse(`${f}: invalid ML-DSA signature of clinic ${q}`);
    }
    counts[q] = n;
  }
  rmdir("/a");
  if (Object.keys(counts).length !== c.parties) refuse(`announcements of clinics ${Object.keys(counts)}, the round has all ${c.parties} clinics`);
  if (counts[P] !== nOwn) refuse(`this clinic announced ${counts[P]} images, its own disk now holds ${nOwn} new ones: announce again`);
  return counts;
}

async function jobAnnounce() {
  await syncIn(); notBlocked();
  const c = await keycheck();
  if (!c.participant_checks) refuse("announce is for consortia with participant checks");
  const r = model().rounds + 1, n = (await freshImages(c)).files.length, name = `ann_${P}_r${r}.json`;
  const ts = performance.now();
  put("/p/a.txt", enc.encode(`n=${n}`));
  await must("mhe", ["sign", "-state", "/state", "-in", "/p/a.txt", "-context", annContext(P, r), "-out", "/p/a.sig"]);
  const rec = { party: P, round: r, n_images: n, sig: hex(rd("/p/a.sig")) };
  if (c.pqsig) {
    await must("sig", ["sign", "-state", "/state", "-in", "/p/a.txt", "-context", "mldsa|" + annContext(P, r), "-out", "/p/a.mldsa"]);
    rec.mldsa = hex(rd("/p/a.mldsa"));
  }
  for (const x of ["/p/a.txt", "/p/a.sig", "/p/a.mldsa"]) fs.unlink(x, () => {});
  put("/srv/" + name, enc.encode(JSON.stringify(rec)));
  return { published: await publish([name], [new RegExp(`^ann_${P}_r\\d+\\.json$`)]), images: n, round: r, sign_ms: performance.now() - ts };
}

async function jobEncrypt(job) {
  await syncIn(); notBlocked();
  const tc = performance.now();
  const c = await keycheck(), r = model().rounds + 1, n = c.parties;
  const peers = Array.from({ length: n }, (_, i) => i);
  const name = `upd_${P}_r${r}.npz`;
  if (has(`/state/upd_r${r}.npz`)) {          // the update of this round exists: send the same file again
    put("/srv/" + name, rd(`/state/upd_r${r}.npz`));
    return { published: await publish([name], [new RegExp(`^upd_${P}_r\\d+\\.npz$`)]), resent: true };
  }
  const key_check_ms = performance.now() - tc, ti = performance.now();
  const { files, fresh } = await freshImages(c);
  const images_ms = performance.now() - ti, ta = performance.now();
  if (c.participant_checks && job.announcements) {
    // before anything is encrypted or recorded: a thin round is postponed, nothing is spent
    const iso = isolated(await verifyAnnouncements(c, r, files.length, job.announcements), n, minOthers(c));
    if (iso) refuse(`round ${r} postponed: ${isoMsg(iso, minOthers(c))}; nothing encrypted or recorded, announce again when more clinics have new images`);
  }
  const announcement_check_ms = performance.now() - ta, check_ms = key_check_ms + announcement_check_ms;
  const t0 = performance.now();
  const vec = await stats(c, files, job);
  const tFeat = performance.now();
  put("/p/v.f64", new Uint8Array(vec.buffer));
  await must("mhe", ["encrypt", "-dir", "/srv", "-in", "/p/v.f64", "-out", "/p/u.ct"]);
  await must("pairmask", ["-dir", "/srv", "-state", "/state", "-round", r, "-peers", peers.join(","), "-in", "/p/u.ct", "-out", "/p/u.ct"]);
  if (c.pq) {
    for (let q = 0; q < n; q++) if (q !== P && !has(`/state/mhe_pqpair_${q}.key`)) refuse("ML-KEM layer not set up (pqkey, pqpair, pqopen)");
    await must("pq", ["mask", "-dir", "/srv", "-state", "/state", "-round", r, "-peers", peers.join(","), "-in", "/p/u.ct", "-out", "/p/u.ct"]);
  }
  const ctx = updContext(c, P, r, files.length);
  await must("mhe", ["sign", "-state", "/state", "-in", "/p/u.ct", "-context", ctx, "-out", "/p/u.sig"]);
  const meta = { n_floats: vec.length, feature_dim: c.feature_dim, n_classes: c.classes.length, dp: null,
                 created: new Date().toISOString().replace("T", " ").substring(0, 19), scheme: "threshold", party: P, round: r };
  if (c.participant_checks) meta.n_images = files.length;
  if (c.pqsig) {
    await must("sig", ["sign", "-state", "/state", "-in", "/p/u.ct", "-context", "mldsa|" + ctx, "-out", "/p/u.mldsa"]);
    meta.mldsa = hex(rd("/p/u.mldsa"));
  }
  const file = saveUpdate([rd("/p/u.ct"), rd("/p/u.sig")], meta);
  put(`/state/upd_r${r}.npz`, file); put("/srv/" + name, file);
  put(`/state/own_round_${r}.f64`, new Uint8Array(vec.buffer));     // own statistics of the round (hold-out check)
  putJSON("/state/last_update.json", { round: r, sha256: await sha(rd("/p/u.ct")), peers });
  putJSON("/state/submitted.json", [...(has("/state/submitted.json") ? rdJSON("/state/submitted.json") : []), ...fresh]);
  await publish([name], [new RegExp(`^upd_${P}_r\\d+\\.npz$`)]);
  return { published: [name], images: files.length, round: r, check_ms, key_check_ms, announcement_check_ms, images_ms, features_ms: tFeat - t0, crypto_ms: performance.now() - tFeat, update_bytes: file.length };
}

async function verifiedSum(c, files, r) {   // as clinic_tool._mhe_sum (+ ML-DSA): signatures, all clinics, one round
  const n = c.parties, K = c.classes.length, d = c.feature_dim;
  if (!Array.isArray(files) || files.length !== n) refuse(`updates of ALL ${n} clinics are required`);
  rmdir("/d"); fs.mkdirp("/d");
  const parties = new Set(), hashes = [], cts = [], metas = [];
  for (let i = 0; i < n; i++) {
    const { blobs, meta } = loadUpdate(rd(srv(files[i])));
    if (meta.scheme !== "threshold" || blobs.length !== 2) refuse(`${files[i]}: not a threshold-mode update`);
    const q = meta.party;
    if (!Number.isInteger(q) || q < 0 || q >= n || parties.has(q)) refuse(`${files[i]}: clinic ${q} missing or twice`);
    if (meta.round !== r) refuse(`${files[i]}: round ${meta.round}, this clinic is at round ${r}`);
    if (meta.n_floats !== d * (d + 1) / 2 + d * K || meta.feature_dim !== d || meta.n_classes !== K) refuse(`${files[i]}: incompatible update`);
    if (c.participant_checks) declared(meta);
    const ctx = updContext(c, q, r, meta.n_images);
    put(`/d/u${i}.ct`, blobs[0]); put(`/d/u${i}.sig`, blobs[1]);
    if ((await go("mhe", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", `/d/u${i}.ct`, "-context", ctx, "-sig", `/d/u${i}.sig`])).code !== 0)
      refuse(`${files[i]}: invalid Ed25519 signature of clinic ${q}`);
    if (c.pqsig) {
      if (!meta.mldsa) refuse(`${files[i]}: no ML-DSA signature (the consortium uses hybrid signatures)`);
      put(`/d/u${i}.mldsa`, unhex(meta.mldsa));
      if ((await go("sig", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", `/d/u${i}.ct`, "-context", "mldsa|" + ctx, "-sig", `/d/u${i}.mldsa`])).code !== 0)
        refuse(`${files[i]}: invalid ML-DSA signature of clinic ${q}`);
    }
    parties.add(q); hashes.push(await sha(blobs[0])); cts.push(`/d/u${i}.ct`); metas.push(meta);
  }
  await must("mhe", ["add", "-dir", "/srv", "-out", "/d/sum.ct", ...cts]);
  return { digest: await sha(rd("/d/sum.ct")), hashes, metas, parties: [...parties].sort((a, b) => a - b) };
}

async function jobDecshare(job) {
  await syncIn(); notBlocked();
  const c = await keycheck(), r = model().rounds + 1;
  const v = await verifiedSum(c, job.updates, r);
  if (c.participant_checks) {
    const counts = {}; for (const m of v.metas) counts[m.party] = declared(m);
    const iso = isolated(counts, c.parties, minOthers(c));
    if (iso) refuse(`${isoMsg(iso, minOthers(c))}; no share issued`);
  }
  const own = has("/state/last_update.json") ? rdJSON("/state/last_update.json") : null;
  if (!own || own.round !== r) refuse("this clinic has not sent an update in the current round");
  if (!v.hashes.includes(own.sha256)) refuse("this clinic's own update is not in the sum; no share issued");
  if (v.parties.join(",") !== own.peers.join(",")) refuse("the sum holds other clinics than this clinic masked for");
  const mark = `/state/share_round_${r}.txt`;
  if (has(mark) && dec.decode(rd(mark)) !== v.digest) refuse("a share for a DIFFERENT sum was already issued in this round");
  put(mark, enc.encode(v.digest));
  if (c.share_commit) return commitShare(c, v, r);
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

// ------------------------------------------------------- commit, then reveal decryption shares (as clinic_tool)
const commitContext = (q, r) => `share-commit|party=${q}|round=${r}`;
const commitMessage = (x) => enc.encode(JSON.stringify({ active: x.active, party: x.party, round: x.round,
                                                          share_sha256: x.share_sha256, sum_sha256: x.sum_sha256 }));

async function commitShare(c, v, r) {    // the plain share stays in /state; only a signed commitment is published
  const plain = `/state/share_plain_round_${r}.bin`, info = plain + ".json";
  const active = [...Array(c.parties).keys()];
  if (!(has(plain) && has(info) && rdJSON(info).sum_sha256 === v.digest)) {
    await must("mhe", ["decshare", "-dir", "/srv", "-state", "/state", "-in", "/d/sum.ct", "-out", plain]);
    putJSON(info, { sum_sha256: v.digest, active });
  }
  const ts = performance.now();
  const rec = { kind: "share_commit", party: P, round: r, sum_sha256: v.digest, share_sha256: await shaFile(plain), active };
  put("/d/c.msg", commitMessage(rec));
  await must("mhe", ["sign", "-state", "/state", "-in", "/d/c.msg", "-context", commitContext(P, r), "-out", "/d/c.sig"]);
  rec.sig = hex(rd("/d/c.sig"));
  if (c.pqsig) {
    await must("sig", ["sign", "-state", "/state", "-in", "/d/c.msg", "-context", "mldsa|" + commitContext(P, r), "-out", "/d/c.mldsa"]);
    rec.mldsa = hex(rd("/d/c.mldsa"));
  }
  const name = `commit_${P}_r${r}.json`;
  put("/srv/" + name, enc.encode(JSON.stringify(rec)));
  return { published: await publish([name], [new RegExp(`^commit_${P}_r\\d+\\.json$`)]), sum_sha256: v.digest,
           commit_ms: performance.now() - ts };
}

async function verifyCommits(c, files, digest, r, active) {   // {clinic: SHA-256 of its plain share}
  const out = {}, sets = new Set();
  if (!Array.isArray(files)) refuse("no share commitments given");
  for (const f of files) {
    let rec;
    try { rec = JSON.parse(dec.decode(rd(srv(f)))); } catch (e) { if (e instanceof Refused) throw e; refuse(`${f}: not a share commitment`); }
    const q = rec.party;
    if (!Number.isInteger(q) || q < 0 || q >= c.parties || q in out) refuse(`${f}: clinic ${q} unknown or committed twice`);
    if (rec.round !== r || rec.sum_sha256 !== digest) refuse(`${f}: commitment of clinic ${q} is for another sum or round (round ${rec.round}); no share is released for this sum`);
    put(`/d/c${q}.msg`, commitMessage(rec)); put(`/d/c${q}.sig`, unhex(String(rec.sig || "")));
    let good = (await go("mhe", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", `/d/c${q}.msg`, "-context", commitContext(q, r), "-sig", `/d/c${q}.sig`])).code === 0;
    if (good && c.pqsig) {
      put(`/d/c${q}.mldsa`, unhex(String(rec.mldsa || "")));
      good = (await go("sig", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", `/d/c${q}.msg`, "-context", "mldsa|" + commitContext(q, r), "-sig", `/d/c${q}.mldsa`])).code === 0;
    }
    if (!good) refuse(`${f}: INVALID signature on the commitment of clinic ${q}; no share is released for this sum`);
    out[q] = rec.share_sha256; sets.add(JSON.stringify(rec.active));
  }
  const want = JSON.stringify(active), got = Object.keys(out).map(Number).sort((a, b) => a - b);
  if (sets.size !== 1 || [...sets][0] !== want || JSON.stringify(got) !== want)
    refuse(`commitments of clinics ${got}; every clinic of the decrypting set ${want} must commit to its share first; no share is released for this sum`);
  return out;
}

// a released share carries a signed receipt of the commitments its clinic verified before releasing it
const receiptContext = (q, r) => `share-reveal|party=${q}|round=${r}`;
const receiptSeen = (com) => Object.keys(com).map(Number).sort((a, b) => a - b).map((q) => [q, com[q]]);
const receiptMessage = (q, r, digest, seen) => enc.encode(JSON.stringify({ party: q, round: r, seen, sum_sha256: digest }));

async function signReceipt(c, r, digest, com) {
  const seen = receiptSeen(com), out = { seen };
  put("/d/r.msg", receiptMessage(P, r, digest, seen));
  await must("mhe", ["sign", "-state", "/state", "-in", "/d/r.msg", "-context", receiptContext(P, r), "-out", "/d/r.sig"]);
  out.seen_sig = hex(rd("/d/r.sig"));
  if (c.pqsig) {
    await must("sig", ["sign", "-state", "/state", "-in", "/d/r.msg", "-context", "mldsa|" + receiptContext(P, r), "-out", "/d/r.mldsa"]);
    out.seen_mldsa = hex(rd("/d/r.mldsa"));
  }
  return out;
}

async function checkReceipt(c, f, meta, r, digest) {   // [clinic, {clinic: share hash it verified}]
  const q = meta.party, bad = () => refuse(`${f}: the share of clinic ${q} carries no valid signed receipt of the commitments it verified; nothing applied`);
  if (!Number.isInteger(q) || q < 0 || q >= c.parties || meta.round !== r) refuse(`${f}: share without a valid clinic and round; nothing applied`);
  if (!Array.isArray(meta.seen)) bad();
  const seen = {};
  for (const x of meta.seen) { if (!Array.isArray(x) || !Number.isInteger(x[0])) bad(); seen[x[0]] = String(x[1]); }
  put(`/d/r${q}.msg`, receiptMessage(q, r, digest, receiptSeen(seen))); put(`/d/r${q}.sig`, unhex(String(meta.seen_sig || "")));
  let good = (await go("mhe", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", `/d/r${q}.msg`, "-context", receiptContext(q, r), "-sig", `/d/r${q}.sig`])).code === 0;
  if (good && c.pqsig) {
    put(`/d/r${q}.mldsa`, unhex(String(meta.seen_mldsa || "")));
    good = (await go("sig", ["verify", "-dir", "/srv", "-state", "/state", "-party", q, "-in", `/d/r${q}.msg`, "-context", "mldsa|" + receiptContext(q, r), "-sig", `/d/r${q}.mldsa`])).code === 0;
  }
  if (!good) bad();
  return [q, seen];
}

async function jobReveal(job) {   // the sealed share, only after every clinic of the set has committed
  await syncIn(); notBlocked();
  const c = await keycheck(), r = model().rounds + 1;
  if (!c.share_commit) refuse("reveal is for consortia with share commitments");
  const v = await verifiedSum(c, job.updates, r);
  const plain = `/state/share_plain_round_${r}.bin`, info = plain + ".json";
  if (!(has(plain) && has(info)) || rdJSON(info).sum_sha256 !== v.digest) refuse("this clinic has not committed to a share for this sum (decshare first)");
  const ts = performance.now(), com = await verifyCommits(c, job.commits, v.digest, r, rdJSON(info).active);
  if (com[P] !== await shaFile(plain)) refuse("this clinic's own commitment is missing or differs from its share");
  const seenF = plain + ".seen.json";
  if (has(seenF)) {
    const old = rdJSON(seenF);
    if (old.sum_sha256 === v.digest && JSON.stringify(old.seen) !== JSON.stringify(receiptSeen(com)))
      refuse("this clinic already released its share under other commitments for this sum; a commitment changed after the release (re-signed); nothing released");
  }
  const receipt = await signReceipt(c, r, v.digest, com);
  putJSON(seenF, { sum_sha256: v.digest, seen: receipt.seen });
  if (c.pq) await must("pq", ["hseal", "-dir", "/srv", "-state", "/state", "-to", "all", "-in", plain, "-out", "/d/sh.bin"]);
  else await must("mhe", ["seal", "-dir", "/srv", "-state", "/state", "-in", plain, "-out", "/d/sh.bin"]);
  const reveal_ms = performance.now() - ts, name = `share_${P}_r${r}.npz`;
  put("/srv/" + name, saveUpdate([rd("/d/sh.bin")], { scheme: "threshold", sum_sha256: v.digest, pq: !!c.pq, party: P, round: r, ...receipt,
                                                      created: new Date().toISOString().replace("T", " ").substring(0, 19) }));
  return { published: await publish([name], [new RegExp(`^share_${P}_r\\d+\\.npz$`)]), sum_sha256: v.digest, reveal_ms };
}

async function jobApply(job) {
  await syncIn(); notBlocked();
  const c = await keycheck(), m = model(), r = m.rounds + 1, d = c.feature_dim, nf = nPacked(c);
  const v = await verifiedSum(c, job.updates, r);
  if (m.applied.includes(v.digest)) refuse("this sum was already applied");
  if (!Array.isArray(job.shares) || job.shares.length !== c.parties) refuse(`exactly ${c.parties} decryption shares are required`);
  const sh = [], t0 = performance.now();
  let com = null;
  const authors = new Set(), resigned = new Set(), witnesses = new Set();
  if (c.share_commit) com = await verifyCommits(c, job.commits, v.digest, r, [...Array(c.parties).keys()]);
  for (let i = 0; i < job.shares.length; i++) {
    const { blobs, meta } = loadUpdate(rd(srv(job.shares[i])));
    if (meta.sum_sha256 !== v.digest) refuse(`${job.shares[i]}: share issued for a different sum`);
    if (!!meta.pq !== !!c.pq) refuse(`${job.shares[i]}: share with the wrong sealing`);
    put(`/d/s${i}.bin`, blobs[0]);
    if (c.pq) { await must("pq", ["hopen", "-state", "/state", "-in", `/d/s${i}.bin`, "-out", `/d/s${i}.open`]); sh.push(`/d/s${i}.open`); }
    else if (com) { await must("mhe", ["open", "-state", "/state", "-in", `/d/s${i}.bin`, "-out", `/d/s${i}.open`]); sh.push(`/d/s${i}.open`); }
    else sh.push(`/d/s${i}.bin`);
    if (com) {
      const [q, seen] = await checkReceipt(c, job.shares[i], meta, r, v.digest);
      if (!(q in com) || authors.has(q)) refuse(`${job.shares[i]}: a share of clinic ${q}, which is not in the decrypting set or released twice; nothing applied`);
      authors.add(q);
      const diff = [...new Set([...Object.keys(com), ...Object.keys(seen)])].map(Number).filter((x) => com[x] !== seen[x]);
      if (diff.length) { diff.forEach((x) => resigned.add(x)); witnesses.add(q); }
      else if (await shaFile(sh[sh.length - 1]) !== com[q])
        refuse(`no released share matches the commitment of clinic(s) [${q}]: that clinic released a share different from the one it committed to (a forged share); nothing applied`);
    }
  }
  const srt = (x) => [...x].sort((a, b) => a - b).join(", ");
  if (com && resigned.size)
    refuse(`the commitments of clinic(s) [${srt(resigned)}] differ from the ones clinic(s) [${srt(witnesses)}] verified before releasing their shares: a commitment was re-signed after the others revealed; nothing applied`);
  if (com && authors.size !== Object.keys(com).length)
    refuse(`no released share matches the commitment of clinic(s) [${srt(Object.keys(com).map(Number).filter((x) => !authors.has(x)))}]: that clinic released no share; nothing applied`);
  const share_check_ms = performance.now() - t0;
  await must("mhe", ["combinedec", "-dir", "/srv", ...(c.pq || c.share_commit ? [] : ["-state", "/state"]), "-in", "/d/sum.ct", "-out", "/p/sum.f64", ...sh]);
  rmdir("/d");
  // the decrypted sum stays in the tab's memory (/p, never persisted or published) until the next apply
  const b = rd("/p/sum.f64"), x = new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + 8 * nf));
  let big = 0; for (const t of x) big = Number.isFinite(t) ? Math.max(big, Math.abs(t)) : Infinity;
  // every image adds at most 1 to each statistic; a sum that is not the honest sum of the round is noise of 2^80
  if (big > 1e9) fs.unlink("/p/sum.f64", () => {});
  if (big > 1e9) refuse(`the sum does not decrypt to statistics (values up to ${big.toExponential(1)}); nothing applied`);
  const dpVar = v.metas.reduce((s, mt) => s + (mt.dp && mt.dp.sigma ? mt.dp.sigma ** 2 : 0), 0);
  const res = { round: r, max_abs: big, share_check_ms }, tk = performance.now();
  if (c.participant_checks) {      // trace(G) of a sum of unit-norm features is its number of images
    const tr = traceOf(c, x), tot = v.metas.reduce((s, mt) => s + declared(mt), 0);
    const tol = 1e-6 * tot + 1e-3 + 6 * Math.sqrt(d * dpVar);
    res.trace = tr; res.declared = tot;
    if (Math.abs(tr - tot) > tol) {
      const reason = `the decrypted sum holds ${tr.toFixed(3)} images (trace of G), the clinics declared ${tot} (tolerance ${tol.toPrecision(3)})`;
      putJSON("/state/blocked.json", { round: r, reason, trace: tr, declared: tot });
      refuse(`${reason}: some clinic sent other statistics than it declared; nothing applied, this clinic is now blocked`);
    }
    const ts = performance.now(), sc = sumCheck(c, x, tot, dpVar);   // C consistent with G and the count
    res.sum_check = sc; res.sum_check_ms = performance.now() - ts;
    if (!sc.ok) {
      const reason = !sc.psd_ok
        ? `G of the decrypted sum is not positive semidefinite (smallest eigenvalue below ${(-sc.tol_eig).toPrecision(4)}), which no images give`
        : `C of the decrypted sum is not consistent with G and the ${tot} declared images (sum of column norms ${sc.col_norm_sum.toFixed(3)}, trace(C^T G^-1 C) ${Number(sc.quad).toFixed(3)}; at most ${(tot + sc.tol_col_norm).toFixed(3)} and ${(tot + sc.tol_quad).toFixed(3)})`;
      putJSON("/state/blocked.json", { round: r, reason, sum_check: sc });
      refuse(`${reason}: some clinic sent statistics that no labelled images of the declared counts give (an inflated C or a forged G; which clinic can not be told); nothing applied, this clinic is now blocked`);
    }
  }
  const acc = has("/state/model.f64") ? f64("/state/model.f64") : new Float64Array(nf);
  const ownR = has(`/state/own_round_${r}.f64`) ? f64(`/state/own_round_${r}.f64`) : new Float64Array(nf);
  const ownC = has("/state/own_cum.f64") ? f64("/state/own_cum.f64") : new Float64Array(nf);
  for (let i = 0; i < nf; i++) ownC[i] += ownR[i];
  let add = x, source = "joint", noise = (m.noise_var || 0) + dpVar;
  res.count_check_ms = performance.now() - tk;
  const th = performance.now(), man = await manifest(c), H = await holdout(c, man), tc = performance.now();
  res.holdout_features_ms = tc - th;
  if (H && traceOf(c, ownC) >= 0.5) {    // hold-out acceptance: the joint model only if not worse than the own-data model
    const joint = Float64Array.from(acc); for (let i = 0; i < nf; i++) joint[i] += x[i];
    const accJ = ridgeAccuracy(c, joint, c.lam + 2 * Math.sqrt(noise * d), H), accL = ridgeAccuracy(c, ownC, c.lam, H);
    const tol = Number.isFinite(job.tolerance) ? job.tolerance : 0.02;
    Object.assign(res, { holdout_acc_joint: accJ, holdout_acc_local: accL, tolerance: tol, accepted: accJ >= accL - tol });
    res.holdout_check_ms = performance.now() - tc;
    if (!res.accepted) { add = ownR; source = "local"; noise = m.noise_var || 0; say(`round ${r}: joint model REJECTED on the hold-out images (${accJ.toFixed(4)} < ${accL.toFixed(4)} - ${tol}); only this clinic's own statistics added`); }
  }
  for (let i = 0; i < nf; i++) acc[i] += add[i];
  put("/state/model.f64", new Uint8Array(acc.buffer));
  put("/state/own_cum.f64", new Uint8Array(ownC.buffer));
  putJSON("/state/model.json", { rounds: r, applied: [...m.applied, v.digest], noise_var: noise, sources: [...(m.sources || []), source] });
  res.source = source;
  return res;
}

// ------------------------------------------------------------------------------------------- persistence and backup
const DB = `fclhe-clinic-${P}`;
function idbOpen() {
  return new Promise((ok, no) => { const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore("files"); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
}
async function persistState() {          // the whole /state, replaced in one transaction
  const db = await idbOpen(), files = fs.list("/state");
  await new Promise((ok, no) => { const tx = db.transaction("files", "readwrite"), st = tx.objectStore("files");
    st.clear(); for (const [p] of files) st.put(fs.get(p).slice(), p);
    tx.oncomplete = ok; tx.onerror = () => no(tx.error); tx.onabort = () => no(tx.error); });
  db.close();
  return files.length;
}
async function loadState() {
  const db = await idbOpen();
  const entries = await new Promise((ok, no) => { const out = [], tx = db.transaction("files", "readonly");
    const cur = tx.objectStore("files").openCursor();
    cur.onsuccess = () => { const c = cur.result; if (c) { out.push([c.key, c.value]); c.continue(); } };
    tx.oncomplete = () => ok(out); tx.onerror = () => no(tx.error); });
  db.close();
  for (const [p, v] of entries) if (String(p).startsWith("/state/")) fs.put(p, new Uint8Array(v));
  return entries.length;
}

const b64 = (u) => { let s = ""; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000)); return btoa(s); };
const unb64 = (s) => Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0));
const AAD = enc.encode("fclhe-clinic-backup-v1");
async function pwKey(password, salt) {
  const base = await crypto.subtle.importKey("raw", enc.encode(password), "PBKDF2", false, ["deriveKey"]);
  return crypto.subtle.deriveKey({ name: "PBKDF2", salt, iterations: 600000, hash: "SHA-256" }, base, { name: "AES-GCM", length: 256 }, false, ["encrypt", "decrypt"]);
}
async function password() {     // typed into the page by the clinic's staff; ?test=1: a file of the page's own origin
  const box = document.getElementById("pw");
  if (box && box.value) return box.value;
  if (TEST) { const r = await fetch("/data/password.txt"); if (r.ok) return (await r.text()).trim(); }
  refuse("type the backup password into the page");
}
async function makeBackup() {
  const pw = await password();
  if (pw.length < 12) refuse("the backup password needs at least 12 characters");
  const obj = { party: P, files: {} }; for (const [p] of fs.list("/state")) obj.files[p] = b64(fs.get(p));
  const salt = crypto.getRandomValues(new Uint8Array(16)), iv = crypto.getRandomValues(new Uint8Array(12));
  const ct = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-GCM", iv, additionalData: AAD }, await pwKey(pw, salt), enc.encode(JSON.stringify(obj))));
  const out = new Uint8Array(4 + 16 + 12 + ct.length); out.set(enc.encode("FCB1")); out.set(salt, 4); out.set(iv, 20); out.set(ct, 32);
  return out;
}
async function jobBackup() {
  if (!has("/state/consortium_pin.json")) refuse("nothing to back up");
  const b = await makeBackup();
  if (TEST) await fetch("/debug/backup.bin", { method: "PUT", body: b });     // the page's own origin
  else { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([b])); a.download = `clinic${P}_backup.fcb`; a.click(); }
  return { backup_bytes: b.length, files: fs.list("/state").length };
}
async function jobRestore(bytes) {
  if (has("/state/consortium_pin.json")) refuse("restore only into an empty clinic (this page already holds a state)");
  if (!bytes) {
    const pick = document.getElementById("restore");
    if (pick && pick.files && pick.files[0]) bytes = new Uint8Array(await pick.files[0].arrayBuffer());
    else if (TEST) { const r = await fetch("/data/backup.bin"); if (r.ok) bytes = new Uint8Array(await r.arrayBuffer()); }
  }
  if (!bytes || bytes.length < 33 || dec.decode(bytes.subarray(0, 4)) !== "FCB1") refuse("choose a backup file of this page");
  let obj;
  try {
    const pt = await crypto.subtle.decrypt({ name: "AES-GCM", iv: bytes.subarray(20, 32), additionalData: AAD }, await pwKey(await password(), bytes.subarray(4, 20)), bytes.subarray(32));
    obj = JSON.parse(dec.decode(pt));
  } catch (e) { if (e instanceof Refused) throw e; refuse("wrong password or damaged backup; nothing restored"); }
  if (obj.party !== P) refuse(`the backup is of clinic ${obj.party}, this page is clinic ${P}`);
  const files = Object.entries(obj.files).filter(([p]) => p.startsWith("/state/") && plain(p.substring(7)));
  // a backup older than this clinic's latest update would resend spent images and forget issued shares
  const get = (n) => { const e = files.find(([p]) => p === "/state/" + n); return e ? JSON.parse(dec.decode(unb64(e[1]))) : null; };
  const last = Math.max((get("last_update.json") || { round: 0 }).round, (get("model.json") || { rounds: 0 }).rounds);
  await syncIn();
  const mine = names("/srv").map((x) => (x.match(new RegExp(`^upd_${P}_r(\\d+)\\.npz$`)) || [])[1]).filter(Boolean).map(Number);
  if (mine.some((r) => r > last)) refuse(`the backup is older than this clinic's latest update on the server (round ${Math.max(...mine)}); nothing restored`);
  for (const [p, v] of files) fs.put(p, unb64(v));
  return { restored: files.length };
}

// ------------------------------------------------------------------------------------------- the job loop
async function doJob(job) {
  const t0 = performance.now(); const res = { id: job.id, kind: job.kind };
  try {
    if (job.kind === "keyshare") Object.assign(res, await jobKeyshare());
    else if (job.kind === "pin") Object.assign(res, await jobPin(job));
    else if (["pqkey", "pqpair", "pqopen"].includes(job.kind)) Object.assign(res, await jobPq(job));
    else if (job.kind === "announce") Object.assign(res, await jobAnnounce());
    else if (job.kind === "encrypt") Object.assign(res, await jobEncrypt(job));
    else if (job.kind === "decshare") Object.assign(res, await jobDecshare(job));
    else if (job.kind === "reveal") Object.assign(res, await jobReveal(job));
    else if (job.kind === "apply") Object.assign(res, await jobApply(job));
    else if (job.kind === "backup") Object.assign(res, await jobBackup());
    else if (job.kind === "restore") Object.assign(res, await jobRestore());
    else if (job.kind === "memory" && TEST) {             // experiment only: which files the tab holds
      const st = fs.list("/state"), pf = fs.list("/p");
      for (const [path, name] of [...st, ...pf].map(([p]) => [p, p.replace(/\//g, "__")]))   // to the page's own origin
        await fetch("/debug/" + name, { method: "PUT", body: rd(path) });
      await fetch("/debug/memory.json", { method: "PUT", body: enc.encode(JSON.stringify({ state: st, p: pf })) });
    } else refuse(`job '${job.kind}' is not a step of the clinic protocol`);
  } catch (e) {
    res.refused = e instanceof Refused; res.error = e instanceof Refused ? e.message : String(e && e.stack || e);
  }
  rmdir("/ks"); rmdir("/chk"); rmdir("/d"); rmdir("/a");
  try { res.persisted = await persistState(); } catch (e) { res.persist_error = String(e); say("IndexedDB: " + e); }
  if (ignored.length) res.ignored_names = ignored.splice(0);
  res.ms = performance.now() - t0; res.log = fs.log.splice(0).slice(-20);      // what the programs printed (no key or plaintext values)
  say(`job ${job.id} ${job.kind}: ${res.error ? "REFUSED " + res.error : "ok"} (${res.ms.toFixed(0)} ms)`);
  await fetch(AGG + "/api/done", { method: "POST", body: JSON.stringify(res) });
}

function buttons() {     // real use: the clinic's staff, not the job channel, start a backup or a restore
  const bk = document.getElementById("bk"), rs = document.getElementById("rs");
  const run = async (f) => { try { say(JSON.stringify(await f())); await persistState(); } catch (e) { say("REFUSED " + (e.message || e)); } };
  if (bk) bk.onclick = () => run(jobBackup);
  if (rs) rs.onclick = () => run(() => jobRestore());
}

(async () => {
  fs.mkdirp("/srv"); fs.mkdirp("/state"); fs.mkdirp("/p");
  let restored = 0, persistent = null;
  try { restored = await loadState(); } catch (e) { say("IndexedDB: " + e); }
  try { persistent = navigator.storage && navigator.storage.persist ? await navigator.storage.persist() : null; } catch (e) { persistent = null; }
  say(`clinic ${P}; crossOriginIsolated=${crossOriginIsolated}; test=${TEST}; sim=${SIM}; state files restored: ${restored}`);
  buttons();
  const t0 = performance.now(); await loadModules();
  await fetch(AGG + "/api/hello", { method: "POST", body: JSON.stringify({ party: P, app: true, coi: crossOriginIsolated, cores: navigator.hardwareConcurrency, ua: navigator.userAgent, compile_ms: performance.now() - t0, restored_from_indexeddb: restored, storage_persist: persistent }) });
  for (;;) {
    const r = await fetch(`${AGG}/api/job?party=${P}`);
    if (r.status === 204) { await new Promise((ok) => setTimeout(ok, 100)); continue; }
    const job = await r.json(); if (job.kind === "quit") { say("done"); break; }
    await doJob(job);
  }
})();
