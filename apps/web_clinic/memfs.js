// In-memory file system for Go js/wasm programs (the callback API that syscall/fs_js.go expects).
// Files live in a Map path -> {data: Uint8Array, size, dir, mtime, dirty}. Nothing is written to disk.
"use strict";
(() => {
  const S_IFDIR = 0o040000, S_IFREG = 0o100000;
  const C = { O_RDONLY: 0, O_WRONLY: 1, O_RDWR: 2, O_CREAT: 64, O_EXCL: 128, O_TRUNC: 512, O_APPEND: 1024, O_DIRECTORY: -1 };
  const nodes = new Map([["/", { dir: true, mtime: Date.now() }]]);
  const fds = new Map(); let nextFd = 10;
  const err = (code) => { const e = new Error(code); e.code = code; return e; };
  const norm = (p) => { const out = []; for (const s of String(p).split("/")) { if (!s || s === ".") continue; if (s === "..") out.pop(); else out.push(s); } return "/" + out.join("/"); };
  const parent = (p) => p === "/" ? "/" : (p.substring(0, p.lastIndexOf("/")) || "/");
  const stat = (n, ino) => ({ dev: 1, ino: ino || 1, mode: n.dir ? (S_IFDIR | 0o755) : (S_IFREG | 0o644), nlink: 1, uid: 0, gid: 0, rdev: 0,
    size: n.dir ? 0 : n.size, blksize: 4096, blocks: n.dir ? 0 : Math.ceil(n.size / 512), atimeMs: n.mtime, mtimeMs: n.mtime, ctimeMs: n.mtime,
    isDirectory: () => !!n.dir });
  const ensure = (n, cap) => { if (n.data.length < cap) { const b = new Uint8Array(Math.max(cap, n.data.length * 2, 1024)); b.set(n.data.subarray(0, n.size)); n.data = b; } };
  const decoder = new TextDecoder();
  let outBuf = { 1: "", 2: "" };
  const memfs = {
    constants: C,
    log: [],
    writeSync(fd, buf) {
      if (fd === 1 || fd === 2) {
        outBuf[fd] += decoder.decode(buf); const nl = outBuf[fd].lastIndexOf("\n");
        if (nl !== -1) { const s = outBuf[fd].substring(0, nl); memfs.log.push((fd === 2 ? "[err] " : "") + s); console.log(s); outBuf[fd] = outBuf[fd].substring(nl + 1); }
        return buf.length;
      }
      const f = fds.get(fd); if (!f) throw err("EBADF");
      return memfs._write(f, buf, 0, buf.length, null);
    },
    _write(f, buf, off, len, pos) {
      const n = f.node; let p = (pos === null || pos === undefined) ? (f.append ? n.size : f.pos) : pos;
      ensure(n, p + len); n.data.set(buf.subarray(off, off + len), p); n.size = Math.max(n.size, p + len);
      if (pos === null || pos === undefined) f.pos = p + len; n.mtime = Date.now(); n.dirty = true; return len;
    },
    write(fd, buf, off, len, pos, cb) { try { if (fd === 1 || fd === 2) { cb(null, memfs.writeSync(fd, buf.subarray(off, off + len))); return; }
      const f = fds.get(fd); if (!f) return cb(err("EBADF")); cb(null, memfs._write(f, buf, off, len, pos)); } catch (e) { cb(e); } },
    read(fd, buf, off, len, pos, cb) { const f = fds.get(fd); if (!f) return cb(err("EBADF")); const n = f.node; if (n.dir) return cb(err("EISDIR"));
      const p = (pos === null || pos === undefined) ? f.pos : pos; const k = Math.max(0, Math.min(len, n.size - p));
      buf.set(n.data.subarray(p, p + k), off); if (pos === null || pos === undefined) f.pos = p + k; cb(null, k); },
    open(path, flags, mode, cb) { path = norm(path); let n = nodes.get(path);
      if (n && (flags & C.O_CREAT) && (flags & C.O_EXCL)) return cb(err("EEXIST"));
      if (!n) { if (!(flags & C.O_CREAT)) return cb(err("ENOENT")); const pn = nodes.get(parent(path)); if (!pn || !pn.dir) return cb(err("ENOENT"));
        n = { data: new Uint8Array(0), size: 0, mtime: Date.now(), dirty: true }; nodes.set(path, n); }
      if ((flags & C.O_TRUNC) && !n.dir) { n.size = 0; n.dirty = true; }
      const fd = nextFd++; fds.set(fd, { node: n, path, pos: 0, append: !!(flags & C.O_APPEND) }); cb(null, fd); },
    close(fd, cb) { fds.delete(fd); cb(null); },
    fstat(fd, cb) { const f = fds.get(fd); if (!f) return cb(err("EBADF")); cb(null, stat(f.node, fd)); },
    stat(path, cb) { const n = nodes.get(norm(path)); if (!n) return cb(err("ENOENT")); cb(null, stat(n)); },
    lstat(path, cb) { memfs.stat(path, cb); },
    mkdir(path, perm, cb) { path = norm(path); if (nodes.has(path)) return cb(err("EEXIST")); const pn = nodes.get(parent(path));
      if (!pn || !pn.dir) return cb(err("ENOENT")); nodes.set(path, { dir: true, mtime: Date.now() }); cb(null); },
    readdir(path, cb) { path = norm(path); const n = nodes.get(path); if (!n) return cb(err("ENOENT")); if (!n.dir) return cb(err("ENOTDIR"));
      const pre = path === "/" ? "/" : path + "/"; const out = [];
      for (const k of nodes.keys()) if (k !== path && k.startsWith(pre) && !k.substring(pre.length).includes("/")) out.push(k.substring(pre.length));
      cb(null, out.sort()); },
    unlink(path, cb) { path = norm(path); const n = nodes.get(path); if (!n) return cb(err("ENOENT")); if (n.dir) return cb(err("EISDIR")); nodes.delete(path); cb(null); },
    rmdir(path, cb) { path = norm(path); nodes.delete(path); cb(null); },
    rename(a, b, cb) { a = norm(a); b = norm(b); const n = nodes.get(a); if (!n) return cb(err("ENOENT")); nodes.delete(a); n.dirty = true; nodes.set(b, n); cb(null); },
    fsync(fd, cb) { cb(null); },
    ftruncate(fd, len, cb) { const f = fds.get(fd); if (!f) return cb(err("EBADF")); ensure(f.node, len); f.node.size = len; f.node.dirty = true; cb(null); },
    truncate(path, len, cb) { const n = nodes.get(norm(path)); if (!n) return cb(err("ENOENT")); ensure(n, len); n.size = len; n.dirty = true; cb(null); },
    chmod(p, m, cb) { cb(null); }, fchmod(fd, m, cb) { cb(null); }, chown(p, u, g, cb) { cb(null); }, fchown(fd, u, g, cb) { cb(null); },
    lchown(p, u, g, cb) { cb(null); }, utimes(p, a, m, cb) { cb(null); },
    link(a, b, cb) { cb(err("ENOSYS")); }, symlink(a, b, cb) { cb(err("ENOSYS")); }, readlink(p, cb) { cb(err("EINVAL")); },
    // helpers for the page
    mkdirp(path) { path = norm(path); let cur = ""; for (const s of path.split("/").filter(Boolean)) { cur += "/" + s; if (!nodes.has(cur)) nodes.set(cur, { dir: true, mtime: Date.now() }); } },
    put(path, bytes) { path = norm(path); memfs.mkdirp(parent(path)); nodes.set(path, { data: bytes, size: bytes.length, mtime: Date.now(), dirty: false }); },
    get(path) { const n = nodes.get(norm(path)); return n && !n.dir ? n.data.subarray(0, n.size) : null; },
    dirtyUnder(dir) { const pre = norm(dir) + "/"; const out = []; for (const [k, n] of nodes) if (!n.dir && n.dirty && k.startsWith(pre)) out.push(k); return out; },
    clean(path) { const n = nodes.get(norm(path)); if (n) n.dirty = false; },
    list(dir) { const pre = norm(dir) + "/"; const out = []; for (const [k, n] of nodes) if (!n.dir && k.startsWith(pre)) out.push([k, n.size]); return out; },
  };
  globalThis.fs = memfs;
  globalThis.process = { getuid: () => -1, getgid: () => -1, geteuid: () => -1, getegid: () => -1, getgroups: () => [], pid: -1, ppid: -1,
    umask: () => 0o022, cwd: () => "/", chdir: () => { throw err("ENOSYS"); } };
})();
