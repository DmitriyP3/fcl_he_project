// Command mhe implements multiparty (threshold) CKKS for parties that exchange files.
//
// It is built on the multiparty package of Lattigo v6. Every clinic keeps its own
// secret-key share; the collective public key is assembled from public shares.
// Decryption is joint: each clinic issues a smudged decryption share (noise
// flooding) and the shares are combined. With -threshold t < N any t clinics
// can decrypt (Mouchet, Bertrand, Hubaux, 2022); the Shamir shares exchanged for
// that are encrypted for their recipient (X25519 + AES-GCM). Ed25519 signatures
// let clinics detect substituted or replayed updates. Every clinic also signs its
// box key (the X25519 key that shares are sealed for). The verification keys
// themselves travel through the server's folder, so every clinic pins them: "pin" checks
// them against fingerprints obtained outside the server's channel (for example read out
// at registration) and stores them in the clinic's private state; afterwards a clinic
// with a signing key uses only pinned keys, so a server that substitutes a box key, its
// signature and the verification key together is detected.
//
// Commands:
//
//	setup         -dir D -parties N [-threshold t] [-logscale s] [-logsmudge m]
//	keyshare      -dir D -state S -party i
//	combinekeys   -dir D
//	tsharegen     -dir D -state S            (t < N only)
//	tsharecombine -dir D -state S            (t < N only)
//	encrypt       -dir D -in v.f64 -out c.ct
//	add           -dir D -out s.ct a.ct b.ct ...
//	decshare      -dir D -state S -in s.ct -out share.bin [-active 0,2,3] [-seal]
//	combinedec    -dir D [-state S] -in s.ct -out v.f64 share0.bin share1.bin ...
//
// With -seal a decryption share is sealed for every clinic, so the server that relays the shares
// cannot combine them; combinedec then needs the state of the clinic that opens them.
//
// Masked solve (consortium created with setup -solve, which adds an auxiliary modulus P for key switching; all
// N clinics are needed for the rotation keys):
//
//	gkgshare      -dir D -state S -party i [-block B] [-colmix]   share of the collective rotation keys
//	gkgcombine    -dir D [-block B] [-colmix]                      rotation keys from all shares
//	matmul        -dir D -mat P.f64 -dim d -in X.ct -out Y.ct [-add Z.f64] [-block B] [-logscale s]
//	colmix        -dir D -mat S.f64 -rows m -cols m2 -dim d -in X.ct -out Y.ct [-block B] [-logscale s]
//
// matmul multiplies every column of an encrypted matrix by the plaintext d x d matrix P (row-major): X holds the
// columns in blocks of B slots (zero-padded), and the result holds P x_j in the same layout, plus the plaintext Z
// (same layout) if given. The server uses it with a secret random P, so the clinics decrypt only masked matrices.
// colmix multiplies the same layout from the right by a plaintext m x m2 matrix S (it mixes columns; needs the keys
// of gkgshare/gkgcombine -colmix): with both, the clinics decrypt R A S, which hides the eigenvectors of A.
// Every matmul or colmix multiplies the scale by 2^logscale without rescaling: the chain must fit in Q = 2^180.
//
//	signkey       -dir D -state S -party i
//	pin           -dir D -state S -fingerprints f0,f1,... | -trust-dir
//	sign          -state S -in f -context c -out sig
//	verify        -dir D [-state S] -party i -in f -context c -sig sig
package main

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/ecdh"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/multiparty"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
)

type config struct {
	LogN       int    `json:"logN"`
	LogQ       []int  `json:"logQ"`
	LogP       []int  `json:"logP"`
	LogScale   int    `json:"logScale"`
	LogSmudge  int    `json:"logSmudge"`
	Parties    int    `json:"parties"`
	Threshold  int    `json:"threshold"`
	CRS        string `json:"crs"`
	Library    string `json:"library"`
	Slots      int    `json:"slots"`
	LogQPTotal int    `json:"logQP"`
}

func die(format string, a ...any) {
	fmt.Fprintf(os.Stderr, "mhe: "+format+"\n", a...)
	os.Exit(1)
}

func check(err error) {
	if err != nil {
		die("%v", err)
	}
}

func loadConfig(dir string) (config, ckks.Parameters) {
	var c config
	b, err := os.ReadFile(filepath.Join(dir, "mhe_params.json"))
	check(err)
	check(json.Unmarshal(b, &c))
	p, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: c.LogN, LogQ: c.LogQ, LogP: c.LogP, LogDefaultScale: c.LogScale})
	check(err)
	return c, p
}

func crsOf(c config) *sampling.KeyedPRNG {
	key, err := hex.DecodeString(c.CRS)
	check(err)
	prng, err := sampling.NewKeyedPRNG(key)
	check(err)
	return prng
}

// Ciphertext file: [n_floats u64][count u32]{[len u64][bytes]}.
func writeCts(path string, nFloats uint64, cts []*rlwe.Ciphertext) {
	var buf bytes.Buffer
	check(binary.Write(&buf, binary.LittleEndian, nFloats))
	check(binary.Write(&buf, binary.LittleEndian, uint32(len(cts))))
	for _, ct := range cts {
		b, err := ct.MarshalBinary()
		check(err)
		check(binary.Write(&buf, binary.LittleEndian, uint64(len(b))))
		buf.Write(b)
	}
	check(os.WriteFile(path, buf.Bytes(), 0o644))
}

// sealedMark in the length field marks a file of decryption shares sealed for every clinic.
const sealedMark = ^uint64(0)

func readBlobs(path string) (uint64, [][]byte) {
	data, err := os.ReadFile(path)
	check(err)
	return parseBlobs(data, path)
}

func parseBlobs(data []byte, path string) (uint64, [][]byte) {
	r := bytes.NewReader(data)
	var n uint64
	var cnt uint32
	check(binary.Read(r, binary.LittleEndian, &n))
	check(binary.Read(r, binary.LittleEndian, &cnt))
	if cnt > 1<<20 {
		die("corrupted file %s", path)
	}
	out := make([][]byte, cnt)
	for i := range out {
		var l uint64
		check(binary.Read(r, binary.LittleEndian, &l))
		if l > uint64(r.Len()) {
			die("corrupted file %s", path)
		}
		out[i] = make([]byte, l)
		_, err := r.Read(out[i])
		check(err)
	}
	return n, out
}

func readCts(path string) (uint64, []*rlwe.Ciphertext) {
	n, blobs := readBlobs(path)
	cts := make([]*rlwe.Ciphertext, len(blobs))
	for i, b := range blobs {
		cts[i] = new(rlwe.Ciphertext)
		check(cts[i].UnmarshalBinary(b))
	}
	return n, cts
}

func writeBlobs(path string, n uint64, blobs [][]byte) {
	check(os.WriteFile(path, blobBytes(n, blobs), 0o644))
}

func blobBytes(n uint64, blobs [][]byte) []byte {
	var buf bytes.Buffer
	check(binary.Write(&buf, binary.LittleEndian, n))
	check(binary.Write(&buf, binary.LittleEndian, uint32(len(blobs))))
	for _, b := range blobs {
		check(binary.Write(&buf, binary.LittleEndian, uint64(len(b))))
		buf.Write(b)
	}
	return buf.Bytes()
}

func readFloats(path string) []float64 {
	b, err := os.ReadFile(path)
	check(err)
	if len(b)%8 != 0 {
		die("%s: length is not a multiple of 8 bytes", path)
	}
	v := make([]float64, len(b)/8)
	for i := range v {
		v[i] = math.Float64frombits(binary.LittleEndian.Uint64(b[8*i:]))
		if math.IsNaN(v[i]) || math.IsInf(v[i], 0) {
			die("%s: NaN or Inf in the input vector", path)
		}
	}
	return v
}

func writeFloats(path string, v []float64) {
	b := make([]byte, 8*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint64(b[8*i:], math.Float64bits(x))
	}
	check(os.WriteFile(path, b, 0o644))
}

func cmdSetup(args []string) {
	fs := flag.NewFlagSet("setup", flag.ExitOnError)
	dir := fs.String("dir", "", "consortium directory")
	parties := fs.Int("parties", 3, "number of clinics")
	logScale := fs.Int("logscale", 100, "log2 of the CKKS scale")
	logSmudge := fs.Int("logsmudge", 64, "log2 of the smudging noise std in decryption shares")
	threshold := fs.Int("threshold", 0, "clinics needed to decrypt (0 = all)")
	solve := fs.Bool("solve", false, "add an auxiliary modulus P for the rotation keys of the masked solve")
	check(fs.Parse(args))
	if *dir == "" || *parties < 2 {
		die("-dir and -parties >= 2 are required")
	}
	if *threshold == 0 {
		*threshold = *parties
	}
	if *threshold < 2 || *threshold > *parties {
		die("-threshold must be between 2 and the number of clinics")
	}
	// For sigma in 2^59..2^61 the bound 6*sigma falls between the int64 and uint64
	// ranges and the library's Gaussian sampler returns wrong values.
	if *logSmudge >= 59 && *logSmudge <= 61 {
		die("-logsmudge 59..61 is not supported; use <= 58 or >= 62")
	}
	if *logScale+20 > 170 || *logSmudge+12 > *logScale {
		die("scale or smudging noise too large for the modulus chain")
	}
	seed := make([]byte, 32)
	_, err := rand.Read(seed)
	check(err)
	// Additions only: no multiplicative depth and no auxiliary modulus P.
	// logQ = 180 <= 218, the 128-bit security bound for N = 2^13.
	logP := []int{}
	if *solve {
		// logQP = 180 + 38 = 218, still within the 128-bit bound for N = 2^13
		logP = []int{38}
		if *threshold != *parties {
			die("-solve needs all clinics for the rotation keys (no -threshold < N)")
		}
	}
	c := config{LogN: 13, LogQ: []int{60, 60, 60}, LogP: logP, LogScale: *logScale,
		LogSmudge: *logSmudge, Parties: *parties, Threshold: *threshold, CRS: hex.EncodeToString(seed),
		Library: "lattigo v6.2.0 multiparty"}
	p, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: c.LogN, LogQ: c.LogQ, LogP: c.LogP, LogDefaultScale: c.LogScale})
	check(err)
	c.Slots = p.MaxSlots()
	c.LogQPTotal = int(math.Round(p.LogQP()))
	b, _ := json.MarshalIndent(c, "", "  ")
	check(os.MkdirAll(*dir, 0o755))
	check(os.WriteFile(filepath.Join(*dir, "mhe_params.json"), b, 0o644))
	if c.LogQPTotal > 218 {
		die("logQP %d exceeds the 128-bit bound 218 for N = 2^13", c.LogQPTotal)
	}
	fmt.Printf("parameters: N=2^%d, logQP=%d, slots %d, clinics %d, threshold %d\n",
		c.LogN, c.LogQPTotal, c.Slots, c.Parties, c.Threshold)
}

func cmdKeyshare(args []string) {
	fs := flag.NewFlagSet("keyshare", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "private directory of the clinic")
	party := fs.Int("party", -1, "clinic index 0..N-1")
	check(fs.Parse(args))
	c, p := loadConfig(*dir)
	if *state == "" || *party < 0 || *party >= c.Parties {
		die("-state and -party in 0..%d are required", c.Parties-1)
	}
	skPath := filepath.Join(*state, "mhe_sk.bin")
	if _, err := os.Stat(skPath); err == nil {
		die("key share already exists: %s (regenerating it would break the collective key)", skPath)
	}
	sk := rlwe.NewKeyGenerator(p).GenSecretKeyNew()
	ckg := multiparty.NewPublicKeyGenProtocol(p)
	crp := ckg.SampleCRP(crsOf(c))
	share := ckg.AllocateShare()
	ckg.GenShare(sk, crp, &share)
	check(os.MkdirAll(*state, 0o700))
	b, err := sk.MarshalBinary()
	check(err)
	check(os.WriteFile(skPath, b, 0o600))
	sb, err := share.MarshalBinary()
	check(err)
	check(os.WriteFile(filepath.Join(*dir, fmt.Sprintf("mhe_ckg_%d.bin", *party)), sb, 0o644))
	check(os.WriteFile(filepath.Join(*state, "mhe_party.txt"), []byte(strconv.Itoa(*party)), 0o600))
	box, err := ecdh.X25519().GenerateKey(rand.Reader)
	check(err)
	check(os.WriteFile(filepath.Join(*state, "mhe_box.key"), box.Bytes(), 0o600))
	check(os.WriteFile(filepath.Join(*dir, fmt.Sprintf("mhe_box_%d.pub", *party)), box.PublicKey().Bytes(), 0o644))
	signBox(*dir, *state, *party)
	fmt.Printf("clinic %d: secret-key share -> %s (keep private), public share %d bytes\n",
		*party, skPath, len(sb))
}

func cmdCombineKeys(args []string) {
	fs := flag.NewFlagSet("combinekeys", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	check(fs.Parse(args))
	c, p := loadConfig(*dir)
	ckg := multiparty.NewPublicKeyGenProtocol(p)
	crp := ckg.SampleCRP(crsOf(c))
	comb := ckg.AllocateShare()
	for i := 0; i < c.Parties; i++ {
		b, err := os.ReadFile(filepath.Join(*dir, fmt.Sprintf("mhe_ckg_%d.bin", i)))
		if err != nil {
			die("missing public share of clinic %d: %v", i, err)
		}
		s := ckg.AllocateShare()
		check(s.UnmarshalBinary(b))
		ckg.AggregateShares(s, comb, &comb)
	}
	pk := rlwe.NewPublicKey(p)
	ckg.GenPublicKey(comb, crp, pk)
	b, err := pk.MarshalBinary()
	check(err)
	check(os.WriteFile(filepath.Join(*dir, "mhe_cpk.bin"), b, 0o644))
	fmt.Printf("collective public key from %d shares (%d bytes); nobody holds the full secret key\n",
		c.Parties, len(b))
}

func cmdEncrypt(args []string) {
	fs := flag.NewFlagSet("encrypt", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	in := fs.String("in", "", "")
	out := fs.String("out", "", "")
	check(fs.Parse(args))
	_, p := loadConfig(*dir)
	b, err := os.ReadFile(filepath.Join(*dir, "mhe_cpk.bin"))
	check(err)
	pk := rlwe.NewPublicKey(p)
	check(pk.UnmarshalBinary(b))
	v := readFloats(*in)
	ecd := ckks.NewEncoder(p)
	enc := rlwe.NewEncryptor(p, pk)
	slots := p.MaxSlots()
	var cts []*rlwe.Ciphertext
	for i := 0; i < len(v); i += slots {
		chunk := make([]float64, slots)
		copy(chunk, v[i:min(i+slots, len(v))])
		pt := ckks.NewPlaintext(p, p.MaxLevel())
		check(ecd.Encode(chunk, pt))
		ct, err := enc.EncryptNew(pt)
		check(err)
		cts = append(cts, ct)
	}
	writeCts(*out, uint64(len(v)), cts)
	fmt.Printf("encrypted %d values into %d ciphertexts\n", len(v), len(cts))
}

func cmdAdd(args []string) {
	fs := flag.NewFlagSet("add", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	out := fs.String("out", "", "")
	check(fs.Parse(args))
	ins := fs.Args()
	if len(ins) == 0 {
		die("add: list ciphertext files after the flags")
	}
	_, p := loadConfig(*dir)
	eval := ckks.NewEvaluator(p, nil)
	n, acc := readCts(ins[0])
	for _, f := range ins[1:] {
		m, cts := readCts(f)
		if m != n || len(cts) != len(acc) {
			die("incompatible ciphertext files")
		}
		for i := range acc {
			check(eval.Add(acc[i], cts[i], acc[i]))
		}
	}
	writeCts(*out, n, acc)
	fmt.Printf("added %d files of %d ciphertexts\n", len(ins), len(acc))
}

func smudging(c config) ring.DiscreteGaussian {
	s := math.Pow(2, float64(c.LogSmudge))
	return ring.DiscreteGaussian{Sigma: s, Bound: 6 * s}
}

func cmdDecShare(args []string) {
	fs := flag.NewFlagSet("decshare", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	in := fs.String("in", "", "")
	out := fs.String("out", "", "")
	active := fs.String("active", "", "comma-separated clinics taking part in decryption (t-of-N only)")
	sealIt := fs.Bool("seal", false, "seal the share for every clinic (X25519 + AES-GCM), so that whoever relays "+
		"it (the server) cannot combine the shares")
	check(fs.Parse(args))
	c, p := loadConfig(*dir)
	sk := rlwe.NewSecretKey(p)
	if c.Threshold > 0 && c.Threshold < c.Parties {
		// t-of-N: turn the Shamir share into an additive share for this active set
		act := parseActive(*active, c)
		own := ownParty(*state)
		if !contains(act, own) {
			die("clinic %d is not in the active set %v", own, act)
		}
		b, err := os.ReadFile(filepath.Join(*state, "mhe_tsk.bin"))
		if err != nil {
			die("no combined Shamir share: run tsharegen at every clinic, then tsharecombine")
		}
		thr := multiparty.NewThresholdizer(p)
		tsks := thr.AllocateThresholdSecretShare()
		check(tsks.UnmarshalBinary(b))
		pts := make([]multiparty.ShamirPublicPoint, len(act))
		for i, a := range act {
			pts[i] = multiparty.ShamirPublicPoint(a + 1)
		}
		cmb := multiparty.NewCombiner(p, multiparty.ShamirPublicPoint(own+1), pts, c.Threshold)
		check(cmb.GenAdditiveShare(pts, multiparty.ShamirPublicPoint(own+1), tsks, sk))
	} else {
		b, err := os.ReadFile(filepath.Join(*state, "mhe_sk.bin"))
		check(err)
		check(sk.UnmarshalBinary(b))
	}
	var err error
	zero := rlwe.NewSecretKey(p) // decryption is key switching to the zero key
	cks, err := multiparty.NewKeySwitchProtocol(p, smudging(c))
	check(err)
	n, cts := readCts(*in)
	blobs := make([][]byte, len(cts))
	for i, ct := range cts {
		sh := cks.AllocateShare(ct.Level())
		cks.GenShare(sk, zero, ct, &sh)
		blobs[i], err = sh.MarshalBinary()
		check(err)
	}
	if !*sealIt {
		writeBlobs(*out, n, blobs)
		fmt.Printf("decryption share for %d ciphertexts\n", len(cts))
		return
	}
	plain := blobBytes(n, blobs)
	sealed := make([][]byte, c.Parties)
	for q := 0; q < c.Parties; q++ {
		sealed[q] = seal(boxPub(*dir, *state, q), plain)
	}
	writeBlobs(*out, sealedMark, sealed)
	fmt.Printf("decryption share for %d ciphertexts, sealed for %d clinics\n", len(cts), c.Parties)
}

func cmdCombineDec(args []string) {
	fs := flag.NewFlagSet("combinedec", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	in := fs.String("in", "", "")
	out := fs.String("out", "", "")
	allowPartial := fs.Bool("allow-partial", false, "testing only: combine an incomplete set of shares")
	state := fs.String("state", "", "private directory of the clinic that opens sealed shares")
	check(fs.Parse(args))
	shares := fs.Args()
	c, p := loadConfig(*dir)
	need := c.Parties
	if c.Threshold > 0 {
		need = c.Threshold
	}
	if len(shares) != need && !*allowPartial {
		die("exactly %d shares are required, got %d", need, len(shares))
	}
	cks, err := multiparty.NewKeySwitchProtocol(p, smudging(c))
	check(err)
	n, cts := readCts(*in)
	all := make([][][]byte, len(shares))
	for i, f := range shares {
		m, bl := readBlobs(f)
		if m == sealedMark {
			if *state == "" {
				die("%s is sealed for the clinics: only a clinic can open it (-state)", f)
			}
			own := ownParty(*state)
			if own >= len(bl) {
				die("%s has no copy for clinic %d", f, own)
			}
			key, err := os.ReadFile(filepath.Join(*state, "mhe_box.key"))
			check(err)
			m, bl = parseBlobs(open(key, bl[own]), f)
		}
		if m != n || len(bl) != len(cts) {
			die("share %s does not match this ciphertext", f)
		}
		all[i] = bl
	}
	ecd := ckks.NewEncoder(p)
	dec := rlwe.NewDecryptor(p, rlwe.NewSecretKey(p))
	res := make([]float64, 0, int(n))
	for j, ct := range cts {
		comb := cks.AllocateShare(ct.Level())
		for i := range all {
			sh := cks.AllocateShare(ct.Level())
			check(sh.UnmarshalBinary(all[i][j]))
			check(cks.AggregateShares(sh, comb, &comb))
		}
		ks := rlwe.NewCiphertext(p, 1, ct.Level())
		cks.KeySwitch(ct, comb, ks)
		pt := ckks.NewPlaintext(p, ks.Level())
		dec.Decrypt(ks, pt)
		vals := make([]float64, p.MaxSlots())
		check(ecd.Decode(pt, vals))
		res = append(res, vals...)
	}
	writeFloats(*out, res[:n])
	fmt.Printf("decrypted %d values from %d shares\n", n, len(shares))
}

func ownParty(state string) int {
	b, err := os.ReadFile(filepath.Join(state, "mhe_party.txt"))
	check(err)
	n, err := strconv.Atoi(strings.TrimSpace(string(b)))
	check(err)
	return n
}

func contains(xs []int, x int) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

func parseActive(s string, c config) []int {
	if s == "" {
		die("%d-of-%d scheme: -active must list exactly %d clinics", c.Threshold, c.Parties, c.Threshold)
	}
	var out []int
	for _, f := range strings.Split(s, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || n < 0 || n >= c.Parties || contains(out, n) {
			die("invalid -active: %q", s)
		}
		out = append(out, n)
	}
	sort.Ints(out)
	if len(out) != c.Threshold {
		die("the active set must have exactly %d clinics, got %d", c.Threshold, len(out))
	}
	return out
}

func boxKey(eph, rcpt, shared []byte) []byte {
	h := sha256.New()
	h.Write([]byte("fclhe-box-v1"))
	h.Write(eph)
	h.Write(rcpt)
	h.Write(shared)
	return h.Sum(nil)
}

// seal encrypts msg for the owner of rcptPub (ephemeral X25519 + AES-256-GCM).
func seal(rcptPub, msg []byte) []byte {
	pub, err := ecdh.X25519().NewPublicKey(rcptPub)
	check(err)
	eph, err := ecdh.X25519().GenerateKey(rand.Reader)
	check(err)
	shared, err := eph.ECDH(pub)
	check(err)
	blk, err := aes.NewCipher(boxKey(eph.PublicKey().Bytes(), rcptPub, shared))
	check(err)
	gcm, err := cipher.NewGCM(blk)
	check(err)
	nonce := make([]byte, gcm.NonceSize())
	_, err = rand.Read(nonce)
	check(err)
	out := append([]byte{}, eph.PublicKey().Bytes()...)
	out = append(out, nonce...)
	return gcm.Seal(out, nonce, msg, nil)
}

func open(privBytes, box []byte) []byte {
	priv, err := ecdh.X25519().NewPrivateKey(privBytes)
	check(err)
	if len(box) < 32+12 {
		die("corrupted sealed share")
	}
	ephPub, err := ecdh.X25519().NewPublicKey(box[:32])
	check(err)
	shared, err := priv.ECDH(ephPub)
	check(err)
	blk, err := aes.NewCipher(boxKey(box[:32], priv.PublicKey().Bytes(), shared))
	check(err)
	gcm, err := cipher.NewGCM(blk)
	check(err)
	msg, err := gcm.Open(nil, box[32:44], box[44:], nil)
	if err != nil {
		die("cannot open the share: it is addressed to another clinic or was modified")
	}
	return msg
}

// cmdSeal seals a plain decryption share for every clinic (as decshare -seal does), for clinics that commit to
// their share before they release it (clinic_tool reveal).
func cmdSeal(args []string) {
	fs := flag.NewFlagSet("seal", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	in := fs.String("in", "", "")
	out := fs.String("out", "", "")
	check(fs.Parse(args))
	c, _ := loadConfig(*dir)
	plain, err := os.ReadFile(*in)
	check(err)
	n, _ := parseBlobs(plain, *in)
	if n == sealedMark {
		die("%s is already sealed", *in)
	}
	sealed := make([][]byte, c.Parties)
	for q := 0; q < c.Parties; q++ {
		sealed[q] = seal(boxPub(*dir, *state, q), plain)
	}
	writeBlobs(*out, sealedMark, sealed)
	fmt.Printf("share sealed for %d clinics\n", c.Parties)
}

// cmdOpen opens this clinic's copy of a sealed decryption share.
func cmdOpen(args []string) {
	fs := flag.NewFlagSet("open", flag.ExitOnError)
	state := fs.String("state", "", "")
	in := fs.String("in", "", "")
	out := fs.String("out", "", "")
	check(fs.Parse(args))
	m, bl := readBlobs(*in)
	if m != sealedMark {
		die("%s is not a sealed share", *in)
	}
	own := ownParty(*state)
	if own >= len(bl) {
		die("%s has no copy for clinic %d", *in, own)
	}
	key, err := os.ReadFile(filepath.Join(*state, "mhe_box.key"))
	check(err)
	check(os.WriteFile(*out, open(key, bl[own]), 0o644))
	fmt.Println("share opened")
}

func cmdTShareGen(args []string) {
	fs := flag.NewFlagSet("tsharegen", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	check(fs.Parse(args))
	c, p := loadConfig(*dir)
	if c.Threshold == 0 || c.Threshold >= c.Parties {
		die("N-of-N scheme: Shamir shares are not used (setup -threshold t < N)")
	}
	own := ownParty(*state)
	b, err := os.ReadFile(filepath.Join(*state, "mhe_sk.bin"))
	check(err)
	sk := rlwe.NewSecretKey(p)
	check(sk.UnmarshalBinary(b))
	thr := multiparty.NewThresholdizer(p)
	poly, err := thr.GenShamirPolynomial(c.Threshold, sk)
	check(err)
	for j := 0; j < c.Parties; j++ {
		pub := boxPub(*dir, *state, j)
		sh := thr.AllocateThresholdSecretShare()
		thr.GenShamirSecretShare(multiparty.ShamirPublicPoint(j+1), poly, &sh)
		raw, err := sh.MarshalBinary()
		check(err)
		check(os.WriteFile(filepath.Join(*dir, fmt.Sprintf("mhe_tshare_%d_to_%d.bin", own, j)), seal(pub, raw), 0o644))
	}
	fmt.Printf("clinic %d: Shamir shares for %d clinics written\n", own, c.Parties)
}

func cmdTShareCombine(args []string) {
	fs := flag.NewFlagSet("tsharecombine", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	check(fs.Parse(args))
	c, p := loadConfig(*dir)
	own := ownParty(*state)
	priv, err := os.ReadFile(filepath.Join(*state, "mhe_box.key"))
	check(err)
	thr := multiparty.NewThresholdizer(p)
	acc := thr.AllocateThresholdSecretShare()
	for i := 0; i < c.Parties; i++ {
		box, err := os.ReadFile(filepath.Join(*dir, fmt.Sprintf("mhe_tshare_%d_to_%d.bin", i, own)))
		if err != nil {
			die("missing share from clinic %d: run tsharegen at every clinic first", i)
		}
		sh := thr.AllocateThresholdSecretShare()
		check(sh.UnmarshalBinary(open(priv, box)))
		check(thr.AggregateShares(acc, sh, &acc))
	}
	raw, err := acc.MarshalBinary()
	check(err)
	check(os.WriteFile(filepath.Join(*state, "mhe_tsk.bin"), raw, 0o600))
	fmt.Printf("clinic %d: combined shares of %d clinics; %d clinics can decrypt\n",
		own, c.Parties, c.Threshold)
}

func sigMessage(path, context string) []byte {
	b, err := os.ReadFile(path)
	check(err)
	h := sha256.New()
	h.Write([]byte("fclhe-v1|"))
	h.Write([]byte(context))
	h.Write([]byte("|"))
	h.Write(b)
	return h.Sum(nil)
}

func cmdSignKey(args []string) {
	fs := flag.NewFlagSet("signkey", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	party := fs.Int("party", -1, "")
	check(fs.Parse(args))
	c, _ := loadConfig(*dir)
	if *state == "" || *party < 0 || *party >= c.Parties {
		die("-state and -party in 0..%d are required", c.Parties-1)
	}
	kp := filepath.Join(*state, "mhe_sig.key")
	if _, err := os.Stat(kp); err == nil {
		die("signing key already exists: %s", kp)
	}
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	check(err)
	check(os.MkdirAll(*state, 0o700))
	check(os.WriteFile(kp, priv, 0o600))
	check(os.WriteFile(filepath.Join(*dir, fmt.Sprintf("mhe_sig_%d.pub", *party)), pub, 0o644))
	signBox(*dir, *state, *party)
	fmt.Printf("clinic %d: signing key created, fingerprint %s (give it to the other clinics outside the "+
		"server's channel)\n", *party, fingerprint(pub))
}

func boxContext(party int) string { return fmt.Sprintf("box|party=%d", party) }

// signBox signs the clinic's box key once both the box key and the signing key exist
// (keyshare and signkey may run in either order).
func signBox(dir, state string, party int) {
	priv, err := os.ReadFile(filepath.Join(state, "mhe_sig.key"))
	if err != nil {
		return
	}
	bp := filepath.Join(dir, fmt.Sprintf("mhe_box_%d.pub", party))
	if _, err := os.Stat(bp); err != nil {
		return
	}
	if len(priv) != ed25519.PrivateKeySize {
		die("corrupted signing key")
	}
	check(os.WriteFile(filepath.Join(dir, fmt.Sprintf("mhe_box_%d.sig", party)),
		ed25519.Sign(ed25519.PrivateKey(priv), sigMessage(bp, boxContext(party))), 0o644))
}

// boxPub returns the box key of clinic q. A clinic that has a signing key (a consortium with
// signatures) accepts the box key only with a valid signature of clinic q.
func boxPub(dir, state string, q int) []byte {
	bp := filepath.Join(dir, fmt.Sprintf("mhe_box_%d.pub", q))
	pub, err := os.ReadFile(bp)
	if err != nil {
		die("missing public key of clinic %d: run keyshare at every clinic first", q)
	}
	if _, err := os.Stat(filepath.Join(state, "mhe_sig.key")); err != nil {
		return pub
	}
	vk := pinnedKey(dir, state, q)
	sg, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("mhe_box_%d.sig", q)))
	if err != nil || !ed25519.Verify(ed25519.PublicKey(vk), sigMessage(bp, boxContext(q)), sg) {
		die("INVALID box key of clinic %d: not signed by that clinic; nothing is sealed for it", q)
	}
	return pub
}

// fingerprint is the full SHA-256 of a verification key (256 bits; a truncated fingerprint would let an attacker
// find a key with the same fingerprint far sooner, 2^64 key generations for 64 bits, 2^32 with Grover).
func fingerprint(pub []byte) string {
	h := sha256.Sum256(pub)
	return hex.EncodeToString(h[:])
}

// cmdPin stores the verification keys of all clinics in the clinic's private state. The keys are read from the
// shared folder and accepted only if their fingerprints equal the ones given with -fingerprints, which the clinics
// exchange outside the server's channel; -trust-dir accepts the folder as it is (simulations on one machine only).
func cmdPin(args []string) {
	fs := flag.NewFlagSet("pin", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	fps := fs.String("fingerprints", "", "comma-separated fingerprints of clinics 0..N-1, obtained out of band")
	trust := fs.Bool("trust-dir", false, "accept the keys in the shared folder without fingerprints (simulation)")
	check(fs.Parse(args))
	c, _ := loadConfig(*dir)
	var want []string
	if *fps != "" {
		want = strings.Split(*fps, ",")
		if len(want) != c.Parties {
			die("%d fingerprints given, %d clinics", len(want), c.Parties)
		}
	} else if !*trust {
		die("pin needs -fingerprints (exchanged outside the server's channel) or, in a simulation, -trust-dir")
	}
	pins := make(map[string]string, c.Parties)
	for q := 0; q < c.Parties; q++ {
		pub, err := os.ReadFile(filepath.Join(*dir, fmt.Sprintf("mhe_sig_%d.pub", q)))
		if err != nil || len(pub) != ed25519.PublicKeySize {
			die("missing verification key of clinic %d: run signkey at every clinic first", q)
		}
		if want != nil && !strings.EqualFold(strings.TrimSpace(want[q]), fingerprint(pub)) {
			die("INVALID verification key of clinic %d: fingerprint %s, expected %s", q, fingerprint(pub),
				strings.TrimSpace(want[q]))
		}
		pins[strconv.Itoa(q)] = hex.EncodeToString(pub)
	}
	pp := filepath.Join(*state, "mhe_pins.json")
	b, err := json.Marshal(pins)
	check(err)
	if old, err := os.ReadFile(pp); err == nil && !bytes.Equal(old, b) {
		die("pinned keys already exist and differ: %s", pp)
	}
	check(os.WriteFile(pp, b, 0o600))
	fmt.Printf("verification keys of %d clinics pinned\n", c.Parties)
}

// pinnedKey returns the pinned verification key of clinic q and checks that the shared folder still holds it.
func pinnedKey(dir, state string, q int) []byte {
	b, err := os.ReadFile(filepath.Join(state, "mhe_pins.json"))
	if err != nil {
		die("no pinned verification keys in %s: run pin after every clinic has run signkey", state)
	}
	var pins map[string]string
	check(json.Unmarshal(b, &pins))
	pub, err := hex.DecodeString(pins[strconv.Itoa(q)])
	if err != nil || len(pub) != ed25519.PublicKeySize {
		die("no pinned verification key of clinic %d", q)
	}
	cur, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("mhe_sig_%d.pub", q)))
	if err == nil && !bytes.Equal(cur, pub) {
		die("INVALID verification key of clinic %d in the shared folder: it differs from the pinned one", q)
	}
	return pub
}

func cmdSign(args []string) {
	fs := flag.NewFlagSet("sign", flag.ExitOnError)
	state := fs.String("state", "", "")
	in := fs.String("in", "", "")
	context := fs.String("context", "", "")
	out := fs.String("out", "", "")
	check(fs.Parse(args))
	priv, err := os.ReadFile(filepath.Join(*state, "mhe_sig.key"))
	check(err)
	if len(priv) != ed25519.PrivateKeySize {
		die("corrupted signing key")
	}
	check(os.WriteFile(*out, ed25519.Sign(ed25519.PrivateKey(priv), sigMessage(*in, *context)), 0o644))
}

func cmdVerify(args []string) {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "private directory of the verifying clinic (its pinned keys are used)")
	party := fs.Int("party", -1, "")
	in := fs.String("in", "", "")
	context := fs.String("context", "", "")
	sig := fs.String("sig", "", "")
	check(fs.Parse(args))
	var pub []byte
	if *state != "" {
		pub = pinnedKey(*dir, *state, *party)
	} else {
		var err error
		pub, err = os.ReadFile(filepath.Join(*dir, fmt.Sprintf("mhe_sig_%d.pub", *party)))
		if err != nil || len(pub) != ed25519.PublicKeySize {
			die("missing verification key of clinic %d", *party)
		}
	}
	sg, err := os.ReadFile(*sig)
	check(err)
	if !ed25519.Verify(ed25519.PublicKey(pub), sigMessage(*in, *context), sg) {
		die("INVALID signature of clinic %d", *party)
	}
	fmt.Println("signature valid")
}

func main() {
	if len(os.Args) < 2 {
		die("commands: setup keyshare combinekeys tsharegen tsharecombine encrypt add decshare combinedec seal open signkey pin " +
			"sign verify gkgshare gkgcombine matmul colmix")
	}
	cmds := map[string]func([]string){
		"setup": cmdSetup, "keyshare": cmdKeyshare, "combinekeys": cmdCombineKeys,
		"encrypt": cmdEncrypt, "add": cmdAdd, "decshare": cmdDecShare, "combinedec": cmdCombineDec,
		"seal": cmdSeal, "open": cmdOpen,
		"signkey": cmdSignKey, "pin": cmdPin, "sign": cmdSign, "verify": cmdVerify,
		"tsharegen": cmdTShareGen, "tsharecombine": cmdTShareCombine,
		"gkgshare": cmdGKGShare, "gkgcombine": cmdGKGCombine, "matmul": cmdMatMul, "colmix": cmdColMix,
	}
	f, ok := cmds[os.Args[1]]
	if !ok {
		die("unknown command %q", os.Args[1])
	}
	f(os.Args[2:])
}
