// Command pq adds post-quantum (hybrid X25519 + ML-KEM-768, FIPS 203) protection to the secrets that the clinics of
// a threshold-CKKS consortium send each other through the server's folder.
//
// CKKS itself rests on Ring-LWE and is believed to resist quantum computers, but mhe moves three kinds of secrets
// under classical X25519 only: the Shamir shares of the secret key (t-of-N), the decryption shares sealed for the
// clinics (-seal) and the seeds of the pairwise masks (pairmask). Whoever records the folder today and breaks
// X25519 later ("harvest now, decrypt later") opens them: with the Shamir shares it rebuilds the secret key and
// decrypts every recorded update of every clinic; with the sealed decryption shares it decrypts every sum.
// pq closes this without changing mhe: every such secret also depends on an ML-KEM shared secret, so a later
// attacker has to break both X25519 and ML-KEM.
//
//	keygen   -dir D -state S                       ML-KEM-768 key of the clinic; the encapsulation key is signed
//	                                               with the clinic's Ed25519 key (accepted only under pinned keys)
//	hseal    -dir D -state S -to j|all -in f -out g   seal f for clinic j (or every clinic): AES-256-GCM under a key
//	                                               derived from an X25519 and an ML-KEM shared secret together
//	hopen    -state S -in g -out f                 open the copy sealed for this clinic
//	pairgen  -dir D -state S                       one ML-KEM encapsulation for every clinic with a larger index,
//	                                               signed; the shared secret is kept in the private state
//	pairopen -dir D -state S                       decapsulate the encapsulations from clinics with a smaller index
//	mask     -dir D -state S -round r [-peers 0,1,2] -in c.ct -out m.ct
//	                                               a second layer of pairwise masks (as pairmask) from the ML-KEM
//	                                               pair secrets; both layers cancel in the honest sum
package main

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/ecdh"
	"crypto/ed25519"
	"crypto/mlkem"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
)

func die(format string, a ...any) {
	fmt.Fprintf(os.Stderr, "pq: "+format+"\n", a...)
	os.Exit(1)
}

func check(err error) {
	if err != nil {
		die("%v", err)
	}
}

type config struct {
	LogN     int   `json:"logN"`
	LogQ     []int `json:"logQ"`
	LogP     []int `json:"logP"`
	LogScale int   `json:"logScale"`
	Parties  int   `json:"parties"`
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

func ownParty(state string) int {
	b, err := os.ReadFile(filepath.Join(state, "party.txt"))
	if err != nil {
		b, err = os.ReadFile(filepath.Join(state, "mhe_party.txt"))
	}
	check(err)
	n, err := strconv.Atoi(strings.TrimSpace(string(b)))
	check(err)
	return n
}

// sigMessage and pinnedKey are those of mhe (main.go).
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

func pinnedKey(dir, state string, q int) []byte {
	b, err := os.ReadFile(filepath.Join(state, "mhe_pins.json"))
	if err != nil {
		die("no pinned verification keys in %s (run mhe pin)", state)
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

func signFile(state, path, context string) []byte {
	priv, err := os.ReadFile(filepath.Join(state, "mhe_sig.key"))
	if err != nil || len(priv) != ed25519.PrivateKeySize {
		die("no signing key in %s (run mhe signkey)", state)
	}
	return ed25519.Sign(ed25519.PrivateKey(priv), sigMessage(path, context))
}

func verifiedFile(dir, state string, q int, name, sigName, context string) []byte {
	p := filepath.Join(dir, name)
	b, err := os.ReadFile(p)
	if err != nil {
		die("missing %s", name)
	}
	sg, err := os.ReadFile(filepath.Join(dir, sigName))
	if err != nil || !ed25519.Verify(ed25519.PublicKey(pinnedKey(dir, state, q)), sigMessage(p, context), sg) {
		die("INVALID %s: not signed by clinic %d", name, q)
	}
	return b
}

func pqContext(q int) string { return fmt.Sprintf("pq|party=%d", q) }

func peerEK(dir, state string, q int) (*mlkem.EncapsulationKey768, []byte) {
	b := verifiedFile(dir, state, q, fmt.Sprintf("mhe_pq_%d.pub", q), fmt.Sprintf("mhe_pq_%d.pub.sig", q), pqContext(q))
	ek, err := mlkem.NewEncapsulationKey768(b)
	check(err)
	return ek, b
}

func peerBox(dir, state string, q int) *ecdh.PublicKey {
	b := verifiedFile(dir, state, q, fmt.Sprintf("mhe_box_%d.pub", q), fmt.Sprintf("mhe_box_%d.sig", q),
		fmt.Sprintf("box|party=%d", q))
	k, err := ecdh.X25519().NewPublicKey(b)
	check(err)
	return k
}

func ownDK(state string) *mlkem.DecapsulationKey768 {
	seed, err := os.ReadFile(filepath.Join(state, "mhe_pq.key"))
	if err != nil {
		die("no ML-KEM key in %s (run pq keygen)", state)
	}
	dk, err := mlkem.NewDecapsulationKey768(seed)
	check(err)
	return dk
}

func ownBox(state string) *ecdh.PrivateKey {
	b, err := os.ReadFile(filepath.Join(state, "mhe_box.key"))
	check(err)
	k, err := ecdh.X25519().NewPrivateKey(b)
	check(err)
	return k
}

func cmdKeygen(args []string) {
	fs := flag.NewFlagSet("keygen", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	check(fs.Parse(args))
	own := ownParty(*state)
	kp := filepath.Join(*state, "mhe_pq.key")
	if _, err := os.Stat(kp); err == nil {
		die("ML-KEM key already exists: %s", kp)
	}
	dk, err := mlkem.GenerateKey768()
	check(err)
	check(os.WriteFile(kp, dk.Bytes(), 0o600))
	pp := filepath.Join(*dir, fmt.Sprintf("mhe_pq_%d.pub", own))
	check(os.WriteFile(pp, dk.EncapsulationKey().Bytes(), 0o644))
	check(os.WriteFile(pp+".sig", signFile(*state, pp, pqContext(own)), 0o644))
	fmt.Printf("clinic %d: ML-KEM-768 key created\n", own)
}

// hybridKey combines both shared secrets with everything that binds them to the recipient (as X-Wing does).
func hybridKey(label string, ephX, kemCt, rcptX, rcptEK, ssX, ssK []byte) []byte {
	h := sha256.New()
	h.Write([]byte(label))
	for _, b := range [][]byte{ephX, kemCt, rcptX, rcptEK, ssX, ssK} {
		check(binary.Write(h, binary.LittleEndian, uint32(len(b))))
		h.Write(b)
	}
	return h.Sum(nil)
}

const sealLabel = "fclhe-hybrid-seal-v1"

func sealFor(dir, state string, q int, msg []byte) []byte {
	ek, ekB := peerEK(dir, state, q)
	bx := peerBox(dir, state, q)
	eph, err := ecdh.X25519().GenerateKey(rand.Reader)
	check(err)
	ssX, err := eph.ECDH(bx)
	check(err)
	ssK, kct := ek.Encapsulate()
	blk, err := aes.NewCipher(hybridKey(sealLabel, eph.PublicKey().Bytes(), kct, bx.Bytes(), ekB, ssX, ssK))
	check(err)
	gcm, err := cipher.NewGCM(blk)
	check(err)
	nonce := make([]byte, gcm.NonceSize())
	_, err = rand.Read(nonce)
	check(err)
	out := append(append(append([]byte{}, eph.PublicKey().Bytes()...), kct...), nonce...)
	return gcm.Seal(out, nonce, msg, nil)
}

func openOwn(state string, box []byte) []byte {
	dk := ownDK(state)
	bx := ownBox(state)
	nx, nk := 32, mlkem.CiphertextSize768
	if len(box) < nx+nk+12+16 {
		die("corrupted sealed file")
	}
	ephPub, err := ecdh.X25519().NewPublicKey(box[:nx])
	check(err)
	ssX, err := bx.ECDH(ephPub)
	check(err)
	kct := box[nx : nx+nk]
	ssK, err := dk.Decapsulate(kct)
	check(err)
	blk, err := aes.NewCipher(hybridKey(sealLabel, box[:nx], kct, bx.PublicKey().Bytes(),
		dk.EncapsulationKey().Bytes(), ssX, ssK))
	check(err)
	gcm, err := cipher.NewGCM(blk)
	check(err)
	msg, err := gcm.Open(nil, box[nx+nk:nx+nk+12], box[nx+nk+12:], nil)
	if err != nil {
		die("cannot open: sealed for another clinic, modified, or a key is wrong")
	}
	return msg
}

// File of sealed copies: "FCLHEPQ1" [count u32] {[recipient u32][len u64][bytes]}.
const magic = "FCLHEPQ1"

func cmdHSeal(args []string) {
	fs := flag.NewFlagSet("hseal", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	to := fs.String("to", "all", "recipient clinic, or all")
	in := fs.String("in", "", "")
	out := fs.String("out", "", "")
	check(fs.Parse(args))
	c, _ := loadConfig(*dir)
	msg, err := os.ReadFile(*in)
	check(err)
	var rc []int
	if *to == "all" {
		for q := 0; q < c.Parties; q++ {
			rc = append(rc, q)
		}
	} else {
		q, err := strconv.Atoi(*to)
		if err != nil || q < 0 || q >= c.Parties {
			die("invalid -to %q", *to)
		}
		rc = []int{q}
	}
	var buf bytes.Buffer
	buf.WriteString(magic)
	check(binary.Write(&buf, binary.LittleEndian, uint32(len(rc))))
	for _, q := range rc {
		s := sealFor(*dir, *state, q, msg)
		check(binary.Write(&buf, binary.LittleEndian, uint32(q)))
		check(binary.Write(&buf, binary.LittleEndian, uint64(len(s))))
		buf.Write(s)
	}
	check(os.WriteFile(*out, buf.Bytes(), 0o644))
	fmt.Printf("sealed %d bytes for %d clinic(s)\n", len(msg), len(rc))
}

func cmdHOpen(args []string) {
	fs := flag.NewFlagSet("hopen", flag.ExitOnError)
	state := fs.String("state", "", "")
	in := fs.String("in", "", "")
	out := fs.String("out", "", "")
	check(fs.Parse(args))
	own := ownParty(*state)
	data, err := os.ReadFile(*in)
	check(err)
	if len(data) < len(magic)+4 || string(data[:len(magic)]) != magic {
		die("%s is not a hybrid-sealed file", *in)
	}
	r := bytes.NewReader(data[len(magic):])
	var cnt uint32
	check(binary.Read(r, binary.LittleEndian, &cnt))
	for i := uint32(0); i < cnt; i++ {
		var q uint32
		var l uint64
		check(binary.Read(r, binary.LittleEndian, &q))
		check(binary.Read(r, binary.LittleEndian, &l))
		if l > uint64(r.Len()) {
			die("corrupted file %s", *in)
		}
		b := make([]byte, l)
		_, err := r.Read(b)
		check(err)
		if int(q) == own {
			check(os.WriteFile(*out, openOwn(*state, b), 0o600))
			fmt.Printf("opened %s\n", *in)
			return
		}
	}
	die("%s holds no copy for clinic %d", *in, own)
}

func pairName(i, j int) string { return fmt.Sprintf("mhe_pqpair_%d_to_%d.bin", i, j) }

func pairContext(i, j int) string { return fmt.Sprintf("pqpair|from=%d|to=%d", i, j) }

func cmdPairGen(args []string) {
	fs := flag.NewFlagSet("pairgen", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	check(fs.Parse(args))
	c, _ := loadConfig(*dir)
	own := ownParty(*state)
	for j := own + 1; j < c.Parties; j++ {
		ek, _ := peerEK(*dir, *state, j)
		ss, kct := ek.Encapsulate()
		p := filepath.Join(*dir, pairName(own, j))
		check(os.WriteFile(p, kct, 0o644))
		check(os.WriteFile(p+".sig", signFile(*state, p, pairContext(own, j)), 0o644))
		check(os.WriteFile(filepath.Join(*state, fmt.Sprintf("mhe_pqpair_%d.key", j)), ss, 0o600))
	}
	fmt.Printf("clinic %d: ML-KEM pair secrets with %d clinics\n", own, c.Parties-1-own)
}

func cmdPairOpen(args []string) {
	fs := flag.NewFlagSet("pairopen", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	check(fs.Parse(args))
	own := ownParty(*state)
	dk := ownDK(*state)
	for i := 0; i < own; i++ {
		kct := verifiedFile(*dir, *state, i, pairName(i, own), pairName(i, own)+".sig", pairContext(i, own))
		ss, err := dk.Decapsulate(kct)
		check(err)
		check(os.WriteFile(filepath.Join(*state, fmt.Sprintf("mhe_pqpair_%d.key", i)), ss, 0o600))
	}
	fmt.Printf("clinic %d: opened ML-KEM pair secrets from %d clinics\n", own, own)
}

// Same file format as mhe: [n_floats u64][count u32]{[len u64][bytes]}.
func readCts(path string) (uint64, []*rlwe.Ciphertext) {
	data, err := os.ReadFile(path)
	check(err)
	r := bytes.NewReader(data)
	var n uint64
	var cnt uint32
	check(binary.Read(r, binary.LittleEndian, &n))
	check(binary.Read(r, binary.LittleEndian, &cnt))
	if cnt > 1<<20 {
		die("corrupted file %s", path)
	}
	cts := make([]*rlwe.Ciphertext, cnt)
	for i := range cts {
		var l uint64
		check(binary.Read(r, binary.LittleEndian, &l))
		if l > uint64(r.Len()) {
			die("corrupted file %s", path)
		}
		b := make([]byte, l)
		_, err := r.Read(b)
		check(err)
		cts[i] = new(rlwe.Ciphertext)
		check(cts[i].UnmarshalBinary(b))
	}
	return n, cts
}

func writeCts(path string, n uint64, cts []*rlwe.Ciphertext) {
	var buf bytes.Buffer
	check(binary.Write(&buf, binary.LittleEndian, n))
	check(binary.Write(&buf, binary.LittleEndian, uint32(len(cts))))
	for _, ct := range cts {
		b, err := ct.MarshalBinary()
		check(err)
		check(binary.Write(&buf, binary.LittleEndian, uint64(len(b))))
		buf.Write(b)
	}
	check(os.WriteFile(path, buf.Bytes(), 0o644))
}

func cmdMask(args []string) {
	fs := flag.NewFlagSet("mask", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	round := fs.Int("round", -1, "")
	peers := fs.String("peers", "", "comma-separated clinics of the round (default: all)")
	in := fs.String("in", "", "")
	out := fs.String("out", "", "")
	check(fs.Parse(args))
	if *round < 0 || *in == "" || *out == "" {
		die("-round, -in and -out are required")
	}
	c, p := loadConfig(*dir)
	own := ownParty(*state)
	var set []int
	if *peers == "" {
		for q := 0; q < c.Parties; q++ {
			set = append(set, q)
		}
	} else {
		seen := map[int]bool{}
		for _, s := range strings.Split(*peers, ",") {
			q, err := strconv.Atoi(strings.TrimSpace(s))
			if err != nil || q < 0 || q >= c.Parties || seen[q] {
				die("invalid -peers %q", *peers)
			}
			seen[q] = true
			set = append(set, q)
		}
		if !seen[own] {
			die("-peers must include this clinic (%d)", own)
		}
	}
	sort.Ints(set)
	setKey := fmt.Sprint(set)
	n, cts := readCts(*in)
	rq := p.RingQ()
	for _, q := range set {
		if q == own {
			continue
		}
		ss, err := os.ReadFile(filepath.Join(*state, fmt.Sprintf("mhe_pqpair_%d.key", q)))
		if err != nil {
			die("no ML-KEM pair secret with clinic %d (run pq pairgen / pairopen)", q)
		}
		lo, hi := min(own, q), max(own, q)
		for k, ct := range cts {
			h := sha256.New()
			h.Write([]byte("fclhe-pqmask-v1"))
			check(binary.Write(h, binary.LittleEndian, [4]uint64{uint64(lo), uint64(hi), uint64(*round), uint64(k)}))
			h.Write([]byte(setKey))
			h.Write(ss)
			prng, err := sampling.NewKeyedPRNG(h.Sum(nil))
			check(err)
			r := rq.AtLevel(ct.Level())
			u := r.NewPoly()
			ring.NewUniformSampler(prng, r).Read(u)
			if own < q {
				r.Add(ct.Value[0], u, ct.Value[0])
			} else {
				r.Sub(ct.Value[0], u, ct.Value[0])
			}
		}
	}
	writeCts(*out, n, cts)
	fmt.Printf("ML-KEM pairwise masks with %d clinics added to %d ciphertexts (round %d)\n", len(set)-1, len(cts), *round)
}

func main() {
	if len(os.Args) < 2 {
		die("command: keygen | hseal | hopen | pairgen | pairopen | mask")
	}
	cmds := map[string]func([]string){"keygen": cmdKeygen, "hseal": cmdHSeal, "hopen": cmdHOpen,
		"pairgen": cmdPairGen, "pairopen": cmdPairOpen, "mask": cmdMask}
	f, ok := cmds[os.Args[1]]
	if !ok {
		die("unknown command %q", os.Args[1])
	}
	f(os.Args[2:])
}
