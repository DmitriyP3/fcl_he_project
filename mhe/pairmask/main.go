// Command pairmask adds pairwise one-time masks to a clinic's fresh ciphertext, before it is signed and sent.
//
// For every other clinic j of the round, clinic i derives a seed from the X25519 secret it shares with j (the box
// keys of mhe, accepted only with a signature under j's pinned verification key), the round and the pair, expands
// it into a uniform polynomial u_ij of R_Q for every ciphertext of the file and adds it to c0 (i < j) or subtracts
// it (i > j). Adding u to c0 is the same as encrypting m + u, so every single ciphertext now hides its plaintext
// by a one-time pad that only i and j can remove, while in the honest sum of the round all masks cancel exactly
// (mod Q). Any other combination of the round's ciphertexts - one clinic's ciphertext alone, own - others, a
// ciphertext of an earlier round - decrypts to a value that still contains a mask of a pair of honest clinics,
// i.e. to uniform noise: the ciphertext-cancellation attack (mhe/cancel) and decryption of single updates by a
// coalition of t clinics learn nothing beyond the sum of the honest clinics' inputs of the round. The seed also
// covers the round's set of clinics; a clinic must not mask two different plaintexts for the same round and set
// (their difference would carry no mask), which clinic_tool enforces.
//
//	pairmask -dir D -state S -round r [-peers 0,1,2] -in c.ct -out masked.ct
package main

import (
	"bytes"
	"crypto/ecdh"
	"crypto/ed25519"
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
	fmt.Fprintf(os.Stderr, "pairmask: "+format+"\n", a...)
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

// sigMessage, boxContext and pinnedKey are those of mhe (main.go).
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
		die("no pinned verification keys in %s: pairwise masks need pinned keys (run pin)", state)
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

// peerBox returns clinic q's X25519 key, only if it carries q's signature under q's pinned key: a box key
// substituted by the server would give the server the mask.
func peerBox(dir, state string, q int) *ecdh.PublicKey {
	bp := filepath.Join(dir, fmt.Sprintf("mhe_box_%d.pub", q))
	pub, err := os.ReadFile(bp)
	if err != nil {
		die("missing box key of clinic %d", q)
	}
	sg, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("mhe_box_%d.sig", q)))
	if err != nil || !ed25519.Verify(ed25519.PublicKey(pinnedKey(dir, state, q)), sigMessage(bp, fmt.Sprintf("box|party=%d", q)), sg) {
		die("INVALID box key of clinic %d: not signed by that clinic", q)
	}
	k, err := ecdh.X25519().NewPublicKey(pub)
	check(err)
	return k
}

func main() {
	dir := flag.String("dir", "", "consortium folder")
	state := flag.String("state", "", "the clinic's private folder")
	round := flag.Int("round", -1, "round number (the masks of different rounds are independent)")
	peers := flag.String("peers", "", "comma-separated clinics of the round (default: all)")
	in := flag.String("in", "", "fresh ciphertext of this clinic")
	out := flag.String("out", "", "masked ciphertext")
	flag.Parse()
	if *dir == "" || *state == "" || *in == "" || *out == "" || *round < 0 {
		die("-dir, -state, -round, -in and -out are required")
	}
	c, p := loadConfig(*dir)
	pb, err := os.ReadFile(filepath.Join(*state, "party.txt"))
	if err != nil {
		pb, err = os.ReadFile(filepath.Join(*state, "mhe_party.txt"))
	}
	check(err)
	own, err := strconv.Atoi(strings.TrimSpace(string(pb)))
	check(err)
	var set []int
	if *peers == "" {
		for q := 0; q < c.Parties; q++ {
			set = append(set, q)
		}
	} else {
		for _, s := range strings.Split(*peers, ",") {
			q, err := strconv.Atoi(strings.TrimSpace(s))
			check(err)
			if q < 0 || q >= c.Parties {
				die("clinic %d out of range", q)
			}
			set = append(set, q)
		}
	}
	sort.Ints(set)
	setKey := fmt.Sprint(set) // the masks depend on the round's set of clinics as well
	privB, err := os.ReadFile(filepath.Join(*state, "mhe_box.key"))
	check(err)
	priv, err := ecdh.X25519().NewPrivateKey(privB)
	check(err)
	n, cts := readCts(*in)
	rq := p.RingQ()
	masked := 0
	for _, q := range set {
		if q == own {
			continue
		}
		shared, err := priv.ECDH(peerBox(*dir, *state, q))
		check(err)
		lo, hi := min(own, q), max(own, q)
		for k, ct := range cts {
			h := sha256.New()
			h.Write([]byte("fclhe-pairmask-v1"))
			check(binary.Write(h, binary.LittleEndian, [4]uint64{uint64(lo), uint64(hi), uint64(*round), uint64(k)}))
			h.Write([]byte(setKey))
			h.Write(shared)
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
		masked++
	}
	writeCts(*out, n, cts)
	fmt.Printf("pairwise masks with %d clinics added to %d ciphertexts (round %d)\n", masked, len(cts), *round)
}
