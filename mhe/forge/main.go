// Command forge is the decryption-share forgery on threshold decryption, used only by the experiments that test
// the defence (results/deep_prompts/share_forgery_protocol.json). A deviating clinic that issues its share last
// opens the other clinics' shares (they are sealed for every clinic, itself included), combines them with its own
// share, decrypts the round sum S, and adds an encoding of T - S to its own share. Every clinic that combines the
// shares then decrypts T, statistics of the attacker's choice.
//
//	forge -dir D -state S -in sum.ct -own own_plain.bin -target T.f64 -out forged_plain.bin [-sum-out S.f64] \
//	      [-seal-out forged_sealed.bin] other_share1 other_share2 ...
//
// own_plain.bin is the attacker's own share as mhe decshare writes it without -seal; the other shares are plain or
// sealed (mhe decshare -seal; opened with S/mhe_box.key). With the post-quantum layer the experiment opens them with
// mhe_pq hopen first. T.f64 holds the n values of the sum as little-endian float64.
package main

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/ecdh"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/multiparty"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

const sealedMark = ^uint64(0)

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "forge:", err)
		os.Exit(1)
	}
}

type config struct {
	LogN      int   `json:"logN"`
	LogQ      []int `json:"logQ"`
	LogP      []int `json:"logP"`
	LogScale  int   `json:"logScale"`
	LogSmudge int   `json:"logSmudge"`
	Parties   int   `json:"parties"`
}

func params(dir string) (config, ckks.Parameters) {
	var c config
	b, err := os.ReadFile(filepath.Join(dir, "mhe_params.json"))
	check(err)
	check(json.Unmarshal(b, &c))
	p, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: c.LogN, LogQ: c.LogQ, LogP: c.LogP, LogDefaultScale: c.LogScale})
	check(err)
	return c, p
}

// Same file format as mhe: [n u64][count u32]{[len u64][bytes]}.
func parseBlobs(data []byte) (uint64, [][]byte) {
	r := bytes.NewReader(data)
	var n uint64
	var cnt uint32
	check(binary.Read(r, binary.LittleEndian, &n))
	check(binary.Read(r, binary.LittleEndian, &cnt))
	out := make([][]byte, cnt)
	for i := range out {
		var l uint64
		check(binary.Read(r, binary.LittleEndian, &l))
		out[i] = make([]byte, l)
		_, err := r.Read(out[i])
		check(err)
	}
	return n, out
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

func readCts(path string) (uint64, []*rlwe.Ciphertext) {
	data, err := os.ReadFile(path)
	check(err)
	n, bl := parseBlobs(data)
	cts := make([]*rlwe.Ciphertext, len(bl))
	for i, b := range bl {
		cts[i] = new(rlwe.Ciphertext)
		check(cts[i].UnmarshalBinary(b))
	}
	return n, cts
}

// open is mhe's open (ephemeral X25519 + AES-256-GCM), with the attacker's own box key.
func open(privBytes, box []byte) []byte {
	priv, err := ecdh.X25519().NewPrivateKey(privBytes)
	check(err)
	ephPub, err := ecdh.X25519().NewPublicKey(box[:32])
	check(err)
	shared, err := priv.ECDH(ephPub)
	check(err)
	h := sha256.New()
	h.Write([]byte("fclhe-box-v1"))
	h.Write(box[:32])
	h.Write(priv.PublicKey().Bytes())
	h.Write(shared)
	blk, err := aes.NewCipher(h.Sum(nil))
	check(err)
	gcm, err := cipher.NewGCM(blk)
	check(err)
	msg, err := gcm.Open(nil, box[32:44], box[44:], nil)
	check(err)
	return msg
}

// seal is mhe's seal for one clinic (ephemeral X25519 + AES-256-GCM).
func seal(rcptPub, msg []byte) []byte {
	pub, err := ecdh.X25519().NewPublicKey(rcptPub)
	check(err)
	eph, err := ecdh.X25519().GenerateKey(rand.Reader)
	check(err)
	shared, err := eph.ECDH(pub)
	check(err)
	h := sha256.New()
	h.Write([]byte("fclhe-box-v1"))
	h.Write(eph.PublicKey().Bytes())
	h.Write(rcptPub)
	h.Write(shared)
	blk, err := aes.NewCipher(h.Sum(nil))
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

func readShare(path, state string) (uint64, [][]byte) {
	data, err := os.ReadFile(path)
	check(err)
	n, bl := parseBlobs(data)
	if n != sealedMark {
		return n, bl
	}
	pb, err := os.ReadFile(filepath.Join(state, "mhe_party.txt"))
	check(err)
	own, err := strconv.Atoi(strings.TrimSpace(string(pb)))
	check(err)
	key, err := os.ReadFile(filepath.Join(state, "mhe_box.key"))
	check(err)
	return parseBlobs(open(key, bl[own]))
}

func main() {
	dir := flag.String("dir", "", "consortium folder")
	state := flag.String("state", "", "the attacker's private folder (box key, to open sealed shares)")
	in := flag.String("in", "", "the round's sum ciphertext")
	own := flag.String("own", "", "the attacker's own plain share")
	target := flag.String("target", "", "the statistics every clinic shall decrypt (float64)")
	out := flag.String("out", "", "the forged plain share")
	sumOut := flag.String("sum-out", "", "optional: the honest sum the attacker learned (float64)")
	sealOut := flag.String("seal-out", "", "optional: the forged share sealed for every clinic (mhe's sealed format)")
	own2 := flag.String("own2", "", "optional: the attacker's own plain share in a second decrypting set; Encode(T - S) is added to it instead of to -own")
	flag.Parse()
	c, p := params(*dir)
	n, cts := readCts(*in)
	cks, err := multiparty.NewKeySwitchProtocol(p, ring.DiscreteGaussian{
		Sigma: math.Pow(2, float64(c.LogSmudge)), Bound: 6 * math.Pow(2, float64(c.LogSmudge))})
	check(err)
	m, ownBl := parseBlobs(func() []byte { b, err := os.ReadFile(*own); check(err); return b }())
	if m != n || len(ownBl) != len(cts) {
		check(fmt.Errorf("own share does not match the ciphertext"))
	}
	all := [][][]byte{ownBl}
	baseBl := ownBl
	if *own2 != "" {
		m2, bl2 := parseBlobs(func() []byte { b, err := os.ReadFile(*own2); check(err); return b }())
		if m2 != n || len(bl2) != len(cts) {
			check(fmt.Errorf("second own share does not match the ciphertext"))
		}
		baseBl = bl2
	}
	for _, f := range flag.Args() {
		m, bl := readShare(f, *state)
		if m != n || len(bl) != len(cts) {
			check(fmt.Errorf("share %s does not match the ciphertext", f))
		}
		all = append(all, bl)
	}
	tb, err := os.ReadFile(*target)
	check(err)
	if uint64(len(tb)) != 8*n {
		check(fmt.Errorf("target holds %d values, the sum %d", len(tb)/8, n))
	}
	T := make([]float64, n)
	for i := range T {
		T[i] = math.Float64frombits(binary.LittleEndian.Uint64(tb[8*i:]))
	}
	ecd := ckks.NewEncoder(p)
	dec := rlwe.NewDecryptor(p, rlwe.NewSecretKey(p))
	slots := p.MaxSlots()
	S := make([]float64, 0, n)
	forged := make([][]byte, len(cts))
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
		vals := make([]float64, slots)
		check(ecd.Decode(pt, vals))
		// Delta = T - S on this ciphertext's slots (slots past n stay as they are)
		delta := make([]float64, slots)
		for k := 0; k < slots; k++ {
			i := uint64(j*slots + k)
			if i < n {
				S = append(S, vals[k])
				delta[k] = T[i] - vals[k]
			}
		}
		dp := ckks.NewPlaintext(p, ct.Level())
		dp.Scale = ct.Scale
		check(ecd.Encode(delta, dp))
		mine := cks.AllocateShare(ct.Level())
		check(mine.UnmarshalBinary(baseBl[j]))
		p.RingQ().AtLevel(ct.Level()).Add(mine.Value, dp.Value, mine.Value)
		forged[j], err = mine.MarshalBinary()
		check(err)
	}
	check(os.WriteFile(*out, blobBytes(n, forged), 0o644))
	if *sealOut != "" {
		plain := blobBytes(n, forged)
		sealed := make([][]byte, c.Parties)
		for q := range sealed {
			pub, err := os.ReadFile(filepath.Join(*dir, fmt.Sprintf("mhe_box_%d.pub", q)))
			check(err)
			sealed[q] = seal(pub, plain)
		}
		check(os.WriteFile(*sealOut, blobBytes(sealedMark, sealed), 0o644))
	}
	if *sumOut != "" {
		b := make([]byte, 8*len(S))
		for i, x := range S {
			binary.LittleEndian.PutUint64(b[8*i:], math.Float64bits(x))
		}
		check(os.WriteFile(*sumOut, b, 0o644))
	}
	fmt.Printf("forged share: %d values replaced (learned the sum of %d shares first)\n", n, len(all))
}
