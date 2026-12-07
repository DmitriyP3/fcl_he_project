// Command msolve holds the two steps of the masked solve in apps/clinic_masked.py that mhe itself does not offer.
//
//	params -dir D -logn 14
//
// rewrites mhe_params.json of a consortium set up with `mhe setup -solve` to ring degree N = 2^logn before any key
// is generated: mhe setup fixes N = 2^13, where log QP = 218 of the masked solve meets the 128-bit bound of the
// HomomorphicEncryption.org standard (ternary secret) only against classical attacks (218); for N = 2^14 the
// post-quantum bound is 411. Every other mhe command reads N from mhe_params.json.
//
//	detenc -dir D -in v.f64 -seed HEX -out v.ct
//
// encrypts v under the collective public key with all encryption randomness (u, e0, e1) drawn from a keyed PRNG
// with the given 32-byte seed, so that anyone who knows v and the seed obtains the same ciphertext byte for byte.
// The clinics use it for the one value that a single clinic encrypts in the masked solve, Z = M^-1 V: every clinic
// derives the seed from Z and the round and re-encrypts, and the server multiplies by its mask only a ciphertext
// that all clinics produced identically, so no clinic can substitute another plaintext. The ciphertext is an
// ordinary RLWE encryption (the same steps as Lattigo's public-key encryption with an auxiliary modulus P); it
// hides v from whoever does not know v and the seed.
package main

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
)

func die(format string, a ...any) {
	fmt.Fprintf(os.Stderr, "msolve: "+format+"\n", a...)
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

// 128-bit bounds on log QP of the HomomorphicEncryption.org standard (ternary secret): classical and quantum.
var heStandard = map[int][2]int{13: {218, 202}, 14: {438, 411}, 15: {881, 827}}

func cmdParams(args []string) {
	fs := flag.NewFlagSet("params", flag.ExitOnError)
	dir := fs.String("dir", "", "consortium directory")
	logn := fs.Int("logn", 14, "log2 of the ring degree")
	check(fs.Parse(args))
	bound, ok := heStandard[*logn]
	if *dir == "" || !ok {
		die("-dir and -logn 13, 14 or 15 are required")
	}
	if m, _ := filepath.Glob(filepath.Join(*dir, "mhe_ckg_*.bin")); len(m) > 0 {
		die("key shares exist already: the ring degree can be changed only before keyshare")
	}
	path := filepath.Join(*dir, "mhe_params.json")
	b, err := os.ReadFile(path)
	check(err)
	var all map[string]any
	check(json.Unmarshal(b, &all))
	var c config
	check(json.Unmarshal(b, &c))
	p, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: *logn, LogQ: c.LogQ, LogP: c.LogP, LogDefaultScale: c.LogScale})
	check(err)
	logQP := int(math.Round(p.LogQP()))
	if logQP > bound[1] {
		die("log QP %d exceeds the post-quantum 128-bit bound %d for N = 2^%d", logQP, bound[1], *logn)
	}
	all["logN"], all["slots"], all["logQP"] = *logn, p.MaxSlots(), logQP
	out, err := json.MarshalIndent(all, "", "  ")
	check(err)
	check(os.WriteFile(path, out, 0o644))
	fmt.Printf("parameters: N=2^%d, logQP=%d (128-bit bounds of the HE standard: %d classical, %d post-quantum), "+
		"slots %d\n", *logn, logQP, bound[0], bound[1], p.MaxSlots())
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

// Same file format as mhe: [n_floats u64][count u32]{[len u64][bytes]}.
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

func cmdDetEnc(args []string) {
	fs := flag.NewFlagSet("detenc", flag.ExitOnError)
	dir := fs.String("dir", "", "consortium directory")
	in := fs.String("in", "", "plaintext vector, float64 little endian")
	seedHex := fs.String("seed", "", "32-byte seed of the encryption randomness, hex")
	out := fs.String("out", "", "")
	check(fs.Parse(args))
	seed, err := hex.DecodeString(*seedHex)
	if err != nil || len(seed) != 32 || *dir == "" || *in == "" || *out == "" {
		die("-dir, -in, -out and a 32-byte hex -seed are required")
	}
	_, p := loadConfig(*dir)
	if p.PCount() == 0 {
		die("detenc expects the parameters of the masked solve (auxiliary modulus P)")
	}
	b, err := os.ReadFile(filepath.Join(*dir, "mhe_cpk.bin"))
	check(err)
	pk := rlwe.NewPublicKey(p)
	check(pk.UnmarshalBinary(b))
	v := readFloats(*in)
	prng, err := sampling.NewKeyedPRNG(seed)
	check(err)
	xs, err := ring.NewSampler(prng, p.RingQ(), p.Xs(), false)
	check(err)
	xe, err := ring.NewSampler(prng, p.RingQ(), p.Xe(), false)
	check(err)
	ecd := ckks.NewEncoder(p)
	levelQ, levelP := p.MaxLevel(), p.MaxLevelP()
	ringQ := p.RingQ().AtLevel(levelQ)
	ringQP := p.RingQP().AtLevel(levelQ, levelP)
	bc := ring.NewBasisExtender(p.RingQ(), p.RingP())
	slots := p.MaxSlots()
	var cts []*rlwe.Ciphertext
	for i := 0; i < len(v); i += slots {
		chunk := make([]float64, slots)
		copy(chunk, v[i:min(i+slots, len(v))])
		pt := ckks.NewPlaintext(p, levelQ)
		check(ecd.Encode(chunk, pt))
		ct := ckks.NewCiphertext(p, 1, levelQ)
		*ct.MetaData = *pt.MetaData
		// encryption of zero in QP, as in rlwe.Encryptor (public key, auxiliary modulus P), then divided by P
		u, e := ringQP.NewPoly(), ringQP.NewPoly()
		c0, c1 := ringQP.NewPoly(), ringQP.NewPoly()
		xs.AtLevel(levelQ).Read(u.Q)
		ringQP.ExtendBasisSmallNormAndCenter(u.Q, levelP, u.Q, u.P)
		ringQP.NTT(u, u)
		ringQP.MulCoeffsMontgomery(u, pk.Value[0], c0)
		ringQP.MulCoeffsMontgomery(u, pk.Value[1], c1)
		ringQP.INTT(c0, c0)
		ringQP.INTT(c1, c1)
		xe.AtLevel(levelQ).Read(e.Q)
		ringQP.ExtendBasisSmallNormAndCenter(e.Q, levelP, e.Q, e.P)
		ringQP.Add(c0, e, c0)
		xe.AtLevel(levelQ).Read(e.Q)
		ringQP.ExtendBasisSmallNormAndCenter(e.Q, levelP, e.Q, e.P)
		ringQP.Add(c1, e, c1)
		bc.ModDownQPtoQ(levelQ, levelP, c0.Q, c0.P, ct.Value[0])
		bc.ModDownQPtoQ(levelQ, levelP, c1.Q, c1.P, ct.Value[1])
		if !ct.IsNTT || !pt.IsNTT {
			die("unexpected plaintext or ciphertext domain")
		}
		ringQ.NTT(ct.Value[0], ct.Value[0])
		ringQ.NTT(ct.Value[1], ct.Value[1])
		ringQ.Add(ct.Value[0], pt.Value, ct.Value[0])
		cts = append(cts, ct)
	}
	writeCts(*out, uint64(len(v)), cts)
	fmt.Printf("encrypted %d values into %d ciphertexts (deterministic randomness)\n", len(v), len(cts))
}

func main() {
	if len(os.Args) < 2 {
		die("usage: msolve params|detenc [flags]")
	}
	switch os.Args[1] {
	case "params":
		cmdParams(os.Args[2:])
	case "detenc":
		cmdDetEnc(os.Args[2:])
	default:
		die("unknown command %q", os.Args[1])
	}
}
