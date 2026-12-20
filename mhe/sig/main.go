// Command sig adds ML-DSA-65 signatures (FIPS 204, crypto/mldsa of the Go standard library) next to the Ed25519
// signatures of mhe, so that a signed message is accepted only if both signatures verify (hybrid signatures). An
// attacker who can forge Ed25519 (for example with a quantum computer, during the protocol) still cannot substitute
// a clinic's key material or updates without also forging ML-DSA.
//
//	keygen -dir D -state S -party i
//
// creates the clinic's ML-DSA-65 key (32-byte seed in S/mhe_mldsa.key), publishes D/mhe_mldsa_i.pub and prints its
// fingerprint, which the clinics exchange outside the server's channel together with the Ed25519 fingerprint.
//
//	pin -dir D -state S -fingerprints f0,f1,... | -trust-dir
//
// stores the ML-DSA verification keys of all clinics in S/mhe_mldsa_pins.json after checking their fingerprints.
//
//	sign -state S -in f -context c -out f.mldsa
//	verify -dir D [-state S] -party i -in f -context c -sig f.mldsa
//
// sign and verify the SHA-512 digest of the file under the FIPS 204 context string "fclhe|" + c. With -state the
// pinned key is used (a clinic); without it the key in the shared folder (the server, which pins nothing).
package main

import (
	"bytes"
	"crypto/mldsa"
	"crypto/sha256"
	"crypto/sha512"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

func die(format string, a ...any) {
	fmt.Fprintf(os.Stderr, "sig: "+format+"\n", a...)
	os.Exit(1)
}

func check(err error) {
	if err != nil {
		die("%v", err)
	}
}

var params = mldsa.MLDSA65()

func parties(dir string) int {
	b, err := os.ReadFile(filepath.Join(dir, "mhe_params.json"))
	check(err)
	var c struct {
		Parties int `json:"parties"`
	}
	check(json.Unmarshal(b, &c))
	if c.Parties < 1 {
		die("no number of clinics in mhe_params.json")
	}
	return c.Parties
}

func pubName(q int) string { return fmt.Sprintf("mhe_mldsa_%d.pub", q) }

func fingerprint(pub []byte) string {
	h := sha256.Sum256(pub)
	return hex.EncodeToString(h[:]) // full SHA-256 (256 bits)
}

func cmdKeygen(args []string) {
	fs := flag.NewFlagSet("keygen", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	party := fs.Int("party", -1, "")
	check(fs.Parse(args))
	n := parties(*dir)
	if *state == "" || *party < 0 || *party >= n {
		die("-dir, -state and -party in 0..%d are required", n-1)
	}
	kp := filepath.Join(*state, "mhe_mldsa.key")
	if _, err := os.Stat(kp); err == nil {
		die("ML-DSA key already exists: %s", kp)
	}
	sk, err := mldsa.GenerateKey(params)
	check(err)
	check(os.MkdirAll(*state, 0o700))
	check(os.WriteFile(kp, sk.Bytes(), 0o600))
	pub := sk.PublicKey().Bytes()
	check(os.WriteFile(filepath.Join(*dir, pubName(*party)), pub, 0o644))
	fmt.Printf("clinic %d: ML-DSA-65 key created, ML-DSA fingerprint %s (give it to the other clinics outside the "+
		"server's channel)\n", *party, fingerprint(pub))
}

func cmdPin(args []string) {
	fs := flag.NewFlagSet("pin", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "")
	fps := fs.String("fingerprints", "", "comma-separated ML-DSA fingerprints of clinics 0..N-1, obtained out of band")
	trust := fs.Bool("trust-dir", false, "accept the keys in the shared folder without fingerprints (simulation)")
	check(fs.Parse(args))
	n := parties(*dir)
	var want []string
	if *fps != "" {
		want = strings.Split(*fps, ",")
		if len(want) != n {
			die("%d ML-DSA fingerprints given, %d clinics", len(want), n)
		}
	} else if !*trust {
		die("pin needs -fingerprints (exchanged outside the server's channel) or, in a simulation, -trust-dir")
	}
	pins := make(map[string]string, n)
	for q := 0; q < n; q++ {
		pub, err := os.ReadFile(filepath.Join(*dir, pubName(q)))
		if err != nil || len(pub) != mldsa.MLDSA65PublicKeySize {
			die("missing ML-DSA verification key of clinic %d: run keyshare at every clinic first", q)
		}
		if want != nil && !strings.EqualFold(strings.TrimSpace(want[q]), fingerprint(pub)) {
			die("INVALID ML-DSA verification key of clinic %d: fingerprint %s, expected %s", q, fingerprint(pub),
				strings.TrimSpace(want[q]))
		}
		pins[strconv.Itoa(q)] = hex.EncodeToString(pub)
	}
	pp := filepath.Join(*state, "mhe_mldsa_pins.json")
	b, err := json.Marshal(pins)
	check(err)
	if old, err := os.ReadFile(pp); err == nil && !bytes.Equal(old, b) {
		die("pinned ML-DSA keys already exist and differ: %s", pp)
	}
	check(os.WriteFile(pp, b, 0o600))
	fmt.Printf("ML-DSA verification keys of %d clinics pinned\n", n)
}

func message(path string) []byte {
	b, err := os.ReadFile(path)
	check(err)
	h := sha512.Sum512(b)
	return h[:]
}

func options(ctx string) *mldsa.Options {
	c := "fclhe|" + ctx
	if len(c) > 255 {
		die("context longer than 255 bytes")
	}
	return &mldsa.Options{Context: c}
}

func cmdSign(args []string) {
	fs := flag.NewFlagSet("sign", flag.ExitOnError)
	state := fs.String("state", "", "")
	in := fs.String("in", "", "")
	ctx := fs.String("context", "", "")
	out := fs.String("out", "", "")
	check(fs.Parse(args))
	if *state == "" || *in == "" || *ctx == "" || *out == "" {
		die("-state, -in, -context and -out are required")
	}
	seed, err := os.ReadFile(filepath.Join(*state, "mhe_mldsa.key"))
	if err != nil {
		die("no ML-DSA key in %s: run keyshare first", *state)
	}
	sk, err := mldsa.NewPrivateKey(params, seed)
	check(err)
	sg, err := sk.Sign(nil, message(*in), options(*ctx))
	check(err)
	check(os.WriteFile(*out, sg, 0o644))
}

func verifyingKey(dir, state string, q int) *mldsa.PublicKey {
	cur, curErr := os.ReadFile(filepath.Join(dir, pubName(q)))
	raw := cur
	if state != "" {
		b, err := os.ReadFile(filepath.Join(state, "mhe_mldsa_pins.json"))
		if err != nil {
			die("no pinned ML-DSA keys in %s: run pin after every clinic has run keyshare", state)
		}
		var pins map[string]string
		check(json.Unmarshal(b, &pins))
		raw, err = hex.DecodeString(pins[strconv.Itoa(q)])
		if err != nil || len(raw) == 0 {
			die("no pinned ML-DSA key of clinic %d", q)
		}
		if curErr == nil && !bytes.Equal(cur, raw) {
			die("INVALID ML-DSA key of clinic %d in the shared folder: it differs from the pinned one", q)
		}
	} else if curErr != nil {
		die("missing ML-DSA verification key of clinic %d", q)
	}
	pk, err := mldsa.NewPublicKey(params, raw)
	check(err)
	return pk
}

func cmdVerify(args []string) {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "private directory of the verifying clinic (its pinned keys are used)")
	party := fs.Int("party", -1, "")
	in := fs.String("in", "", "")
	ctx := fs.String("context", "", "")
	sigPath := fs.String("sig", "", "")
	check(fs.Parse(args))
	if *dir == "" || *party < 0 || *in == "" || *ctx == "" || *sigPath == "" {
		die("-dir, -party, -in, -context and -sig are required")
	}
	sg, err := os.ReadFile(*sigPath)
	check(err)
	if err := mldsa.Verify(verifyingKey(*dir, *state, *party), message(*in), sg, options(*ctx)); err != nil {
		die("INVALID ML-DSA signature of clinic %d (context %q)", *party, *ctx)
	}
	fmt.Printf("ML-DSA signature of clinic %d valid\n", *party)
}

func main() {
	if len(os.Args) < 2 {
		die("usage: sig keygen|pin|sign|verify [flags]")
	}
	cmds := map[string]func([]string){"keygen": cmdKeygen, "pin": cmdPin, "sign": cmdSign, "verify": cmdVerify}
	f, ok := cmds[os.Args[1]]
	if !ok {
		die("unknown command %q", os.Args[1])
	}
	f(os.Args[2:])
}
