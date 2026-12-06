// Command cancel is the ciphertext-cancellation attack on encrypted additive aggregation, used only by the
// experiments that test the defence. A deviating clinic that has seen other clinics' ciphertexts submits
//
//	own - sum(others)
//
// instead of a fresh encryption of its own statistics. The result is a valid ciphertext at the same level and
// scale, it can be signed with the clinic's own key, and nothing about it reveals its dependence on the other
// ciphertexts (RLWE ciphertexts are malleable). After the honest joint decryption of the total, the deviating
// clinic subtracts its own plaintext and obtains the contribution of the clinics it did NOT cancel, e.g. one victim.
//
//	cancel -dir D -own own.ct -out forged.ct other1.ct other2.ct ...
package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "cancel:", err)
		os.Exit(1)
	}
}

func params(dir string) ckks.Parameters {
	var c struct {
		LogN     int   `json:"logN"`
		LogQ     []int `json:"logQ"`
		LogP     []int `json:"logP"`
		LogScale int   `json:"logScale"`
	}
	b, err := os.ReadFile(filepath.Join(dir, "mhe_params.json"))
	check(err)
	check(json.Unmarshal(b, &c))
	p, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: c.LogN, LogQ: c.LogQ, LogP: c.LogP, LogDefaultScale: c.LogScale})
	check(err)
	return p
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
	cts := make([]*rlwe.Ciphertext, cnt)
	for i := range cts {
		var l uint64
		check(binary.Read(r, binary.LittleEndian, &l))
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

func main() {
	dir := flag.String("dir", "", "consortium folder")
	own := flag.String("own", "", "the deviating clinic's own fresh ciphertext")
	out := flag.String("out", "", "forged ciphertext")
	flag.Parse()
	p := params(*dir)
	eval := ckks.NewEvaluator(p, nil)
	n, acc := readCts(*own)
	for _, f := range flag.Args() {
		m, cts := readCts(f)
		if m != n || len(cts) != len(acc) {
			check(fmt.Errorf("incompatible ciphertext files"))
		}
		for i := range acc {
			check(eval.Sub(acc[i], cts[i], acc[i]))
		}
	}
	writeCts(*out, n, acc)
	fmt.Printf("forged: own minus %d ciphertext files\n", len(flag.Args()))
}
