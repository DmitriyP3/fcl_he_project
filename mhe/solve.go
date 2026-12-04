package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"sync"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/lintrans"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/multiparty"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
)

// ltLogScale is log2 of the plaintext scale of the masking matrices (callers pass them with max |entry| = 1): a
// ciphertext of scale 2^100 leaves matmul at
// scale 2^150, which leaves 2^29 of headroom for |values| in Q = 2^180 and puts the smudging noise of decryption
// (2^64) at 2^-86 of a unit value.
const ltLogScale = 50

// blockDiagonals returns the non-zero diagonals of the slots x slots block-diagonal matrix with the d x d matrix
// P (row-major, zero-padded to B x B) in every B-slot block: out[k][blk*B+i] = P[i][i+k].
func blockDiagonals(P []float64, d, B, slots int) lintrans.Diagonals[float64] {
	diag := lintrans.Diagonals[float64]{}
	for k := -(B - 1); k <= B-1; k++ {
		var v []float64
		for i := 0; i < d; i++ {
			j := i + k
			if j < 0 || j >= d || P[i*d+j] == 0 {
				continue
			}
			if v == nil {
				v = make([]float64, slots)
			}
			for blk := 0; blk < slots/B; blk++ {
				v[blk*B+i] = P[i*d+j]
			}
		}
		if v == nil {
			// every matmul uses the same diagonals, so that one set of rotation keys (solveGalEls) serves all
			v = make([]float64, slots)
		}
		diag[(k+slots)%slots] = v
	}
	return diag
}

// solveGalEls lists the Galois elements of every matmul with block size B: all diagonals -(B-1)..(B-1); with
// colmix, also the rotations by whole blocks (k B, k = 1 .. slots/B - 1) that colmix needs.
func solveGalEls(p ckks.Parameters, B int, colmix bool) []uint64 {
	idx := make([]int, 0, 2*B-1)
	for k := -(B - 1); k <= B-1; k++ {
		idx = append(idx, (k+p.MaxSlots())%p.MaxSlots())
	}
	els := lintrans.GaloisElements(p, ltParams(p, idx, ltLogScale))
	if colmix {
		have := map[uint64]bool{}
		for _, g := range els {
			have[g] = true
		}
		for k := 1; k < p.MaxSlots()/B; k++ {
			if g := p.GaloisElement(k * B); !have[g] {
				els = append(els, g)
				have[g] = true
			}
		}
	}
	// the library builds the list from a map: sort it so that every party and the server agree on the order
	sort.Slice(els, func(i, j int) bool { return els[i] < els[j] })
	return els
}

func ltParams(p ckks.Parameters, idx []int, logScale int) lintrans.Parameters {
	return lintrans.Parameters{
		DiagonalsIndexList:        idx,
		LevelQ:                    p.MaxLevel(),
		LevelP:                    p.MaxLevelP(),
		Scale:                     rlwe.NewScale(math.Exp2(float64(logScale))),
		LogDimensions:             p.LogMaxDimensions(),
		LogBabyStepGiantStepRatio: 1,
	}
}

// gkgCRP is the common random polynomial of one Galois element, derived from the consortium CRS.
func gkgCRP(c config, gkg multiparty.GaloisKeyGenProtocol, galEl uint64) multiparty.GaloisKeyGenCRP {
	key, err := hex.DecodeString(c.CRS)
	check(err)
	h := sha256.New()
	h.Write([]byte("fclhe-gkg-v1"))
	h.Write(key)
	var e [8]byte
	binary.LittleEndian.PutUint64(e[:], galEl)
	h.Write(e[:])
	prng, err := sampling.NewKeyedPRNG(h.Sum(nil))
	check(err)
	return gkg.SampleCRP(prng)
}

func needSolve(c config) {
	if len(c.LogP) == 0 {
		die("this consortium has no auxiliary modulus P: create it with setup -solve")
	}
}

func cmdGKGShare(args []string) {
	fs := flag.NewFlagSet("gkgshare", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	state := fs.String("state", "", "private directory of the clinic")
	party := fs.Int("party", -1, "")
	B := fs.Int("block", 512, "slots per column block")
	colmix := fs.Bool("colmix", false, "also the keys of colmix (rotations by whole blocks)")
	check(fs.Parse(args))
	c, p := loadConfig(*dir)
	needSolve(c)
	b, err := os.ReadFile(filepath.Join(*state, "mhe_sk.bin"))
	check(err)
	sk := rlwe.NewSecretKey(p)
	check(sk.UnmarshalBinary(b))
	gkg := multiparty.NewGaloisKeyGenProtocol(p)
	els := solveGalEls(p, *B, *colmix)
	blobs := make([][]byte, len(els))
	for i, g := range els {
		sh := gkg.AllocateShare()
		check(gkg.GenShare(sk, g, gkgCRP(c, gkg, g), &sh))
		blobs[i], err = sh.MarshalBinary()
		check(err)
	}
	writeBlobs(filepath.Join(*dir, fmt.Sprintf("mhe_gkg_%d.bin", *party)), uint64(len(els)), blobs)
	fmt.Printf("clinic %d: shares of %d rotation keys\n", *party, len(els))
}

func cmdGKGCombine(args []string) {
	fs := flag.NewFlagSet("gkgcombine", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	B := fs.Int("block", 512, "slots per column block")
	colmix := fs.Bool("colmix", false, "also the keys of colmix (rotations by whole blocks)")
	check(fs.Parse(args))
	c, p := loadConfig(*dir)
	needSolve(c)
	gkg := multiparty.NewGaloisKeyGenProtocol(p)
	els := solveGalEls(p, *B, *colmix)
	all := make([][][]byte, c.Parties)
	for q := 0; q < c.Parties; q++ {
		n, bl := readBlobs(filepath.Join(*dir, fmt.Sprintf("mhe_gkg_%d.bin", q)))
		if int(n) != len(els) || len(bl) != len(els) {
			die("rotation-key shares of clinic %d do not match the parameters", q)
		}
		all[q] = bl
	}
	out := make([][]byte, len(els))
	for i, g := range els {
		acc := gkg.AllocateShare()
		check(acc.UnmarshalBinary(all[0][i]))
		for q := 1; q < c.Parties; q++ {
			sh := gkg.AllocateShare()
			check(sh.UnmarshalBinary(all[q][i]))
			check(gkg.AggregateShares(acc, sh, &acc))
		}
		gk := rlwe.NewGaloisKey(p)
		check(gkg.GenGaloisKey(acc, gkgCRP(c, gkg, g), gk))
		var err error
		out[i], err = gk.MarshalBinary()
		check(err)
	}
	writeBlobs(filepath.Join(*dir, "mhe_gk.bin"), uint64(len(els)), out)
	fmt.Printf("%d rotation keys from the shares of %d clinics\n", len(els), c.Parties)
}

func cmdMatMul(args []string) {
	fs := flag.NewFlagSet("matmul", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	mat := fs.String("mat", "", "plaintext d x d matrix, row-major float64")
	d := fs.Int("dim", 0, "")
	in := fs.String("in", "", "")
	out := fs.String("out", "", "")
	add := fs.String("add", "", "optional plaintext vector (same layout as the ciphertexts) added to the result")
	B := fs.Int("block", 512, "slots per column block")
	ls := fs.Int("logscale", ltLogScale, "log2 of the plaintext scale of the matrix")
	check(fs.Parse(args))
	c, p := loadConfig(*dir)
	needSolve(c)
	P := readFloats(*mat)
	if *d <= 0 || *d > *B || len(P) != (*d)*(*d) || p.MaxSlots()%*B != 0 {
		die("matmul: need 0 < dim <= block, a dim x dim matrix and a block size that divides the slots")
	}
	eval := ckks.NewEvaluator(p, rlwe.NewMemEvaluationKeySet(nil, loadGaloisKeys(*dir)...))
	ecd := ckks.NewEncoder(p)
	diag := blockDiagonals(P, *d, *B, p.MaxSlots())
	lt := lintrans.NewTransformation(p, ltParams(p, diag.DiagonalsIndexList(), *ls))
	check(lintrans.Encode(ecd, diag, lt))
	lte := lintrans.NewEvaluator(eval)
	nf, cts := readCts(*in)
	var addv []float64
	if *add != "" {
		addv = readFloats(*add)
		if uint64(len(addv)) != nf {
			die("matmul: -add has %d values, the ciphertexts %d", len(addv), nf)
		}
	}
	res := make([]*rlwe.Ciphertext, len(cts))
	slots := p.MaxSlots()
	for i, ct := range cts {
		r, err := lte.EvaluateNew(ct, lt)
		check(err)
		if addv != nil {
			chunk := make([]float64, slots)
			copy(chunk, addv[i*slots:min((i+1)*slots, len(addv))])
			pt := ckks.NewPlaintext(p, r.Level())
			pt.Scale = r.Scale
			check(ecd.Encode(chunk, pt))
			check(eval.Add(r, pt, r))
		}
		res[i] = r
	}
	writeCts(*out, nf, res)
	fmt.Printf("matmul: %d ciphertexts, %d diagonals\n", len(cts), len(diag))
}

func loadGaloisKeys(dir string) []*rlwe.GaloisKey {
	_, bl := readBlobs(filepath.Join(dir, "mhe_gk.bin"))
	gks := make([]*rlwe.GaloisKey, len(bl))
	for i := range gks {
		gks[i] = new(rlwe.GaloisKey)
		check(gks[i].UnmarshalBinary(bl[i]))
	}
	return gks
}

// cmdColMix multiplies a column-packed encrypted matrix X (d x m_in; column j in slots
// (j / per) * slots + (j % per) * B + [0, d), per = slots / B) from the right by a plaintext m_in x m_out matrix S:
// output column j' = sum_j S[j][j'] X[:, j]. Every output ciphertext is a sum over input ciphertexts c and block
// rotations r of rot_{rB}(in[c]) times a plaintext that is constant on each block (the entry of S that moves block
// (q + r) mod per of ciphertext c to block q). The server learns nothing: S is its own, X stays encrypted.
func cmdColMix(args []string) {
	fs := flag.NewFlagSet("colmix", flag.ExitOnError)
	dir := fs.String("dir", "", "")
	mat := fs.String("mat", "", "plaintext m_in x m_out matrix, row-major float64")
	rows := fs.Int("rows", 0, "m_in")
	cols := fs.Int("cols", 0, "m_out")
	d := fs.Int("dim", 0, "column length d")
	in := fs.String("in", "", "")
	out := fs.String("out", "", "")
	B := fs.Int("block", 512, "slots per column block")
	ls := fs.Int("logscale", 35, "log2 of the plaintext scale of S")
	check(fs.Parse(args))
	c, p := loadConfig(*dir)
	needSolve(c)
	S := readFloats(*mat)
	slots := p.MaxSlots()
	if *d <= 0 || *d > *B || *rows <= 0 || *cols <= 0 || len(S) != (*rows)*(*cols) || slots%*B != 0 {
		die("colmix: need 0 < dim <= block, a rows x cols matrix and a block size that divides the slots")
	}
	per := slots / *B
	_, cts := readCts(*in)
	if len(cts) != (*rows+per-1)/per {
		die("colmix: %d ciphertexts for %d columns", len(cts), *rows)
	}
	eval := ckks.NewEvaluator(p, rlwe.NewMemEvaluationKeySet(nil, loadGaloisKeys(*dir)...))
	rot := make([][]*rlwe.Ciphertext, len(cts))
	for ci, ct := range cts {
		rot[ci] = make([]*rlwe.Ciphertext, per)
		rot[ci][0] = ct
		for r := 1; r < per; r++ {
			x, err := eval.RotateNew(ct, r**B)
			check(err)
			rot[ci][r] = x
		}
	}
	nOut := (*cols + per - 1) / per
	res := make([]*rlwe.Ciphertext, nOut)
	// output ciphertexts are independent: one worker per core, each with its own evaluator and encoder (Lattigo
	// evaluators and encoders keep scratch buffers and cannot be shared between goroutines)
	jobs := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < runtime.NumCPU(); w++ {
		wg.Add(1)
		go func(ev *ckks.Evaluator, en *ckks.Encoder) {
			defer wg.Done()
			v := make([]float64, slots)
			for co := range jobs {
				res[co] = colmixOne(p, ev, en, rot, S, v, co, per, *rows, *cols, *d, *B, *ls)
			}
		}(ckks.NewEvaluator(p, nil), ckks.NewEncoder(p)) // the products need no keys
	}
	for co := 0; co < nOut; co++ {
		jobs <- co
	}
	close(jobs)
	wg.Wait()
	for co, r := range res {
		if r == nil {
			die("colmix: output column block %d is zero", co)
		}
	}
	writeCts(*out, uint64(nOut*slots), res)
	fmt.Printf("colmix: %d -> %d ciphertexts\n", len(cts), nOut)
}

// colmixOne computes output ciphertext co of colmix (see cmdColMix); v is a scratch vector of the worker.
func colmixOne(p ckks.Parameters, eval *ckks.Evaluator, ecd *ckks.Encoder, rot [][]*rlwe.Ciphertext, S, v []float64,
	co, per, rows, cols, d, B, ls int) *rlwe.Ciphertext {
	var acc *rlwe.Ciphertext
	for ci := range rot {
		for r := 0; r < per; r++ {
			nz := false
			for i := range v {
				v[i] = 0
			}
			for q := 0; q < per; q++ {
				jo, ji := co*per+q, ci*per+(q+r)%per
				if jo >= cols || ji >= rows {
					continue
				}
				if s := S[ji*cols+jo]; s != 0 {
					for i := 0; i < d; i++ {
						v[q*B+i] = s
					}
					nz = true
				}
			}
			if !nz {
				continue
			}
			pt := ckks.NewPlaintext(p, rot[ci][r].Level())
			pt.Scale = rlwe.NewScale(math.Exp2(float64(ls)))
			check(ecd.Encode(v, pt))
			x, err := eval.MulNew(rot[ci][r], pt)
			check(err)
			if acc == nil {
				acc = x
			} else {
				check(eval.Add(acc, x, acc))
			}
		}
	}
	return acc
}
