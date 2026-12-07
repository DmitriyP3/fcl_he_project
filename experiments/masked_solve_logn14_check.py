"""Two-sided masked solve at ring degree N = 2^14 (post-quantum 128-bit parameters), outside a protocol.

`mhe setup` fixes N = 2^13; with logQP 218 the masked solve then meets only the classical 128-bit bound of the
HomomorphicEncryption.org standard (218), not the post-quantum one (202 for N = 2^13; 411 for N = 2^14). Every other
`mhe` command reads N from mhe_params.json, so this check runs masked_solve_twosided_check.py unchanged and only
rewrites logN (and the slot count) in mhe_params.json right after setup, before any key is generated. Neither mhe nor
the hashed experiment is changed.

  python experiments/masked_solve_logn14_check.py --dataset tissuemnist --regime n1000 --seed 201 --out X.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import masked_solve_check as MSC  # noqa: E402
import masked_solve_twosided_check as TS  # noqa: E402

LOGN = 14
_run = MSC.Consortium.run


def run(self, *args):
    out = _run(self, *args)
    if args[0] == "setup":
        p = os.path.join(self.dir, "mhe_params.json")
        with open(p, encoding="utf-8") as f:
            c = json.load(f)
        c["logN"], c["slots"] = LOGN, 2 ** (LOGN - 1)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(c, f, indent=2)
        print(f"parameters rewritten: N=2^{LOGN}, logQP={c['logQP']}, slots {c['slots']}", flush=True)
    return out


if __name__ == "__main__":
    MSC.Consortium.run = run
    TS.main()
