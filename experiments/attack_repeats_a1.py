"""attack_repeats.py without the timing of the checks (amendment 1 of attack_repeats_protocol.json).

tool_guard_check.native_cost times the count check in process and takes the model of clinic 1 for the decrypted sum of
round 1. If the hold-out rule of clinic 1 has rejected the joint model, its model holds only its own images, the timed
check rightly fails and the whole run stops. Costs are not part of attack_repeats, so the timing is skipped; every
step of the tool, the attacks and the recorded outcomes stay the same.

    FCL_PROFILE=v2 python experiments/attack_repeats_a1.py guard --runs ... --out ...   (arguments of attack_repeats.py)
"""
import attack_repeats as A

_load = A.load_forgery


def load_forgery(tool_root):
    SF, TG = _load(tool_root)
    TG.native_cost = lambda fed, K: {}
    return SF, TG


A.load_forgery = load_forgery

if __name__ == "__main__":
    A.main()
