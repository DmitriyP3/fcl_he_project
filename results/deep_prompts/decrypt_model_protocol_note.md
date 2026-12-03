# Note on decrypt_model_protocol.json (written after the protocol was committed, before any confirmation result)

The protocol was committed in 755bc06 before the confirmation runs. Its `code_sha256` was computed on the
author's Windows working copies. Two of the five files were in CRLF form there:

- experiments/masked_solve_check.py
- experiments/means_privacy.py

Git stores both with LF line endings, so their hash matches the protocol only after LF is converted to CRLF:

    git show 755bc06:experiments/masked_solve_check.py | sed 's/$/\r/' | sha256sum

The other three files (decrypt_model_privacy.py, mhe/main.go, mhe/solve.go) match as stored. The protocol JSON
itself is not edited, so its own sha256 (decrypt_model_protocol.sha256) stays valid.
