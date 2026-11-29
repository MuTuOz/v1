# datasense63_app

Flower 1.40 app for the DataSense-63 experiment (`results/datasense_net63_v1/`).
`researchfl_net63/` is a byte-identical copy of `pre_pi_app/researchfl/` for
`common.py`, `client_app.py` and `schema.json`; `server_app.py` differs only in
the allowed results root (`results/datasense_net63_v1`). `scripts/38_datasense_net63.py`
asserts these hashes before every Flower launch. The input dimension comes from
`len(config["features"])` (63 here), exactly as in the original app.
