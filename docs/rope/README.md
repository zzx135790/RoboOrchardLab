# BIP3D RoPE consumer boundary

The BIP3D FlagRoPE plugin keeps camera/proposal token geometry, projection,
masking, grouping, and attention kernels in the benchmark repository. The
`RopeContractConsumer` bridge in
`projects/bip3d_grounding/plugins/flagrope/contract_consumer.py` is the
explicit `contract` selector: it calls a provider session to transform Q/K/V,
executes the native kernel callback, and restores the resulting message.

The existing plugin path remains the explicit `legacy` selector. `compare`
runs both callbacks and records the maximum absolute output difference. A
sealed boundary receipt is kept at
`docs/rope/bip3d-rope-contract-compatibility.json`; it does not alter BIP3D's
decoder lifecycle or checkpoint topology.
