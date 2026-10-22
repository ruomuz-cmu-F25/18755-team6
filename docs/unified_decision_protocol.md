# Unified Decision Protocol

Every domain is expressed as a **capacity-constrained local movement decision**.
For one passenger, shipment unit, or train-flow unit, the student chooses either
`NEXT_HOP(edge_id)` among feasible outgoing edges or `REJECT`. This does not
claim that airline dispatch, rail control, and freight allocation are identical;
it fixes the shared subproblem used for transfer evaluation.

The policy receives only feasible 1-hop actions and the ordered core feature
schema: remaining capacity ratio, load ratio, normalized delay, normalized cost,
availability, and destination progress. It receives neither raw node IDs nor a
domain label. Source-specific meanings are declared in
`transnet.decision_contract.FEATURE_MAPPINGS`.

Partial information is an explicit experimental factor: radius (`1-hop`, later
`2-hop`) and a deterministic feature mask. Remote failures are therefore hidden
unless they affect currently observed edge state. Full-information teacher
policies are references, not claims of universal operational optimality.

Report network resilience separately from policy performance. Resilience uses
post-failure connectivity/capacity/service potential; policy performance uses
served demand, delay, cost, rejected demand, recovery ratio, and decision time.
