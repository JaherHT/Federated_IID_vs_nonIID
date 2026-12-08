# Optional aggregation extension to wire protocol v2

The existing framing, array encoding, Fernet encryption and size limits remain
unchanged. `HELLO.can_aggregate: true` advertises the new client handler. Old
clients remain usable in centralized runs but cannot be elected. `WELCOME`
includes `architecture` and `expected_client_ids` in addition to existing fields.
Dataset identity and class-count guards are unchanged.

After collecting validated UPDATE messages for round r, delegated mode probes
only connected aggregation-capable clients that submitted a valid update in r.

| Message | Sender | Required data |
|---|---|---|
| RESOURCE_PROBE | Coordinator | round, token |
| RESOURCE_REPORT | Client | round, token, client_id, resources: cpu, ram, sampled_at, available |
| AGGREGATE | Coordinator | round, fresh token, dataset_id, strategy, method, trim_ratio, updates |
| AGGREGATE_RESULT | Elected client | round, token, client_id, method, ok |

Each relayed update includes client_id, n_train, and delta (dictionary of
float32 tensors) or probs (float32 public-size by class-count array). It excludes
training examples, labels and unrelated per-client metrics. A successful result
also carries result, contributors in request order, total_samples, and finite
nonnegative aggregation_seconds. An unsuccessful result carries an error string.

The elected client checks dataset, trained round, unique contributors, tensor
shapes, finite float32 values and positive counts. The aggregation implementation
supports weighted mean, coordinate median, weighted geometric median, and
coordinate trimmed mean. Probability results are row-normalized. The
coordinator checks sender connection, job token,
round, method, exact contributor list/count sum and result shapes/ranges/finite
values before applying it. It does not recompute the aggregate in delegated mode.

Tokens identify a probe/job attempt, not a separate authentication mechanism.
All participants use the team's existing shared key. This extension assumes
trusted clients and provides neither secure aggregation nor Byzantine proofs.

Probe responses time out after three seconds. Aggregation jobs time out after
aggregation.timeout_s (15 seconds by default). A failed elected connection is
closed and excluded from that round's next election. The coordinator retains the
validated input updates and retries with another eligible client. It never falls
back to local aggregation. No remaining candidate is a terminal run error.
Stale resource/job replies are ignored and cannot be accepted as training updates.

Timing is split into client-reported compute time and coordinator-observed job
duration. Probe RTT uses the reader-thread receipt timestamp. The byte counters
include framing, encryption and relayed traffic; they exclude TCP/IP overhead.

This is delegated computation over a central relay, not direct peer transport.
