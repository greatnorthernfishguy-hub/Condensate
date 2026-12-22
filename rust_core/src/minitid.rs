// ---- Changelog ----
// [2026-12-22 13:25] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- KISS and Pith rework, step 5, SHADOW
// What: the provider_context request now carries what is in front of the model as a WINDOW: every genuine
//       human turn and every assistant turn's text, in order (conversation_window). The daemon's answer may
//       carry a `conversation` part (the window's turns as the phrases the mind holds for them); it is kept
//       on success AND on failure and written to the #433 review record under `window` (per turn: who,
//       chars, 8 hex of its sha256 -- never a second copy of the text; the window's bytes; the time the
//       daemon took; the daemon's conversation part). NOTHING of it reaches a model: compose_provider_messages
//       and select_forwarded are untouched.
// Why:  Josh 2026-12-21: KISS is the middleman over the context window ("extract the gestalt"); "Plan is to
//       send it to the model once we can see anything that CAN replace the chat history coming through."
//       Josh 2026-12-22: "Yes to 1 and 2 ... this is a rework, not a new build." Until now the request sent
//       the current instruction alone, so nothing could show what the mind holds of the window.
//       Design: docs superpowers/specs/2026-12-21-kiss-and-pith-on-todays-mind-design.md s4.2, s12.
// How:  the gateway sends TEXTS; the engine names them (the id rule is never copied here: law review of the
//       design). A human turn's text is genuine_user_text (the deposit's own cut), with its genuine blocks
//       as `parts` when it has several; an assistant turn's text is its text blocks joined with no
//       separator (as reconstruct_assistant_text joins a response's deltas). daemon_provider_context returns
//       (context, conversation). PithOutcome / PithRewrite carry the review value; review_record takes it.
//       The old test "the instruction is the only cue" is replaced: that rule is the one this step changes.
// [2026-10-29] DudeMan CC (Claude Opus 5.5, laptop) — Card 9 (zero-replay switch) + #433 review
//   retention, on the checked card stack (7fbbe83) merged with the deployed line (be77994, #1173/#1185)
// What: (1) MERGE: the card stack (Cards 2/7/7b, counts line) and the deployed durable-deposit line had
//       diverged at 7cb779c (#1200). Kept both: #1176/#1185/#1189 locked durable appends + torn-tail repair;
//       #1173 once-per-human-turn user deposit with claim/release; #714 Pith-failure deposits + loss
//       counters. ONE RULE CHANGED, for review: #1173's claim/release supersedes Card 7b's
//       UndepositedTurn drop-guard. A request that ends before its deposit (send failed, client gone,
//       accumulator died) or a user frame that fails to write RELEASES the claim, so the next request of
//       the same human turn deposits the prompt. [FINAL RULE, after the review rounds below:] such a
//       deferred prompt is counted on the new `released=` field (USER_CLAIMS_RELEASED) -- also when there is
//       no claim to undo (tracker off or its lock poisoned: those requests deposit untracked). It is LOST
//       (turn_deposits_lost, with an ERROR line) when a newer claim blocks the release, when the session's
//       next claim is a new turn (UserDepositTracker::deferred), or when the deferred list overflows
//       (oldest, "presumed lost"); eviction alone presumes nothing. Requests without session identity, and
//       untracked ones, cannot be settled. Definite losses also count on turn_deposits_lost: an assistant
//       frame that cannot be written (#1173 only logged it) and a dead accumulator on a turn (#717 path 1). (2) CARD 9: MINITID_PITH_ZERO_REPLAY (LAW 5), OFF unless exactly "1". Off = shadow:
//       the ORIGINAL bytes are forwarded at once, byte-for-byte (select_forwarded); Pith runs in the
//       background on a spaced, single-flight SAMPLE of requests (ShadowGate) and writes nothing to the
//       live mind -- the counts line + review records show what it composed or why it failed. "1" = live swap: Pith's
//       composition forwarded when it composed one; any failure forwards the original (P309(1)). The
//       deployed build's MINITID_PITH_PENINSULA is not read (it was removed in 951f360). (3) #433
//       RETENTION (Josh 2026-10-29): MINITID_PITH_REVIEW_DIR (LAW 5), unset = off. Set = one JSON line per
//       /v1/messages request in <dir>/pith-review-YYYYMMDD.jsonl (UTC): ts, mode, path, stripped,
//       session_sha256 (digest only), msgs_in, failure {what, why}, composed_messages (verbatim, or null).
//       Dir 0700, files 0600, one process lock per write, written off the response path; a record that
//       cannot be written counts on `review_lost=`. Nothing sends a record anywhere. (4) Counts line
//       gains `mode= pith_bytes= released= review_lost=` (appended; existing fields unchanged).
// Why:  Josh 2026-10-29: Pith stays off until the prompts it builds are good, and "we want to see what it's
//       trying to output, good, bad, and indifferent". The deployed binary passed through only because
//       composition failed (#1200: replace-mode flag on, ~1,000 discarded contexts a day, no reason logged).
// How:  merge with the six minitid.rs conflicts resolved as above; Card 7b's three tests for the removed
//       guard/helper replaced by tests of the merged rule; #1173's end-to-end test now counts turn frames
//       apart from the raw Pith-failure frames the stack deposits on the same tract. cargo test --features
//       minitid --bin minitid: 100 passed, 0 failed (x3). Not deployed; the live swap is Josh's go.
//       LE review (neurograph-law-enforcer, VIOLATIONS FOUND, none critical) folded: F1 a released prompt
//       whose session moves on to a new turn (or is evicted) is settled as lost (UserDepositTracker::
//       deferred); F2 a failed user frame with the tracker off counts as lost; F3 the counts-line doc
//       names which counter each path bumps; F4 the e2e test clears the two Card 9 switches, not the dead
//       MINITID_PITH_PENINSULA; F5 deposit_turn_at takes its loss counter (exact test counts); F6 review
//       dir/file modes enforced on pre-existing paths too. 102 passed, 0 failed (x3).
//       Grok 4.7 cross-family review of c2779bc (PASS-WITH-NOTES) folded: G1 a release that cannot undo its
//       claim (a newer claim holds the key, or the tracker lock is poisoned) is a LOST prompt, not deferred
//       -- release() reports whether it undid the claim and account_release() books it on released= or
//       turn_deposits_lost=; G3 loss counters injectable (LossCounters, await_accumulator) with exact
//       tests, incl. real panicked/cancelled accumulators; G5 the e2e test also clears
//       MINITID_PENINSULA_SOCK. G2/G4 were already fixed by LE F2/F6. 103 passed, 0 failed (x3).
//       NON-BLOCKING SHADOW (Josh 2026-10-29 "Yes to all 3", after the :9091 canary found every Pith call
//       timing out -- #1201: miniTID's 1.5 s read / 2 s cap vs the daemon's 5 s graph_busy lock wait):
//       pith_pass() is the per-request Pith work (rewrite, raw failure deposit, review record, counts line);
//       live mode awaits it with the unchanged live limits (PithDaemon::from(sock): 1.5 s read, 2 s total);
//       shadow mode forwards the original bytes AT ONCE and runs it in the background (shadow_pith) with
//       MINITID_PITH_SHADOW_TIMEOUT_MS (LAW 5, default 15000, clamped 1000-120000), single-flight
//       (SHADOW_IN_FLIGHT / ShadowSlot): a request arriving while one runs is skipped -- counted
//       (`shadow_skipped=`), logged, and recorded under #433 as path "shadow_skipped" -- never queued on the
//       daemon's lock (the 2026-10-04 66-request pile-up). A not-fresh daemon answer now names the daemon's
//       state and warnings (not_fresh_reason: e.g. state=unavailable warnings=graph_busy). Second canary
//       (:9091, 3 turns / 5 requests): shadow, records written, each failure now the daemon's own answer.
//       107 passed, 0 failed (x3).
//       LE delta re-check (c2779bc..1a3f83b, VIOLATIONS FOUND, none critical) folded: N1 "lost" now means
//       only a release blocked by a NEWER claim (ReleaseOutcome); tracker off / poisoned lock / Untracked
//       early end are deferred (released=), since every such request deposits; N2 every loss settled inside
//       the tracker is published with one ERROR line (publish_settled; also drained after releases); N3
//       eviction no longer presumes a loss, the deferred list's overflow drops its OLDEST entry as
//       "presumed lost"; N4 the shadow slot is held until the socket worker ends (PithDaemon::hold_worker),
//       the shadow timeout floor is 6 s (> the daemon's 5 s lock wait), MINITID_PITH_SHADOW_MIN_INTERVAL_MS
//       (LAW 5, default 30 s) spaces shadow passes -- live mode has NO single-flight and must not be
//       switched on before #1201 is fixed (swap gate); N5 counts-line / USER_CLAIMS_RELEASED docs refreshed;
//       N6 a skipped request gets the full counts line; N7 the shadow gate is injectable (ShadowGate,
//       shadow_pith_with; pith_pass takes the tract path so a test can never write the live tract) with a
//       hanging-socket test; N8 a skipped request still advances the KISS cadence gate. 108 passed (x3).
//       SHADOW WRITES NOTHING TO THE LIVE MIND (Josh 2026-10-29: "No reason for it to write and bloat the
//       live mind"): a Pith failure is deposited raw on the tract only in live zero-replay mode; in shadow it
//       goes to the #433 review record + counts line only. LE final check of 584c09f (COMPLIANT WITH NOTES,
//       no shadow-deploy blocker) folded: F1 the untracked label names "tracker off or its lock poisoned";
//       F2 untracked releases documented as never settled; F4 the changelog "What" text and the proxy
//       comment state the final rules; F5 the 6 s floor's coupling to CC_NG_PROVIDER_LOCK_WAIT_S noted; F6
//       shadow spacing on a monotonic clock. F3 (spacing 0 allowed) left to Josh, documented unsafe while
//       #1201 is open. 109 passed, 0 failed (x3).
//       Grok final check of 584c09f (PASS-WITH-NOTES) folded: F1 a spacing-clock reading before the last
//       start counts as elapsed (the gate cannot stick; the clock is already monotonic since the LE fold);
//       F2 the N3 eviction test now evicts a key that still holds a released claim (prev Some), verified to
//       fail against the old eviction-is-a-loss rule. 109 passed, 0 failed (x3).
// [2026-09-29] Z2 zone manager (Claude Opus 5.5, Claude Code) — Card 7b:
//   a turn miniTID read but could not deposit is counted and named
//   (#717, #719)
// What: (1) A panicked or cancelled response accumulator used to return
//       without counting; on a /v1/messages request it now counts one lost
//       turn on TURN_DEPOSITS_LOST (deposit_turn_when_accumulated, which
//       proxy() now spawns).  (2) The extracted human turn is now held by
//       an UndepositedTurn guard until proxy() hands it to that deposit.
//       Any earlier end of proxy() drops the guard, which counts the turn
//       on TURN_DEPOSITS_LOST: the failed upstream send (502, #717), the
//       req_method `?` (400), and the handler future dropped mid-await on
//       client disconnect (#719).  Responses are unchanged.  Not counted:
//       any stop of the process (SIGTERM, SIGINT, SIGKILL) -- miniTID has
//       no graceful shutdown, so no Drop runs, and the counters die with
//       the process anyway.  request_counts_line's doc now says when those
//       losses are named.  An unused test binding (tool metadata on isMeta)
//       is dropped.
// Why:  Executive Packet 338, Card 7b; LE finding 1 of the Card 7 check
//       and of the Card 7b check (#719, folded in by chief-003).  Same #560
//       ruling as #714: count and name, no alarm, no abort, no reroute.
// How:  The loss decisions live in deposit_turn_when_accumulated and the
//       guard, both of which take the counter, and the two new tests drive
//       them on a local counter: a real panicking task, a real aborted
//       task and real deposit paths; a guard dropped by an early return
//       and by a future dropped while parked at an await; a handed-off
//       turn.  By reading only: that proxy() passes &TURN_DEPOSITS_LOST
//       (the static would race across parallel tests), creates the guard
//       right after extraction, and hands it off only where it spawns the
//       deposit, passing is_messages and the handed-off message; that the
//       guard's blank-text rule matches deposit_turn's write rule; and that
//       the 400 and 502 responses are unchanged.  Outside this repo and
//       untested: that axum/hyper drops the handler future when the client
//       disconnects (the parked-future test stands in for it).  The
//       tract path is now resolved when the deposit task starts rather
//       than after the accumulator finishes.  cargo test --features
//       minitid --bin minitid: 77 passed.
// [2026-09-29] Z2 zone manager (Claude Opus 5.5, Claude Code) — Card 7
//   check fix-up (Chief ruling, option b)
// What: request_counts_line's doc now states the real #714 guarantee
//       (process-wide cumulative counters; a loss is named on a later
//       counts line; the last loss before idle/restart is not named; a
//       restart zeroes both) instead of "never traceless", and drops the
//       stale Packet 178 cite.  The eviction test's reminder check matches
//       the JSON-escaped needle (it could never fail before) and first
//       proves the needle is found in the input.  The Card 7 entry's
//       "byte-for-byte" is qualified for isMeta/compact-summary clutter.
//       deposit_turn takes its tract path as a parameter; a new test counts
//       an unwritable turn deposit once through count_lost_deposit, as the
//       proxy does on TURN_DEPOSITS_LOST (the static itself stays untested:
//       it would race across parallel tests).  Test
//       provider_socket_request_contains_cues_and_no_history is renamed
//       ..._contains_the_cue_and_no_history.
// Why:  Card 7 LE check findings 3, 4, 6 and 7 (return
//       zr-card7-minitid-quest-removal-review-001-le.md); the loss paths in
//       findings 1-2 are #717, a separate follow-up.  Re-check (LE,
//       review-002) found the TURN_DEPOSITS_LOST test claim false and the
//       statics' "visible" doc an overclaim; both reworded.
// How:  Path injection follows deposit_pith_failure, so the existing turn
//       test no longer sets CC_GATEWAY_TRACT_PATH (process-global) either.
//       No behavior change.  cargo test --features minitid --bin minitid:
//       75 passed.
// [2026-09-29] Z2 zone manager (Claude Opus 5.5, Claude Code) — Card 7:
//   Quest removed; lost deposits counted and named; dead path-class arm
// What: (1) miniTID no longer knows what Quest is.  Its banner constant,
//       extraction, the quest_focus cue to provider_context, the composition
//       re-injection and rail-count check, the rail marker, the usability
//       check and the "ambiguous rails" failure class are gone.  Client text
//       of that kind is ordinary content: in the live tail it passes through
//       byte-for-byte, except that an isMeta or compact-summary message
//       there is dropped as clutter like any such message; in history it
//       is evicted like any history.
//       (2) #714: deposit_experience_entry, deposit_turn and
//       deposit_pith_failure return their io::Result instead of discarding
//       it (`let _ =`); count_lost_deposit bumps FAILURE_DEPOSITS_LOST or
//       TURN_DEPOSITS_LOST, and every counts line reports both as
//       failure_deposits_lost= / turn_deposits_lost=.  (3) #715: the one
//       success site builds `failure: None`; the dead (Some, Some) arm in
//       request_path_class shares the failure arm.
// Why:  Card 7 (Exec P320/P336/P337); Pith PRD §3.1/§12.1 (Card 1, docs
//       fef33d2b): the instruction is the only cue and client content is
//       never special-cased.  #714 under #560's ruling: counted and named,
//       no per-occurrence alarm, no abort, no reroute.  #715 LAW 3.
// How:  Rust checks match exhaustiveness by type, so the (Some, Some) arm
//       cannot simply be deleted; folding it keeps the class conservative.
//       The daemon reads the dropped cue with a '' default (laptop
//       cc-ng-daemon.py:1667, VPS cc_ng_host.py:1027), so neither breaks.
//       cargo test --features minitid --bin minitid: 74 passed.
// [2026-09-29] Z2 zone manager (Claude Opus 5.5, Claude Code) — Card 2
//   stale-comment fix-up for the pass-through restore
// What: the Cadence behaviour header, the test-module banner and the
//       unparsable-body test's comment now describe pass-through on failure;
//       that test is renamed unenvelopable_... -> unparsable_bodies_forward_
//       bytes_and_report_failure (matching its path class). No behavior change.
// Why:  e303896 review notes (grok XF #8962, LE #9002) and the Card 2 LE
//       check of fab6ed2 (#9231): the comments still described the superseded
//       envelope ("rewritten ... on any failure";
//       "the failure mode is the §12.1 failure envelope"). Chief ruling:
//       main must not carry an inaccurate comment about envelope semantics.
// How:  comment text and one test name changed in place. cargo test: 76 passed.
// [2026-09-26] Z2 worker (OpenCode, deepseek-v4.1-flash) — restore Pith-failure
//   pass-through (Exec P309(1), LAW 3; envelope superseded)
// What: every Pith failure forwards the original inbound request bytes upstream
//       byte-for-byte, the pre-951f360 behavior.  failure_envelope(),
//       PITH_NOTICE_PREFIX, PithFailure::notice() and the notice/human-turn
//       detection the counts line carried are gone; no notice is injected and
//       no history is dropped on failure.  Gate refusals (no genuine human
//       turn, missing session identity, poisoned lock), ambiguous Quest rails,
//       daemon/socket/timeout errors, unusable or empty provider context, and
//       composition/tail failure all forward the original bytes.  Compaction
//       exemption, the non-JSON/no-messages forward, the success path,
//       PithFailure's what/why/deposit_text and deposit_pith_failure() are
//       unchanged.
// Why:  Josh's ruling, 2026-09-26: "When Pith fails, there HAS to be
//       pass-through, in order for any model to remain useful to fix anything
//       else. No massive history CAN build up, anyway, between KISS and Pith."
//       Executive Packet 309(1); LAW 3 restore of pre-951f360 behavior; the
//       failure envelope is superseded (P155(3), P158(3), P161(1), the P167
//       Pith PRD §12.1 edit, and the P174(2) amnesia rationale).
// How:  pith_failure_outcome() returns the original message array;
//       rewrite_request_body() returns body: None (so proxy forwards body_bytes
//       unchanged) whenever the outcome reports a failure.  request_path_class()
//       keeps the failure/unparsable split via PithFailure::what ("request
//       body" is the unenvelopable body).  request_counts_line() drops the dead
//       notice field and counts genuine human turns directly.  Tests that
//       asserted the envelope are replaced by per-failure-class byte-identity
//       tests.  cargo test: 76 passed, 0 failed (was 74).
// [2026-06-22] Claude (Sonnet 4.6) — Initial build
// What: CC-native KISS proxy for the Anthropic API.
// Why:  KISS runs inside the NG sidecar (gateway-side, neurograph_rpc.py).
//       CC has no gateway — it calls api.anthropic.com directly. This binary
//       is that gateway, stripped to what CC actually needs: message
//       compression + transparent upstream streaming.
// How:  axum 0.8 HTTP server → KISS message compressor (Rust-native, no
//       Python round-trip) → reqwest upstream → SSE stream passthrough.
//       CC sets ANTHROPIC_BASE_URL=http://127.0.0.1:$MINITID_PORT.
// [2026-07-16 DudeMan CC] — miniTID substrate peninsula (P1/P2), gated OFF
// What: apply_pith_peninsula() + daemon_compress_history()/message_text()/
//       set_compressed_text(). When MINITID_PITH_PENINSULA=1, older-than-window
//       turns are compressed by the CC daemon's substrate-informed Pith (via
//       daemon.sock compress_history) instead of the 60-char faux-KISS cut.
// Why:  CC Body Architecture Primitive B — move compression from the blind
//       proxy into the substrate-connected peninsula; the real replacement for
//       faux KISS (retires task #49). Law-enforcer PASS (intra-module IPC).
// How:  blocking UnixStream on spawn_blocking + tokio timeout (async runtime
//       never stalls); JSON newline frames; splice preserves tool_use/
//       tool_result; fail-soft → inline faux compression on any daemon failure.
//       Default OFF (honest passthrough); socket via MINITID_PENINSULA_SOCK.
// [2026-09-12] Codex (GPT-5.6 Sol) — Preserve the live human instruction
// What: Exclude the latest genuine user message, as a complete Value, from
//       both faux-KISS and Pith history compression; use the same genuine-user
//       predicate for turn deposit and compression protection.
// Why:  Five tool-use/result pairs can push the current instruction outside
//       the ten-message numeric window during the same turn. Pith then reduced
//       the live task to a keyframe and the working CC lost its assignment.
// How:  Build a sparse eligible-index mask, send only eligible history to
//       Pith, splice results through that mask, and reuse it for fail-soft faux
//       compression. The previous human turn becomes eligible when a newer
//       genuine human instruction arrives.
// [2026-09-13] Codex (GPT-5.6 Sol) — Bind cadence to genuine human turns
// What: Key KISS/Pith state from Claude's request metadata, partition agent
//       sidechains, and reuse one gate decision throughout each human turn.
// Why:  Tool-loop requests were consuming warmup/GOP cadence and the first-
//       prompt hash could merge sessions or change after native compaction.
// How:  Parse metadata.user_id without logging it, track the latest genuine
//       human marker/count, bypass native compaction requests, and fail open
//       whenever stable request identity is unavailable.
// [2026-09-13] Codex (GPT-5.6 Sol) — Harden cadence identity and state bounds
// What: Detect Claude's native compaction prompt without relying on a header,
//       derive turn identity from genuine human blocks only, and cap session
//       cadence state with deterministic least-recently-used eviction.
// Why:  The localhost miniTID route does not retain Claude's native compaction
//       header, injected hook blocks changed the turn hash, and abandoned
//       sessions otherwise accumulated for the lifetime of the daemon.
// How:  Bypass on the latest user-role compaction prompt before state access,
//       share one filtered human-text extractor with deposits and cadence, and
//       keep an env-bounded access-order store that never evicts the active key.
// [2026-09-13] Codex (GPT-5.6 Sol) — Compose each request from the live CC mind
// What: Replace peninsula history keyframes with one fresh provider_context
//       assembled from CC's live NeuroGraph, the exact current instruction and
//       Quest orientation, and the intact current tool episode.
// Why:  Replaying or periodically restoring transcript history is not Pith.
//       Provider context must come from the substrate's current learned
//       topology and activation on every request, including warmup/GOP turns.
// How:  Extract the already-rendered Quest text from Claude's request (never
//       Quest storage), cue the existing daemon socket verb, evict obsolete
//       history only after a valid fresh response, and fail open unchanged.
//
// [2026-09-21] OpenCode (kimi-k2.7-code) — delete faux `apply_kiss`
// What: remove compress_content, compress_message_content, compression_indices,
//       apply_faux_at_indices, apply_kiss, and all tests that asserted the
//       60-char first-sentence truncation as desired behavior.
// Why:  Lane 4 of kiss-pith-zone-20260920. Real KISS lives in cc_ng_organism.py;
//       the Rust proxy's faux stopgap was a misnamed, shittier Pith job. Honest
//       passthrough (forward the request byte-for-byte) is the correct fallback
//       when the peninsula is off or unavailable.
// How:  Introduce rewrite_request_body(); return None for peninsula-off so the
//       caller forwards the original body_bytes unchanged. Keep gate_decision_for_body
//       and KISS_RECENT_WINDOW untouched (the latter is still used by Pith's
//       bounded_current_episode). KISS_RECENT_WINDOW was NOT deleted because it
//       has a live Pith caller outside the faux-KISS set.
// [2026-09-22] Chief (OpenCode) — Correct stale cadence comment
// What: Replace the "Cadence behaviour (input-side gating...)" header so it no
//       longer claims the Rust proxy performs KISS warmup/GOP gating.
// Why:  LAW 3 shrapnel: a comment describing behaviour that was removed when
//       faux apply_kiss was deleted. The proxy is now honest passthrough or
//       peninsula rewrite; cadence decisions live in cc_ng_organism.py.
// How:  Rewrote the cadence comment block and kept KISS_WARMUP_TURNS /
//       KISS_FORCE_FULL_EVERY as dead-code scaffolding for a future pass.
// SUPERSEDED 2026-09-23 (zone manager, kiss-pith-to-spec-20260923, law-enforcer
//   review before an unrelated fast-forward merge to master) — this entry's own
//   "How" was itself wrong, kept for history, not guidance; see the entry below.
// [2026-09-23] zone manager (kiss-pith-to-spec-20260923) — correct the correction
// What: fix two false claims the 2026-09-22 comment introduced. (1) It called
//       KISS_WARMUP_TURNS/KISS_FORCE_FULL_EVERY "dead-code scaffolding" — they
//       are read on every /v1/messages request via decision_for_request()
//       (:409), which mutates live per-session state (turn_count, since_full).
//       (2) It attributed warmup/GOP/full-pass decisions to cc_ng_organism.py —
//       grepped that file on NeuroGraph main (f322bad): no warmup/GOP/cadence
//       logic exists there. Its KISS is the input-boundary redundancy gate
//       (:1430-1561), a different mechanism entirely.
// Why:  LAW 4 (fix interface/contract mismatches at the source) — a comment
//       correcting stale shrapnel that is itself factually wrong is still
//       shrapnel. Caught by neurograph-law-enforcer review before this zone's
//       unrelated fast-forward of this commit onto master (kiss-pith-to-spec-
//       20260923 build order item: Contested §5, Executive Packet 068).
// How:  The constants ARE still computed live (decision_for_request, :371-414,
//       returns a GateDecision); the computed decision is what's unused —
//       apply_provider_result's `_decision: GateDecision` parameter (:876)
//       discards it. gate_decision_for_body (:421) still separately gates
//       *whether the peninsula rewrite runs at all* (session identity +
//       compaction-request bypass) — that gating is real and live, distinct
//       from the discarded warmup/GOP value. No file currently applies
//       cadence-based compression; that removed cc_ng_organism.py attribution
//       is not replaced with a new one because none exists. Whether to wire
//       the computed decision to something or delete the computation entirely
//       is an open design call, not resolved by this comment fix (punchlisted:
//       docs/punchlist/open/condensate.md #481).
// [2026-09-23] zone manager (kiss-pith-to-spec-20260923) — env-var-ify the
//   cadence thresholds (Contested item 5, Executive Packet 068 ruling)
// What: KISS_WARMUP_TURNS/KISS_FORCE_FULL_EVERY became
//       DEFAULT_KISS_WARMUP_TURNS/DEFAULT_KISS_FORCE_FULL_EVERY, read through
//       new kiss_warmup_turns()/kiss_force_full_every() accessors that honor
//       MINITID_KISS_WARMUP_TURNS/MINITID_KISS_FORCE_FULL_EVERY (clamped,
//       same configured_*(Option<&str>) pattern as session_capacity/
//       pith_tool_tail_bytes above).
// Why:  LAW 5 — hardcoded values that belong in environment variables. The
//       "dead scaffolding" half of item 5's ruling was ruled out first: these
//       constants are read live every request (see the 2026-09-23 entry
//       above), so removal was never valid; env var was the only remaining
//       option.
// How:  decision_for_request's threshold comparison now calls the accessors
//       instead of the bare constants; existing tests keep asserting default
//       behavior against the renamed DEFAULT_* constants directly (still
//       exercises the real accessor path via gate_decision_for_body — this
//       is not env-isolation, just keeping fixture math legible), plus new
//       configured_kiss_warmup_turns/configured_kiss_force_full_every tests
//       mirroring configured_session_capacity_is_finitely_clamped.
// [2026-09-23] zone manager (kiss-pith-to-spec-20260923) — close the
//   daemon-absent test gap on the peninsula compose path (Executive Packet
//   090/068(1) readiness bar: tests green ahead of live activation)
// What: extracted peninsula_sock_path() out of daemon_provider_context() and
//       threaded the socket path as a parameter through apply_pith_peninsula()
//       and daemon_provider_context(). peninsula_sock_path() itself mirrors
//       cc_gateway_tract_path()'s shape (own env read, own default, called at
//       its one production site) rather than the file's separate
//       configured_*(Option<&str>) injection pattern -- both follow the same
//       env-source-of-truth principle (LAW 6, no new pattern), just via two
//       different existing shapes already in the file. Added two tests
//       exercising the exact condition observed
//       live on the running instance today (MINITID_PITH_PENINSULA=1,
//       daemon.sock absent): peninsula_on_with_daemon_absent_fails_open_byte_
//       identical (full apply_pith_peninsula path) and
//       daemon_provider_context_returns_none_when_socket_absent (socket layer
//       in isolation).
// Why:  requirements-trace-001.md's live-state snapshot documents this exact
//       passthrough condition as PITH-16's current status, but no test in this
//       file exercised peninsula_enabled=true at all — every rewrite_request_
//       body test used false. A behavior this central to the zone's build
//       order (PITH-16 is the org's declared next build item, Packet 090)
//       had no regression guard for its own documented current state.
// How:  Chose parameter injection over std::env::set_var in tests to avoid
//       mutating process-global state (the file's own configured_*() split
//       exists for the same reason); did not thread a sock parameter through
//       rewrite_request_body() itself since its only production caller already
//       resolves the real path via peninsula_sock_path() and a third test at
//       that level would only re-test a one-line delegation. cargo test:
//       57 passed, 0 failed (was 55).
// [2026-09-25] Z2 zone manager (Claude Opus 5.5, Claude Code) — Pith failure
//   envelope; peninsula-off passthrough removed (build item (a), chief-ruled)
// What: removed the MINITID_PITH_PENINSULA read and rewrite_request_body()'s
//       peninsula_enabled branch, so Pith runs on every /v1/messages request.
//       Every failure that used to return the original history now returns
//       the failure envelope: failure_envelope() builds the notice
//       "[Pith unavailable: <what> — <why>]", then the Quest rail (only if the
//       inbound request carried one), then the current instruction and current
//       tool episode. If that tail cannot be built, it sends the notice and the
//       exact current human text; with no human turn at all, the notice alone.
//       Covered failures: daemon errors (daemon_provider_context now returns
//       Result<String, String> naming the cause), unusable provider context,
//       failed composition, ambiguous Quest rails, missing session identity,
//       no genuine human turn, and a poisoned cadence lock (gate_for_body()
//       returns a GateRefusal naming which). current_episode_tail() is lifted
//       unchanged out of compose_provider_messages() so success and failure
//       keep the identical live tail. deposit_pith_failure() writes each
//       failure as one raw cc_gateway experience frame (LAW 7) on the gateway
//       tract, spawned off the response path like deposit_turn().
//       Two cases still forward the original bytes. (1) Claude's native
//       compaction request is a deliberate exemption, not a Pith failure: CC's
//       own summarization call carries full history by design, and enveloping
//       it would break compaction; no deposit. (2) A body that is not JSON or
//       has no messages array has nothing to envelope, so its bytes go
//       upstream unchanged (never a 4xx) and the failure is deposited raw.
// Why:  Pith PRD §12.1 failure envelope; Executive P153 north star ("zero from
//       session history replaying"); P170(4): a path that still resends
//       transcript has not met the spec. Chief rulings on build item (a):
//       remove the passthrough branch now, activate at the 068(1) live swap;
//       (i) compaction exempt byte-for-byte; (ii) identity/decision failures
//       are envelope failures; (iii) unparseable bodies forward + deposit raw.
// How:  rewrite_request_body() takes the socket path and returns a PithRewrite
//       {body, failure}; proxy() resolves peninsula_sock_path() and deposits
//       the failure. gate_decision_for_body() is kept as a #[cfg(test)] view of
//       gate_for_body(), so the existing cadence tests are unchanged. The tests
//       that asserted fail-open equality now assert the envelope exactly and
//       that no earlier turn survives. Retired: peninsula_off_passes_messages_
//       through_byte_identical, warmup_passes_through_untouched, and the unused
//       sample_messages() helper. Renamed: peninsula_on_with_daemon_absent_
//       fails_open_byte_identical → peninsula_daemon_absent_returns_failure_
//       envelope_without_history. New tests cover gate preconditions, bodies
//       that cannot be enveloped, the compaction exemption, notice bounding,
//       and a raw deposit round-trip on an injected tract path.
//       The live drop-in's Environment=MINITID_PITH_PENINSULA line becomes
//       dead config; removing it is a 068(1) swap step, not part of this change.
//       cargo test: 61 passed, 0 failed (was 57).
// [2026-09-25] Z2 zone manager (Claude Opus 5.5, Claude Code) — build item (a)
//   077 review notes 1-2 (Pith work)
// What: the Cadence behaviour comment now names an invalid-JSON body as the
//       third case forwarded unchanged. New test ambiguous_quest_rails_return_
//       failure_envelope_without_history drives apply_pith_peninsula's
//       ambiguous-Quest failure through rewrite_request_body. The unreachable
//       no-instruction label in apply_pith_peninsula now reads "gate decision".
// Why:  077 review of 951f360, notes 1-2; chief rulings on (a) and (A) on (b):
//       main must not carry an inaccurate comment about envelope semantics.
// How:  comment/label text changed in place; one test added. cargo test: 62
//       passed, 0 failed (was 61).
// [2026-09-25] Z2 zone manager (Claude Opus 5.5, Claude Code) — per-request
//   counts line for the live-swap measurement (Pith work)
// What: proxy writes one stderr (journald) line per /v1/messages request:
//       path class (pith / failure / compaction / unparsable), msgs_in,
//       msgs_out, bytes_in, bytes_out, notice, human_turns_out (and, since
//       the stripped= entry below, stripped). Counts only:
//       no message text, no headers, no session identity. The notice prefix
//       is now the named PITH_NOTICE_PREFIX (notice text unchanged) so the
//       counts line can recognise the notice it must not count as a human turn.
// Why:  Packet 173(4): "(i) done" is measured live from requests leaving
//       miniTID, evidence = counts per request, not content; chief ruling (A)
//       on the live-swap runbook (docs 1382add1 §5.1). This binary had no
//       per-request output, so the measurement had no source.
// How:  request_path_class() + request_counts_line() are pure and separate
//       from rewrite_request_body(), which still only rewrites (LAW 4). The
//       line is built and written in a spawned task, off the request path,
//       like the raw deposits. cargo test: 66 passed, 0 failed (was 62).
//       077 delta-look note 1: the failure-counts test also checks that the
//       failure's own what/why never reach the line.
// [2026-09-25] Z2 zone manager (Claude Opus 5.5, Claude Code) — surfaced
//   assemblies are stripped from the received provider context (Pith work)
// What: strip_rail_marked_assemblies() removes each `### Connected assembly [`
//       cache line whose text carries [NeuroGraph Surfaced Knowledge] (or,
//       per Packet 178 below, the exact Quest banner), whole,
//       plus any learned `## ` section that leaves empty; apply_provider_result
//       runs it before provider_context_is_usable. The marker in the
//       constitutional core or any other non-assembly text still declines
//       the context. count_marker == 1 on the composed output is unchanged.
// Why:  Packet 177 (Josh, re-scoping LE sweep 001 (vii)): substrate node text
//       echoes surfaced hook blocks (CC checkpoint: 2996 mid-string markers
//       in main.msgpack), so one surfaced line voided a whole turn's fresh
//       context. The fix lands in miniTID; Rust is the source of truth.
// How:  units split on the headings Pith renders (PITH_HOST_CONTRACT
//       "Model-facing Markdown"); kept units are byte-exact. cargo test: 71
//       passed, 0 failed (was 66).
//       Packet 178 (executive, applying 177(2)): the exact Quest banner gets
//       the same rule through the same function, renamed
//       strip_rail_marked_assemblies (PROVIDER_RAIL_MARKERS). Extraction side
//       only; nothing is stripped from the substrate (LAW 7).
//       077 notes 1-3: only the four contract `## ` headings open a section,
//       so heading-shaped raw node text stays inside its assembly; tests
//       cover raw newlines, relation/sources-only markers and both whys,
//       and the alert section fixture is bullets as Pith renders it.
//       cargo test: 73 passed, 0 failed.
// [2026-09-25] Z2 zone manager (Claude Opus 5.5, Claude Code) — stripped=
//   count on the per-request counts line (Pith work)
// What: the counts line ends with stripped=N, the number of learned
//       assemblies strip_rail_marked_assemblies removed from that request's
//       provider context, for either rail marker, in one field. It is also
//       reported when the strip leaves nothing usable and the request takes
//       the failure envelope. 0 on every path without a provider pass.
// Why:  Chief P177 ruling 7 + Packet 178: the measurement window must show
//       how often the strip fires; counts only, no content.
// How:  PithOutcome and PithRewrite carry the count; request_counts_line
//       takes it as an argument, so it is still a pure function and
//       rewrite_request_body still only rewrites (LAW 4). The changelog
//       What above now names the banner (077 turn-2 note 2). cargo test:
//       74 passed, 0 failed (was 73).
// -------------------
//
// Cadence behaviour:
//   This binary computes a per-session warmup/GOP decision on every request
//   (decision_for_request: turn_count vs kiss_warmup_turns(), since_full vs
//   kiss_force_full_every() — both env-overridable, LAW 5) but nothing
//   currently acts on the result — it is passed to apply_provider_result()
//   and discarded there. Separately, gate_for_body() decides whether a
//   request takes a gate decision at all (session identity + a genuine human
//   turn + the compaction exemption). Every /v1/messages request goes
//   through Pith, and only a success is rewritten (fresh daemon context).
//   Everything else forwards the original request bytes unchanged: any Pith
//   failure, including a gate refusal (deposited raw); a body that is not
//   valid JSON or has no message array (deposited raw); and Claude's native
//   compaction request (an exemption, no deposit). It never truncates message
//   content itself. Each /v1/messages request also
//   writes one counts-only line to stderr (see request_counts_line).
//
// Session identity: SHA-256 of metadata.user_id.session_id, optionally
// partitioned by a bounded x-claude-code-agent-id. Missing or malformed
// identity forwards the original bytes without touching shared cadence state.
//
// env vars:
//   MINITID_PORT      — listen port (default: 9090)
//   MINITID_UPSTREAM  — upstream base URL (default: https://api.anthropic.com)
//   MINITID_SESSION_CAPACITY — retained cadence sessions (default: 4096)
//   MINITID_PITH_TOOL_TAIL_BYTES — exact recent tool-tail target (default: 65536)
//
// Build:
//   cargo build --release --features minitid
//
// Wire up CC:
//   export ANTHROPIC_BASE_URL=http://127.0.0.1:9090
//   # Add to ~/.bashrc alongside LD_PRELOAD for membrane.
//
// ---- Changelog ----
// [2026-07-04/05] Claude Code (Sonnet 5 / Haiku 4.5) — CC Gateway Turn-Deposit (Tasks 5-7)
// What: Tee the response stream (relay live to the client + accumulate for parsing),
//       reconstruct the assistant's full text from SSE content_block_delta/text_delta
//       events, extract the genuine last user message before KISS mutates the body,
//       and deposit both sides of the turn as raw ExperienceEntry frames via the
//       ng_tract crate (write_experience/deposit_to_file) to CC_GATEWAY_TRACT_PATH.
// Why:  Claude Code's hook system never exposes CC's own generated response text to
//       any hook script -- only prompts and tool I/O. CC's own NeuroGraph instance
//       (a separate substrate from Syl's) never saw its own words. This closes that
//       gap the same way Anima closes it for Syl: sit in the transport path and
//       deposit raw, unclassified turn text (LAW 7), never a direct call into the
//       Python daemon that drains it (LAW 1) -- deposit/drain via tract file only.
// How:  Client-facing relay and accumulation/deposit run in two independently
//       spawned tokio tasks so neither blocking nor a panic in the deposit path can
//       reach the proxied response. CC_GATEWAY_TRACT_PATH (LAW 5) is read
//       independently here and by the Python drain side (cc_ng_organism.py), same
//       default on both. See docs/superpowers/specs/2026-07-04-cc-gateway-turn-deposit-design.md.
// [2026-10-23] Claude Code (Opus 5.5, laptop) — #1173: the user prompt is deposited ONCE per human turn
// What: proxy() deposited extract_last_user_message() on EVERY /v1/messages request, and the latest genuine human
//       prompt is the same on every tool round trip of an agentic turn, so one prompt landed ~N times in turns.tract
//       (93.9 % of its frames were copies, 5-70 s apart). Now UserDepositTracker decides per request:
//       (a) a request with session identity (session_key: session_id + x-claude-code-agent-id, so each subagent has
//           its own key) deposits the user text only when its human turn ADVANCES since the last user deposit for
//           that key -- the same human_turn_marker and the same advance rule decision_for_request uses for the KISS
//           gate (marker_advances), kept in a separate store so the gate's own state is untouched (LAW 4);
//       (b) a request without session identity (or Claude's own compaction request) deposits a text only when the
//           same text was not seen within MINITID_USER_DEPOSIT_RECENT_WINDOW_S (default 1800 s; a sliding window,
//           like the backlog collapse's 30-min episode rule).
//       The assistant text is still deposited on every request (each one is new text; empty ones were and are
//       skipped). The decision is CLAIMED at request time and held by a UserDepositGuard: every path that does not
//       write the deposit RELEASES it as the guard drops -- the upstream send fails, axum drops proxy()'s future because
//       the client went away (law review 2026-10-23 finding 1), or the accumulator task dies -- so a retried request
//       still deposits the prompt: nothing is lost (LAW 7). A release matches by claim id, so a same-turn request in
//       between (which only refreshes the count) cannot block it (finding 4).
//       One stderr line per /v1/messages request: `miniTID deposit: user=<deposited|skipped_same_turn|
//       skipped_recent|none> via=<session|recent|off|->`, plus `user=released via=no_deposit` (no text, no ids).
//       #1176: frames are appended by append_frame_locked (deposit_to_file's open-by-path + O_APPEND + flock(LOCK_EX),
//       plus a re-check that the path is still the locked inode, re-opening if not), because the CC drain now trims
//       the tract by renaming the remainder over it while holding that lock (NG cc_ng_organism._drain_trim_head_locked).
// Why:  #1173 (docs dev-log 2026-10-23_turn-duplication-1173, Josh's approval 2026-10-23 ~19:30). ~90 % of TID
//       extraction calls since 10-03 were duplicate work and the bind added parallel topology per copy.
// How:  MINITID_USER_DEPOSIT_ONCE (LAW 5, default on; "0" = the old every-request deposit, a no-rebuild rollback).
//       After a restart the in-memory marks are empty, so each live session deposits its current prompt once more
//       (harmless). Tests: test_user_deposit_*.
// [2026-10-24] Claude Code (Opus 5.5, laptop) — #1173 law review (2026-10-24): a failed user-frame append is no longer silent
// What: deposit_experience_entry / deposit_turn (now deposit_turn_at) return the write result instead of dropping it.
//       After the deposit task writes, settle_user_deposit looks at the USER frame's result: on Err it RELEASES the claim
//       (so the next request of the same human turn deposits the prompt, as the every-request deposit did by accident
//       before #1173) and logs one ERROR line ("<3>" = journald priority err) naming the session key (a digest, never
//       text) and the failure. A failed assistant frame (cannot be retried) is logged at ERROR too.
// Why:  LAW 7 / the silent-deposit-failure pattern: with once-per-turn, an I/O error or 64 inode changes in a row lost
//       the prompt for the whole turn with nothing logged (law review item 1 rec MEDIUM; Josh 2026-10-24 option A).
// How:  test_user_deposit_failed_append_releases_the_claim (unwritable path -> Err -> released -> the next round trip
//       deposits; a good path keeps the claim). The KISS gate (SessionStore, decision_for_request, rewrite) is untouched.
// [2026-10-25] Claude Code (Opus 5.5, laptop) — #1189: durable turn appends (fdatasync cadence + torn-tail repair)
// What: append_frame_locked now (a) writes the frame from one buffer (unchanged), (b) fdatasyncs at a bounded cadence:
//       every NG_TRACT_FSYNC_EVERY_FRAMES frames (default 64) or when NG_TRACT_FSYNC_INTERVAL_MS (default 1000) have
//       passed since the last sync, so at miniTID's turn rate nearly every frame is synced, (c) on the FIRST append to a
//       path in this process (a restart, e.g. after a crash) repairs a torn tail under the lock: bytes after the last
//       whole CRC-valid BTF frame are copied to <tract>.damaged (fsynced) and only then truncated. Never cuts valid
//       data; no cut when unsure (no valid frame in the last 4 MiB, a '{' JSONL tail, or a size change meanwhile).
// Why:  Josh 2026-10-24 "Do it, DudeMan" (Stage 1 lane A): tract writers never flushed, so OOM kills / host hangs left
//       zero-filled pages (Syl's condensate tracts: 162 / 248 regions). Same contract as ng-tract-rs tract_write.rs
//       (cc-laptop-tract-durable-20261025) and the ng_tract_bridge.py drain (#1189), same .damaged record format.
// How:  TractDurability (process-wide Mutex<HashMap<path, state>>); repair_torn_tail_locked; fdatasync via libc.
//       This duplicates ~80 lines of ng-tract-rs tract_write.rs because miniTID links the Condensate vendor ng_tract
//       crate, not ng-tract-rs; folding miniTID onto the ng-tract-rs rlib (#334 "one writer") is filed with #1189.
// -------------------

use axum::body::Body;
use axum::{extract::State, http::HeaderMap, response::Response, Router};
use reqwest::Client;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
// Blocking Unix-socket client to the CC daemon's read-only provider_context
// handler, run on the blocking pool so the async runtime is never stalled.
use std::env;
use std::io::{Read as _PenRead, Write as _PenWrite};
use std::net::SocketAddr;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

// ── KISS constants ───────────────────────────────────────────────────────
const DEFAULT_PORT: u16 = 9090;
const KISS_RECENT_WINDOW: usize = 10;
const DEFAULT_KISS_WARMUP_TURNS: u32 = 3;
const MIN_KISS_WARMUP_TURNS: u32 = 0;
const MAX_KISS_WARMUP_TURNS: u32 = 100;
const DEFAULT_KISS_FORCE_FULL_EVERY: u32 = 20;
const MIN_KISS_FORCE_FULL_EVERY: u32 = 1;
const MAX_KISS_FORCE_FULL_EVERY: u32 = 1_000;
const DEFAULT_SESSION_CAPACITY: usize = 4_096;
const MIN_SESSION_CAPACITY: usize = 16;
const MAX_SESSION_CAPACITY: usize = 65_536;

// Maximum request body buffered before forwarding (20 MB covers any realistic
// CC conversation; Anthropic will reject oversized bodies before we do).
const MAX_BODY: usize = 20 * 1_024 * 1_024;

// Hop-by-hop and body-invalidating headers stripped from the forwarded request.
// content-length is excluded because we rewrite the body (KISS changes byte count).
const DROP_REQ_HEADERS: &[&str] = &[
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "upgrade",
];

// ── Per-session KISS state ──────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GateDecision {
    FullPass,
    Compress,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct KissSession {
    turn_count: u32,
    since_full: u32,
    human_marker: [u8; 32],
    visible_human_count: usize,
    decision: GateDecision,
    last_access: u64,
}

struct SessionStore {
    entries: HashMap<String, KissSession>,
    access_clock: u64,
    capacity: usize,
}

impl SessionStore {
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            access_clock: 0,
            capacity: capacity.max(1),
        }
    }

    fn next_access(&mut self) -> u64 {
        self.access_clock = self.access_clock.saturating_add(1);
        self.access_clock
    }

    fn evict_lru_for_new_session(&mut self) {
        if self.entries.len() < self.capacity {
            return;
        }
        let victim = self
            .entries
            .iter()
            .min_by(|(key_a, a), (key_b, b)| {
                a.last_access
                    .cmp(&b.last_access)
                    .then_with(|| key_a.cmp(key_b))
            })
            .map(|(key, _)| key.clone());
        if let Some(key) = victim {
            self.entries.remove(&key);
        }
    }
}

// ── Shared app state ────────────────────────────────────────────────────────

struct AppState {
    // Fallback upstream when the config file is absent/unreadable.
    upstream_fallback: String,
    client: Client,
    sessions: Mutex<SessionStore>,
    // #1173: last user deposit per session key / recent text (separate from the KISS gate's store).
    user_deposits: Mutex<UserDepositTracker>,
}

// Read the live upstream URL from ~/.config/minitid/upstream, falling back to
// `fallback` when the file is absent.  Called per-request so `use-claude` /
// `use-openrouter` can switch destinations without restarting the service.
fn read_upstream(fallback: &str) -> String {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let path = format!("{}/.config/minitid/upstream", home);
    std::fs::read_to_string(&path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

fn session_capacity() -> usize {
    configured_session_capacity(env::var("MINITID_SESSION_CAPACITY").ok().as_deref())
}

fn configured_session_capacity(value: Option<&str>) -> usize {
    value
        .and_then(|value| value.parse::<usize>().ok())
        .map(|capacity| capacity.clamp(MIN_SESSION_CAPACITY, MAX_SESSION_CAPACITY))
        .unwrap_or(DEFAULT_SESSION_CAPACITY)
}

fn kiss_warmup_turns() -> u32 {
    configured_kiss_warmup_turns(env::var("MINITID_KISS_WARMUP_TURNS").ok().as_deref())
}

fn configured_kiss_warmup_turns(value: Option<&str>) -> u32 {
    value
        .and_then(|value| value.parse::<u32>().ok())
        .map(|turns| turns.clamp(MIN_KISS_WARMUP_TURNS, MAX_KISS_WARMUP_TURNS))
        .unwrap_or(DEFAULT_KISS_WARMUP_TURNS)
}

fn kiss_force_full_every() -> u32 {
    configured_kiss_force_full_every(env::var("MINITID_KISS_FORCE_FULL_EVERY").ok().as_deref())
}

fn configured_kiss_force_full_every(value: Option<&str>) -> u32 {
    value
        .and_then(|value| value.parse::<u32>().ok())
        .map(|turns| turns.clamp(MIN_KISS_FORCE_FULL_EVERY, MAX_KISS_FORCE_FULL_EVERY))
        .unwrap_or(DEFAULT_KISS_FORCE_FULL_EVERY)
}

fn pith_tool_tail_bytes() -> usize {
    configured_pith_tool_tail_bytes(env::var("MINITID_PITH_TOOL_TAIL_BYTES").ok().as_deref())
}

fn configured_pith_tool_tail_bytes(value: Option<&str>) -> usize {
    value
        .and_then(|value| value.parse::<usize>().ok())
        .map(|bytes| bytes.clamp(MIN_PITH_TOOL_TAIL_BYTES, MAX_PITH_TOOL_TAIL_BYTES))
        .unwrap_or(DEFAULT_PITH_TOOL_TAIL_BYTES)
}

// ── Helpers ─────────────────────────────────────────────────────────────────

const MAX_SESSION_ID_BYTES: usize = 512;
const MAX_AGENT_ID_BYTES: usize = 128;
const NEUROGRAPH_SURFACED_MARKER: &str = "[NeuroGraph Surfaced Knowledge]";
const MAX_PROVIDER_CONTEXT_CHARS: usize = 40_000;
const MAX_PROVIDER_RESPONSE_BYTES: usize = 256 * 1024;
const DEFAULT_PITH_TOOL_TAIL_BYTES: usize = 64 * 1024;
const MIN_PITH_TOOL_TAIL_BYTES: usize = 8 * 1024;
const MAX_PITH_TOOL_TAIL_BYTES: usize = 1024 * 1024;
const CLAUDE_COMPACTION_PROMPT_PREFIX: &str = "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.\n\n- Do NOT use Read, Bash, Grep, Glob, Edit, Write, or ANY other tool.\n- You already have all the context you need in the conversation above.\n- Tool calls will be REJECTED and will waste your only turn";
const CLAUDE_COMPACTED_PREAMBLE: &str = "This session is being continued from a previous conversation that ran out of context. The summary below covers the earlier portion of the conversation.\n\n";

fn digest_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Stable, opaque cadence key from Claude Code request identity. The full
/// user_id envelope is neither retained nor logged.
fn session_key(body: &Value, headers: &HeaderMap) -> Option<String> {
    let encoded = body.get("metadata")?.get("user_id")?.as_str()?;
    let metadata: Value = serde_json::from_str(encoded).ok()?;
    let session_id = metadata.get("session_id")?.as_str()?;
    if session_id.is_empty() || session_id.len() > MAX_SESSION_ID_BYTES {
        return None;
    }

    let mut key = digest_hex(session_id.as_bytes());
    if let Some(value) = headers.get("x-claude-code-agent-id") {
        let agent_id = value.to_str().ok()?;
        if agent_id.is_empty() || agent_id.len() > MAX_AGENT_ID_BYTES {
            return None;
        }
        key.push(':');
        key.push_str(&digest_hex(agent_id.as_bytes()));
    }
    Some(key)
}

fn has_exact_prefix(text: &str, prefix: &str) -> bool {
    text.as_bytes().get(..prefix.len()) == Some(prefix.as_bytes())
}

fn is_claude_compaction_request_text(text: &str) -> bool {
    let trimmed = text.trim_start();
    has_exact_prefix(trimmed, CLAUDE_COMPACTION_PROMPT_PREFIX)
}

fn is_claude_compacted_summary_text(text: &str) -> bool {
    let trimmed = text.trim_start();
    has_exact_prefix(trimmed, CLAUDE_COMPACTED_PREAMBLE)
}

fn message_has_text_matching(msg: &Value, predicate: impl Fn(&str) -> bool) -> bool {
    match &msg["content"] {
        Value::String(text) => predicate(text),
        Value::Array(blocks) => blocks.iter().any(|block| {
            block["type"].as_str() == Some("text")
                && block["text"].as_str().map(&predicate).unwrap_or(false)
        }),
        _ => false,
    }
}

fn is_compact_summary_message(msg: &Value) -> bool {
    msg["isCompactSummary"].as_bool() == Some(true)
        || message_has_text_matching(msg, is_claude_compacted_summary_text)
}

fn latest_user_role_is_compaction_request(messages: &[Value]) -> bool {
    messages
        .iter()
        .rfind(|msg| msg["role"].as_str() == Some("user"))
        .map(|msg| message_has_text_matching(msg, is_claude_compaction_request_text))
        .unwrap_or(false)
}

fn human_turn_marker(messages: &[Value]) -> Option<([u8; 32], usize)> {
    let mut count = 0;
    let mut latest = None;
    for msg in messages {
        if let Some(text) = genuine_user_text(msg) {
            count += 1;
            latest = Some(text);
        }
    }
    let latest = latest?;
    let mut digest = Sha256::new();
    digest.update(latest.as_bytes());
    Some((digest.finalize().into(), count))
}

/// The ONE human-turn advance rule (#1173 shares it with the KISS gate): a new
/// latest genuine human text, or the same text with more genuine human
/// messages visible (a genuine re-sent prompt). A shrinking count with the same
/// text (history compacted) is not an advance.
fn marker_advances(
    prev_marker: &[u8; 32],
    prev_count: usize,
    marker: &[u8; 32],
    count: usize,
) -> bool {
    marker != prev_marker || (count > prev_count && marker == prev_marker)
}

fn decision_for_request(
    session_key: String,
    messages: &[Value],
    sessions: &Mutex<SessionStore>,
) -> Option<GateDecision> {
    let (human_marker, visible_human_count) = human_turn_marker(messages)?;
    let mut store = sessions.lock().ok()?;
    let access = store.next_access();
    let Some(session) = store.entries.get_mut(&session_key) else {
        let decision = GateDecision::FullPass;
        store.evict_lru_for_new_session();
        store.entries.insert(
            session_key,
            KissSession {
                turn_count: 1,
                since_full: 0,
                human_marker,
                visible_human_count,
                decision,
                last_access: access,
            },
        );
        return Some(decision);
    };
    session.last_access = access;

    let advances = marker_advances(
        &session.human_marker,
        session.visible_human_count,
        &human_marker,
        visible_human_count,
    );
    session.visible_human_count = visible_human_count;
    if !advances {
        return Some(session.decision);
    }

    session.human_marker = human_marker;
    session.turn_count += 1;
    session.since_full += 1;
    let full =
        session.turn_count <= kiss_warmup_turns() || session.since_full >= kiss_force_full_every();
    if full {
        session.since_full = 0;
    }
    session.decision = if full {
        GateDecision::FullPass
    } else {
        GateDecision::Compress
    };
    Some(session.decision)
}

/// Why a request cannot take a gate decision. `Compaction` is the one
/// deliberate exemption; every other refusal is a Pith failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateRefusal {
    Compaction,
    NoMessages,
    NoSessionIdentity,
    NoHumanTurn,
    SessionLockPoisoned,
}

fn gate_for_body(
    body: &Value,
    headers: &HeaderMap,
    sessions: &Mutex<SessionStore>,
) -> Result<GateDecision, GateRefusal> {
    if headers.contains_key("x-cc-compaction-request") {
        return Err(GateRefusal::Compaction);
    }
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return Err(GateRefusal::NoMessages);
    };
    if latest_user_role_is_compaction_request(messages) {
        return Err(GateRefusal::Compaction);
    }
    let key = session_key(body, headers).ok_or(GateRefusal::NoSessionIdentity)?;
    if human_turn_marker(messages).is_none() {
        return Err(GateRefusal::NoHumanTurn);
    }
    // With a human marker present, decision_for_request is None only when
    // the cadence lock is poisoned.
    decision_for_request(key, messages, sessions).ok_or(GateRefusal::SessionLockPoisoned)
}

#[cfg(test)]
fn gate_decision_for_body(
    body: &Value,
    headers: &HeaderMap,
    sessions: &Mutex<SessionStore>,
) -> Option<GateDecision> {
    gate_for_body(body, headers, sessions).ok()
}

// ============================================================================
// Substrate peninsula — fresh provider context from CC's living NeuroGraph.
// Always on: there is no off switch.  Obsolete history is evicted on every
// request.  When Pith cannot build the fresh context, the original request
// bytes are forwarded unchanged (Exec P309(1) restore of pre-951f360
// pass-through; the failure envelope is superseded).
// ============================================================================

/// Read MINITID_PENINSULA_SOCK (LAW 5), falling back to the default daemon
/// socket path under $HOME. Mirrors cc_gateway_tract_path()'s shape: its own
/// env read, its own default, called directly at its one production use site
/// -- not the file's separate configured_*(Option<&str>) injection pattern,
/// just the same env-source-of-truth principle (LAW 6). Split out as its own
/// function so tests can inject an absent path directly instead of mutating
/// process-global env state.
fn peninsula_sock_path() -> String {
    std::env::var("MINITID_PENINSULA_SOCK").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/home/josh".into());
        format!("{}/.claude/plugins/neurograph/daemon.sock", home)
    })
}

/// Card 9: where and how long to ask the daemon.  A bare socket path converts
/// to the live limits (1.5 s per read, 2 s overall) -- unchanged since the
/// stack -- so a live request never waits longer on Pith.  Shadow mode, which
/// nothing waits on, uses shadow() with MINITID_PITH_SHADOW_TIMEOUT_MS.
#[derive(Clone, Debug)]
struct PithDaemon {
    sock: String,
    read: std::time::Duration,
    total: std::time::Duration,
    /// Shadow: on a timeout, still wait for the socket worker to end, so the
    /// single-flight slot covers the daemon-side waiter too (LE re-check N4).
    hold_worker: bool,
}

impl From<String> for PithDaemon {
    fn from(sock: String) -> Self {
        Self {
            sock,
            read: std::time::Duration::from_millis(1500),
            total: std::time::Duration::from_millis(2000),
            hold_worker: false,
        }
    }
}

impl PithDaemon {
    fn shadow(sock: String, total_ms: u64) -> Self {
        let total = std::time::Duration::from_millis(total_ms);
        Self { sock, read: total, total, hold_worker: true }
    }
}

const DEFAULT_PITH_SHADOW_TIMEOUT_MS: u64 = 15_000;

/// MINITID_PITH_SHADOW_TIMEOUT_MS (LAW 5): how long a background shadow Pith
/// call may wait for the daemon (whose own graph-lock wait is
/// CC_NG_PROVIDER_LOCK_WAIT_S, default 5 s).  Default 15 s, clamped 6-120 s: never
/// below the daemon's own wait, so a shadow call is not abandoned mid-wait (N4).
fn pith_shadow_timeout_ms() -> u64 {
    configured_pith_shadow_timeout_ms(env::var("MINITID_PITH_SHADOW_TIMEOUT_MS").ok().as_deref())
}

fn configured_pith_shadow_timeout_ms(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        // 6 s floor: tied by hand to the daemon's CC_NG_PROVIDER_LOCK_WAIT_S default (5 s) plus margin;
        // raise it if that variable is raised (LE final F5).
        .map(|v| v.clamp(6_000, 120_000))
        .unwrap_or(DEFAULT_PITH_SHADOW_TIMEOUT_MS)
}

const DEFAULT_PITH_SHADOW_MIN_INTERVAL_MS: u64 = 30_000;

/// MINITID_PITH_SHADOW_MIN_INTERVAL_MS (LAW 5): least time between the STARTS of
/// two shadow Pith passes; requests in between are recorded as shadow_skipped.
/// Caps how often shadow mode asks the daemon for its graph lock (LAW 8: Pith must
/// not pace the Tonic; #1201).  Default 30 s, clamped 0-3,600,000.  0 = no spacing:
/// UNSAFE while #1201 is open (Pith becomes a back-to-back waiter on the unfair
/// graph lock whenever chat is busy) -- Josh's call (LE final F3).
fn pith_shadow_min_interval_ms() -> u64 {
    configured_pith_shadow_min_interval_ms(env::var("MINITID_PITH_SHADOW_MIN_INTERVAL_MS").ok().as_deref())
}

fn configured_pith_shadow_min_interval_ms(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|v| v.min(3_600_000))
        .unwrap_or(DEFAULT_PITH_SHADOW_MIN_INTERVAL_MS)
}

/// Call the CC daemon's read-only `provider_context` handler.  The request
/// carries the current instruction as its cue and, since KISS step 5, the
/// conversation window as texts (what is in front of the model).  Accept only
/// the producer's closed fresh states.  First value: the context, or why not
/// (for the raw failure deposit).  Second: the daemon's `conversation` part,
/// kept whether or not the context was fresh.
async fn daemon_provider_context(
    current_instruction: String,
    window: Vec<Value>,
    daemon: impl Into<PithDaemon>,
) -> (Result<String, String>, Option<Value>) {
    type Answer = (Result<String, String>, Option<Value>);
    let PithDaemon { sock, read, total, hold_worker } = daemon.into();
    let mut worker = tokio::task::spawn_blocking(move || -> Result<Answer, String> {
        let mut stream = UnixStream::connect(&sock)
            .map_err(|e| format!("daemon socket unavailable: {e}"))?;
        let t = read;
        stream
            .set_read_timeout(Some(t))
            .map_err(|e| format!("daemon socket setup failed: {e}"))?;
        stream
            .set_write_timeout(Some(t))
            .map_err(|e| format!("daemon socket setup failed: {e}"))?;
        let req = provider_context_request(&current_instruction, &window);
        let mut line = serde_json::to_vec(&req)
            .map_err(|e| format!("provider_context request encode failed: {e}"))?;
        line.push(b'\n');
        stream
            .write_all(&line)
            .map_err(|e| format!("daemon write failed: {e}"))?;
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            let nread = stream
                .read(&mut chunk)
                .map_err(|e| format!("daemon read failed: {e}"))?;
            if nread == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..nread]);
            if buf.len() > MAX_PROVIDER_RESPONSE_BYTES {
                return Err(format!(
                    "daemon response exceeded {MAX_PROVIDER_RESPONSE_BYTES} bytes"
                ));
            }
            if buf.last() == Some(&b'\n') {
                break;
            }
        }
        if buf.last() != Some(&b'\n') {
            return Err("daemon closed without a complete response line".to_string());
        }
        let conversation = conversation_of(&buf);
        Ok((
            parse_provider_response(&buf).ok_or_else(|| not_fresh_reason(&buf)),
            conversation,
        ))
    });
    match tokio::time::timeout(total, &mut worker).await {
        Ok(Ok(Ok(answer))) => answer,
        Ok(Ok(Err(e))) => (Err(e), None),
        Ok(Err(e)) => (Err(format!("daemon worker failed: {e}")), None),
        Err(_) => {
            if hold_worker {
                let _ = worker.await; // shadow: the caller's slot covers the daemon-side wait too
            }
            (
                Err(format!("daemon did not answer within {} ms", total.as_millis())),
                None,
            )
        }
    }
}

/// Card 9: why a daemon answer was not a fresh context, naming the daemon's own
/// closed state and warnings (e.g. `state=unavailable warnings=graph_busy`, #1201)
/// so the review record and the raw failure deposit say what the daemon said.
fn not_fresh_reason(buf: &[u8]) -> String {
    let base = "daemon response was not a fresh provider_context envelope";
    let Ok(v) = serde_json::from_slice::<Value>(buf) else {
        return format!("{base} (unparsable)");
    };
    let state = v.get("state").and_then(Value::as_str).unwrap_or("?");
    let warnings = v
        .get("warnings")
        .and_then(Value::as_array)
        .map(|w| w.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(","))
        .unwrap_or_default();
    format!("{base}: state={state} warnings={warnings}")
}

fn provider_context_request(current_instruction: &str, window: &[Value]) -> Value {
    serde_json::json!({
        "event": "provider_context",
        "data": {
            "current_instruction": current_instruction,
            "window": window,
        }
    })
}

/// KISS step 5 (shadow): what is in front of the model, in order, as TEXTS.  A
/// human turn is `genuine_user_text` (the same cut the deposit makes) and, when
/// it has several genuine blocks, those blocks as `parts`; an assistant turn is
/// its text blocks joined with no separator, the way one response's text deltas
/// are joined for its deposit.  Tool traffic, injected harness context and
/// turns with no text are not in it.  The engine names each text; no id rule
/// lives here.
fn conversation_window(messages: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for msg in messages {
        match msg["role"].as_str() {
            Some("user") => {
                let Some(text) = genuine_user_text(msg) else {
                    continue;
                };
                let parts: Vec<&str> = match &msg["content"] {
                    Value::Array(blocks) => blocks
                        .iter()
                        .filter(|block| block["type"].as_str() == Some("text"))
                        .filter_map(|block| block["text"].as_str())
                        .filter(|t| is_genuine_human_text(t))
                        .collect(),
                    _ => Vec::new(),
                };
                let mut entry = serde_json::json!({"who": "human", "text": text});
                if parts.len() > 1 {
                    entry["parts"] = serde_json::json!(parts);
                }
                out.push(entry);
            }
            Some("assistant") => {
                let text = content_texts(&msg["content"]).concat();
                if text.is_empty() {
                    continue;
                }
                out.push(serde_json::json!({"who": "assistant", "text": text}));
            }
            _ => {}
        }
    }
    out
}

/// The review record's account of one window: per turn who it is from, its
/// length in characters and 8 hex of its sha256 (enough to see, offline, which
/// turns changed between two requests of a session) -- never the text again --
/// and the window's size as sent.
fn window_review(window: &[Value]) -> Value {
    let turns: Vec<Value> = window
        .iter()
        .map(|e| {
            let text = e["text"].as_str().unwrap_or("");
            let digest: String = Sha256::digest(text.as_bytes())
                .iter()
                .take(4)
                .map(|b| format!("{b:02x}"))
                .collect();
            serde_json::json!([
                if e["who"].as_str() == Some("assistant") { "a" } else { "h" },
                text.chars().count(),
                digest
            ])
        })
        .collect();
    serde_json::json!({
        "turns": turns,
        "bytes": serialized_messages_bytes(window),
    })
}

/// The daemon's `conversation` part of a provider_context answer, whatever the
/// answer's own state (it is computed first and without the mind's lock).
fn conversation_of(bytes: &[u8]) -> Option<Value> {
    let mut resp: Value = serde_json::from_slice(bytes).ok()?;
    let conv = resp.get_mut("conversation")?.take();
    conv.is_object().then_some(conv)
}

fn parse_provider_response(bytes: &[u8]) -> Option<String> {
    let resp: Value = serde_json::from_slice(bytes).ok()?;
    if resp.get("ok")?.as_bool()? != true {
        return None;
    }
    let state = resp.get("state")?.as_str()?;
    if resp.get("source")?.as_str()? != "cc_neurograph_topology" {
        return None;
    }
    resp.get("coherence")?.as_str()?;
    let anchors = resp.get("anchors")?.as_array()?;
    let warnings = resp.get("warnings")?.as_array()?;
    if !anchors.iter().all(Value::is_string) || !warnings.iter().all(Value::is_string) {
        return None;
    }
    let assemblies = resp.get("assemblies")?.as_u64()?;
    if !matches!((state, assemblies), ("ok", 1..) | ("empty", 0)) {
        return None;
    }
    let context = resp.get("context")?.as_str()?;
    let context_chars = context.chars().count();
    if context.trim().is_empty() || context_chars > MAX_PROVIDER_CONTEXT_CHARS {
        return None;
    }
    Some(context.to_string())
}

fn content_texts(content: &Value) -> Vec<&str> {
    match content {
        Value::String(text) => vec![text.as_str()],
        Value::Array(blocks) => blocks
            .iter()
            .filter(|block| block["type"].as_str() == Some("text"))
            .filter_map(|block| block["text"].as_str())
            .collect(),
        _ => Vec::new(),
    }
}

fn is_standalone_neurograph_surface_text(text: &str) -> bool {
    let trimmed = text.trim_start();
    if trimmed.starts_with(NEUROGRAPH_SURFACED_MARKER) {
        return true;
    }
    let Some(reminder) = trimmed.strip_prefix("<system-reminder>\n") else {
        return false;
    };
    let reminder = reminder.trim_start();
    let boundary = " hook additional context: ";
    let Some(split) = reminder.find(boundary) else {
        return false;
    };
    let event = &reminder[..split];
    if event.is_empty() || event.len() > 32 || !event.chars().all(|c| c.is_ascii_alphanumeric()) {
        return false;
    }
    reminder[split + boundary.len()..].starts_with(NEUROGRAPH_SURFACED_MARKER)
}

/// Remove only independently identifiable synthetic NG text blocks.  Every
/// neighboring human/tool/reminder block is cloned byte-for-byte.  If the
/// marker is embedded inside inseparable text, decline the rewrite.
fn strip_neurograph_surface(msg: &Value) -> Result<Option<Value>, ()> {
    if msg["role"].as_str() != Some("user") {
        return Ok(Some(msg.clone()));
    }
    match &msg["content"] {
        Value::String(text) => {
            if is_standalone_neurograph_surface_text(text) {
                Ok(None)
            } else if text.contains(NEUROGRAPH_SURFACED_MARKER) {
                Err(())
            } else {
                Ok(Some(msg.clone()))
            }
        }
        Value::Array(blocks) => {
            let mut kept = Vec::with_capacity(blocks.len());
            for block in blocks {
                if block["type"].as_str() == Some("text") {
                    if let Some(text) = block["text"].as_str() {
                        if is_standalone_neurograph_surface_text(text) {
                            continue;
                        }
                        if text.contains(NEUROGRAPH_SURFACED_MARKER) {
                            return Err(());
                        }
                    }
                }
                kept.push(block.clone());
            }
            if kept.is_empty() {
                Ok(None)
            } else if kept.len() == blocks.len() {
                Ok(Some(msg.clone()))
            } else {
                let mut cleaned = msg.clone();
                cleaned["content"] = Value::Array(kept);
                Ok(Some(cleaned))
            }
        }
        _ => Ok(Some(msg.clone())),
    }
}

fn count_marker(messages: &[Value], marker: &str) -> usize {
    messages
        .iter()
        .flat_map(|msg| content_texts(&msg["content"]))
        .map(|text| text.matches(marker).count())
        .sum()
}

fn tool_ids(msg: &Value, block_type: &str, id_field: &str) -> Vec<String> {
    match &msg["content"] {
        Value::Array(blocks) => blocks
            .iter()
            .filter(|block| block["type"].as_str() == Some(block_type))
            .filter_map(|block| block[id_field].as_str())
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn message_has_tool_traffic(msg: &Value) -> bool {
    match &msg["content"] {
        Value::Array(blocks) => blocks.iter().any(|block| {
            matches!(
                block["type"].as_str(),
                Some("tool_use") | Some("tool_result")
            )
        }),
        _ => false,
    }
}

fn suffix_has_complete_tool_pairs(episode: &[Value], start: usize) -> bool {
    for (offset, msg) in episode[start..].iter().enumerate() {
        let result_pos = start + offset;
        for result_id in tool_ids(msg, "tool_result", "tool_use_id") {
            if !episode[start..result_pos].iter().any(|candidate| {
                tool_ids(candidate, "tool_use", "id")
                    .iter()
                    .any(|use_id| use_id == &result_id)
            }) {
                return false;
            }
        }
    }
    true
}

fn serialized_messages_bytes(messages: &[Value]) -> usize {
    messages
        .iter()
        .map(|msg| {
            serde_json::to_vec(msg)
                .map(|bytes| bytes.len())
                .unwrap_or(MAX_BODY)
        })
        .sum()
}

/// Keep the exact current human turn plus a small, pair-aware recent suffix.
/// Resolved old pairs fall away together.  A retained result pulls its matching
/// use into the suffix, while every still-unresolved use remains visible.
fn bounded_current_episode(cleaned: &[Value], tool_tail_bytes: usize) -> Option<Vec<Value>> {
    let current = cleaned.first()?.clone();
    let episode = &cleaned[1..];
    if episode.is_empty() {
        return Some(vec![current]);
    }
    let mut start = episode.len().saturating_sub(KISS_RECENT_WINDOW);

    // An unresolved tool call is unfinished business even if it is older than
    // the ordinary recent suffix.
    let mut unresolved_positions = Vec::new();
    for (use_pos, msg) in episode.iter().enumerate() {
        for use_id in tool_ids(msg, "tool_use", "id") {
            let resolved = episode[use_pos + 1..].iter().any(|later| {
                tool_ids(later, "tool_result", "tool_use_id")
                    .iter()
                    .any(|result_id| result_id == &use_id)
            });
            if !resolved {
                unresolved_positions.push(use_pos);
                start = start.min(use_pos);
            }
        }
    }

    // Never retain a result without the assistant message that issued it.
    loop {
        let mut adjusted = start;
        for (offset, msg) in episode[start..].iter().enumerate() {
            let result_pos = start + offset;
            for result_id in tool_ids(msg, "tool_result", "tool_use_id") {
                let use_pos = episode[..result_pos].iter().rposition(|candidate| {
                    tool_ids(candidate, "tool_use", "id")
                        .iter()
                        .any(|use_id| use_id == &result_id)
                })?;
                adjusted = adjusted.min(use_pos);
            }
        }
        if adjusted == start {
            break;
        }
        start = adjusted;
    }

    // A configured byte envelope prevents ten enormous tool messages from becoming
    // another context window.  Admission stays whole-message and pair-aware.
    // The newest indivisible pair (or unresolved call) is the semantic floor:
    // it remains exact even if that one unit alone exceeds this target.
    if serialized_messages_bytes(&episode[start..]) > tool_tail_bytes {
        let safe_candidates: Vec<usize> = (start + 1..episode.len())
            .filter(|candidate| {
                !unresolved_positions.iter().any(|pos| pos < candidate)
                    && suffix_has_complete_tool_pairs(episode, *candidate)
            })
            .collect();
        if let Some(candidate) = safe_candidates
            .iter()
            .copied()
            .find(|candidate| serialized_messages_bytes(&episode[*candidate..]) <= tool_tail_bytes)
            .or_else(|| safe_candidates.last().copied())
        {
            start = candidate;
        }
    }

    let mut out = Vec::with_capacity(1 + episode.len() - start);
    out.push(current);
    out.extend_from_slice(&episode[start..]);
    Some(out)
}

/// The live request tail Pith keeps on the success path: the latest genuine
/// human message plus a bounded, pair-complete current tool episode.
/// isMeta/compact-summary clutter is dropped and NG surfaces are stripped.
/// None when any of those boundary checks fails.
fn current_episode_tail(messages: &[Value]) -> Option<Vec<Value>> {
    let current = last_genuine_user_message_index(messages)?;
    let mut cleaned_messages = Vec::new();
    for msg in &messages[current..] {
        if msg["isMeta"].as_bool() == Some(true) || is_compact_summary_message(msg) {
            if message_has_tool_traffic(msg) {
                return None;
            }
            continue;
        }
        if let Some(cleaned) = strip_neurograph_surface(msg).ok()? {
            cleaned_messages.push(cleaned);
        }
    }
    bounded_current_episode(&cleaned_messages, pith_tool_tail_bytes())
}

fn provider_context_is_usable(provider_context: &str) -> bool {
    !(provider_context.trim().is_empty()
        || provider_context.chars().count() > MAX_PROVIDER_CONTEXT_CHARS
        || provider_context.contains(NEUROGRAPH_SURFACED_MARKER))
}

const PITH_ASSEMBLY_HEADING: &str = "### Connected assembly [";
/// The `## ` sections Pith renders (PITH_HOST_CONTRACT "Model-facing Markdown").
const PITH_SECTION_HEADINGS: [&str; 4] = [
    "## Who I Am",
    "## Learned Situation",
    "## Learned Corrections and Failures",
    "## Uncertainty and Conflicts",
];
/// Live rail text a learned assembly can echo from substrate node text.
const PROVIDER_RAIL_MARKERS: [&str; 1] = [NEUROGRAPH_SURFACED_MARKER];

/// Remove every learned assembly whose text carries a live rail marker (the
/// surfaced marker, Packet 177) from the provider context miniTID received, instead of voiding the whole
/// context.  Units follow the headings Pith renders (PITH_HOST_CONTRACT
/// "Model-facing Markdown"): the four `## ` sections and `### Connected
/// assembly [` cache lines.  Node text is raw and may carry newlines, so any
/// other heading-shaped line is continuation text of the unit it sits in;
/// only node text that reproduces one of those exact headings could split an
/// assembly.  A marked assembly goes whole, never a partial line, and a
/// learned section it leaves empty disappears.  The marker anywhere else --
/// the constitutional core, a section's own text, text before any heading --
/// is inseparable, so the context is declined.  Returns the kept context and
/// how many assemblies were removed.
fn strip_rail_marked_assemblies(provider_context: &str) -> Option<(String, usize)> {
    let has_rail = |text: &str| PROVIDER_RAIL_MARKERS.iter().any(|marker| text.contains(marker));
    if !has_rail(provider_context) {
        return Some((provider_context.to_string(), 0));
    }
    let mut units: Vec<String> = Vec::new();
    for line in provider_context.split_inclusive('\n') {
        let heading = line.trim_end_matches(['\n', '\r']);
        if units.is_empty()
            || PITH_SECTION_HEADINGS.contains(&heading)
            || line.starts_with(PITH_ASSEMBLY_HEADING)
        {
            units.push(String::new());
        }
        units.last_mut()?.push_str(line);
    }

    // (unit, kept); a section's kept flag is settled once its assemblies are.
    let mut kept: Vec<(&str, bool)> = Vec::with_capacity(units.len());
    let mut section: Option<usize> = None;
    let mut section_removed = false;
    let mut section_survivors = false;
    let mut removed = 0;
    let settle = |kept: &mut Vec<(&str, bool)>,
                  section: Option<usize>,
                  removed_any: bool,
                  survivors: bool| {
        if let Some(at) = section {
            let (text, _) = kept[at];
            let body_blank = text
                .split_once('\n')
                .map_or(true, |(_, body)| body.trim().is_empty());
            if removed_any && !survivors && body_blank {
                kept[at].1 = false;
            }
        }
    };
    for unit in &units {
        let marked = has_rail(unit);
        if unit.starts_with(PITH_ASSEMBLY_HEADING) {
            if marked {
                removed += 1;
                section_removed = true;
            } else {
                section_survivors = true;
            }
            kept.push((unit, !marked));
        } else if marked {
            return None;
        } else {
            settle(&mut kept, section, section_removed, section_survivors);
            section = PITH_SECTION_HEADINGS
                .iter()
                .any(|heading| unit.starts_with(heading))
                .then_some(kept.len());
            section_removed = false;
            section_survivors = false;
            kept.push((unit, true));
        }
    }
    settle(&mut kept, section, section_removed, section_survivors);

    let out: String = kept
        .iter()
        .filter(|(_, keep)| *keep)
        .map(|(unit, _)| *unit)
        .collect();
    Some((out.trim_end().to_string(), removed))
}

/// Compose a bounded L1 only from the fresh topology response and the live
/// request tail. Retained messages stay exact unless an independently
/// identified NG text block is removed; every neighboring block stays exact.
fn compose_provider_messages(messages: &[Value], provider_context: &str) -> Option<Vec<Value>> {
    if !provider_context_is_usable(provider_context) {
        return None;
    }
    let tail = current_episode_tail(messages)?;
    let mut out = vec![serde_json::json!({
        "role": "user",
        "content": format!("{NEUROGRAPH_SURFACED_MARKER}\n\n{provider_context}"),
    })];
    out.extend(tail);
    if count_marker(&out, NEUROGRAPH_SURFACED_MARKER) != 1 {
        return None;
    }
    Some(out)
}

/// What Pith could not do for this request and why, carried for the raw
/// gateway-tract deposit and the per-request counts line.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PithFailure {
    what: &'static str,
    why: String,
}

impl PithFailure {
    fn new(what: &'static str, why: impl Into<String>) -> Self {
        Self {
            what,
            why: why.into(),
        }
    }

    /// Raw failure text for the substrate (LAW 7): no category, severity,
    /// or tag.
    fn deposit_text(&self) -> String {
        format!("miniTID Pith peninsula failed: {}: {}", self.what, self.why)
    }
}

impl GateRefusal {
    /// The Pith failure a refusal stands for.  None for the compaction
    /// exemption, which is not a failure.
    fn pith_failure(self) -> Option<PithFailure> {
        let (what, why) = match self {
            GateRefusal::Compaction => return None,
            GateRefusal::NoMessages => ("request body", "no messages array"),
            GateRefusal::NoSessionIdentity => (
                "session identity",
                "no usable metadata.user_id session_id or x-claude-code-agent-id",
            ),
            GateRefusal::NoHumanTurn => ("gate decision", "request carries no genuine human turn"),
            GateRefusal::SessionLockPoisoned => ("gate decision", "session cadence lock poisoned"),
        };
        Some(PithFailure::new(what, why))
    }
}

/// The provider-bound result of one Pith pass.  On a failure `messages` is the
/// original inbound array unchanged and `failure` names why; the caller
/// forwards the original bytes rather than this array.  `stripped` counts the
/// learned assemblies removed from the received provider context for a live
/// rail marker, whether or not the pass then succeeded.
#[derive(Debug, PartialEq)]
struct PithOutcome {
    messages: Vec<Value>,
    failure: Option<PithFailure>,
    stripped: usize,
    /// KISS step 5 (shadow): the window sent and what the daemon said of it,
    /// for the review record only.  None when no daemon call was made.
    window: Option<Value>,
}

/// A Pith failure forwards the original inbound messages unchanged (LAW 3
/// restore of pre-951f360 behavior; the failure envelope is superseded).
fn pith_failure_outcome(
    messages: &[Value],
    failure: PithFailure,
) -> PithOutcome {
    PithOutcome {
        messages: messages.to_vec(),
        failure: Some(failure),
        stripped: 0,
        window: None,
    }
}

/// Build fresh context on every provider request.  Warmup and GOP cadence
/// never restore raw history on success; on failure the original request bytes
/// are forwarded unchanged (the pre-951f360 pass-through, restored by Exec
/// Packet 309(1)).
async fn apply_pith_peninsula(
    messages: &[Value],
    decision: GateDecision,
    sock: PithDaemon,
) -> PithOutcome {
    let Some(current_instruction) = messages.iter().rev().find_map(genuine_user_text) else {
        return pith_failure_outcome(
            messages,
            PithFailure::new("gate decision", "request carries no genuine human turn"),
        );
    };
    let window = conversation_window(messages);
    let mut review = window_review(&window);
    let asked = std::time::Instant::now();
    let (context, conversation) = daemon_provider_context(current_instruction, window, sock).await;
    review["daemon_ms"] = serde_json::json!(asked.elapsed().as_millis() as u64);
    review["conversation"] = conversation.unwrap_or(Value::Null);
    let outcome = match context {
        Ok(context) => apply_provider_result(messages, decision, Some(&context)),
        Err(why) => pith_failure_outcome(
            messages,
            PithFailure::new("daemon provider_context", why),
        ),
    };
    PithOutcome {
        window: Some(review),
        ..outcome
    }
}

fn apply_provider_result(
    messages: &[Value],
    _decision: GateDecision,
    provider_context: Option<&str>,
) -> PithOutcome {
    let Some(context) = provider_context else {
        return pith_failure_outcome(
            messages,
            PithFailure::new("daemon provider_context", "no provider context returned"),
        );
    };
    let Some((context, stripped)) = strip_rail_marked_assemblies(context) else {
        return pith_failure_outcome(
            messages,
            PithFailure::new(
                "provider context",
                "live rail marker outside a learned assembly",
            ),
        );
    };
    if !provider_context_is_usable(&context) {
        return PithOutcome {
            stripped,
            ..pith_failure_outcome(
                messages,
                PithFailure::new(
                    "provider context",
                    "empty, oversized, or carrying a live rail marker",
                ),
            )
        };
    }
    match compose_provider_messages(messages, &context) {
        Some(out) => PithOutcome {
            messages: out,
            failure: None,
            stripped,
            window: None,
        },
        None => PithOutcome {
            stripped,
            ..pith_failure_outcome(
                messages,
                PithFailure::new("composition", "live tail or rail verification failed"),
            )
        },
    }
}

/// Extract the genuine user message from the original request bytes before any
/// peninsula rewrite, and deposit from those original bytes. Later user-role
/// entries may be tool results or injected harness context, so this uses the
/// same genuine-user predicate as current-turn compression protection.
/// Harness-injected content delivered as a plain `type: "text"` block inside a
/// synthetic user-role turn -- background Task-tool completions, system
/// reminders, and local-command output all arrive this way, not as a
/// `tool_result` block, so the type check alone can't tell them apart from a
/// genuine human message. Confirmed via `laptop_export.jsonl`: ~29% of one
/// exported substrate were raw `<task-notification>...</task-notification>`
/// deliveries deposited verbatim as "user" experience.
fn is_synthetic_harness_text(text: &str) -> bool {
    const MARKERS: &[&str] = &[
        NEUROGRAPH_SURFACED_MARKER,
        "<task-notification>",
        "<system-reminder>",
        "<local-command-stdout>",
        "<local-command-caveat>",
    ];
    let trimmed = text.trim_start();
    MARKERS.iter().any(|m| trimmed.starts_with(m))
}

/// Claude Code represents tool results and injected harness context as
/// user-role messages too. Return only genuine human text blocks so raw
/// last-user deposit, turn cadence, and current-instruction protection all use
/// one semantic boundary. A mixed array keeps every human block and excludes
/// independently injected context blocks.
/// One text block is a human's own words: not empty, not injected harness
/// context, not Claude's compaction request or summary.  The one statement of
/// that rule (law review #20561): `genuine_user_text` and the conversation
/// window's `parts` both ask here.
fn is_genuine_human_text(text: &str) -> bool {
    !text.trim().is_empty()
        && !is_synthetic_harness_text(text)
        && !is_claude_compaction_request_text(text)
        && !is_claude_compacted_summary_text(text)
}

fn genuine_user_text(msg: &Value) -> Option<String> {
    if msg["role"].as_str() != Some("user")
        || msg["isMeta"].as_bool() == Some(true)
        || is_compact_summary_message(msg)
    {
        return None;
    }
    let is_genuine = is_genuine_human_text;
    let text = match &msg["content"] {
        Value::String(text) if is_genuine(text) => text.clone(),
        Value::Array(blocks) => {
            // A tool-result delivery may carry neighboring text blocks from
            // the harness. The whole user-role turn remains tool traffic.
            if blocks
                .iter()
                .any(|block| block["type"].as_str() == Some("tool_result"))
            {
                return None;
            }
            blocks
                .iter()
                .filter(|block| block["type"].as_str() == Some("text"))
                .filter_map(|block| block["text"].as_str())
                .filter(|text| is_genuine(text))
                .collect::<Vec<_>>()
                .join("\n")
        }
        _ => return None,
    };
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn is_genuine_user_message(msg: &Value) -> bool {
    genuine_user_text(msg).is_some()
}

fn last_genuine_user_message_index(messages: &[Value]) -> Option<usize> {
    messages.iter().rposition(is_genuine_user_message)
}

fn extract_last_user_message(body_bytes: &[u8]) -> Option<String> {
    let body: Value = serde_json::from_slice(body_bytes).ok()?;
    last_user_message_of(&body)
}

/// extract_last_user_message on an already-parsed body (#1173: proxy() parses once).
fn last_user_message_of(body: &Value) -> Option<String> {
    let messages = body["messages"].as_array()?;
    messages.iter().rev().find_map(genuine_user_text)
}

/// CC_GATEWAY_TRACT_PATH (LAW 5) -- read independently here and by the
/// Python daemon's drain_ingest_tract(); same default on both sides so
/// they resolve to the same file even if the env var is never set.
fn cc_gateway_tract_path() -> String {
    std::env::var("CC_GATEWAY_TRACT_PATH").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
        format!("{home}/.claude/plugins/neurograph/tracts/cc_gateway/turns.tract")
    })
}

/// Deposits lost since start, one counter per path-class (#714, under
/// #560's ruling: counted and named, no per-occurrence alarm, no abort, no
/// reroute).  Every counts line reports both cumulative totals; see
/// request_counts_line for when a loss is named.
static FAILURE_DEPOSITS_LOST: AtomicU64 = AtomicU64::new(0);
static TURN_DEPOSITS_LOST: AtomicU64 = AtomicU64::new(0);

/// Count one deposit that could not be written.  The error is dropped only
/// after it has been counted; the proxied response is never affected.
fn count_lost_deposit(result: std::io::Result<()>, lost: &AtomicU64) {
    if result.is_err() {
        lost.fetch_add(1, Ordering::Relaxed);
    }
}

/// Card 9 merge (2026-10-29): user prompts whose deposit was DEFERRED, counted on
/// `released=`: the request ended before its deposit (send failed, client gone,
/// accumulator died) or the user frame failed to write, and the turn's next
/// request writes it -- a #1173 claim undone, or no claim to undo (tracker off,
/// or its lock poisoned: requests then deposit untracked).  Settled later as a
/// LOST turn on turn_deposits_lost, each with an ERROR line: the session's next
/// claim is a new turn (UserDepositTracker::deferred), or the deferred list
/// overflowed (presumed lost).  A release blocked by a newer claim is lost at
/// once.  Never settled, so they stay counted only here: requests without
/// session identity, and untracked ones (tracker off or its lock poisoned) --
/// such a prompt is really lost if its turn sends no further request.
static USER_CLAIMS_RELEASED: AtomicU64 = AtomicU64::new(0);

/// #433 review records that could not be written (counted and named, #560).
static REVIEW_RECORDS_LOST: AtomicU64 = AtomicU64::new(0);

/// Card 9: MINITID_PITH_ZERO_REPLAY (LAW 5).  "1" forwards Pith's composed
/// request (zero history replay, the live swap).  Anything else -- unset by
/// default -- forwards the ORIGINAL request byte-for-byte while Pith still
/// runs on every request, so the counts line and the review records show
/// what it would have sent.
fn pith_zero_replay() -> bool {
    configured_pith_zero_replay(env::var("MINITID_PITH_ZERO_REPLAY").ok().as_deref())
}

fn configured_pith_zero_replay(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

/// #433 (Josh 2026-10-29: "Yes to keeping the output for review. We'll keep it
/// until we decide we don't need it anymore, and delete it. We want to see what
/// it's trying to output, good, bad, and indifferent."): MINITID_PITH_REVIEW_DIR
/// (LAW 5).  Unset or blank = no records.  Set = one JSON line per /v1/messages
/// request in <dir>/pith-review-YYYYMMDD.jsonl (UTC day): every outcome, raw.
/// Local only: dir 0700, files 0600; nothing here sends a record anywhere.
fn pith_review_dir() -> Option<String> {
    configured_pith_review_dir(env::var("MINITID_PITH_REVIEW_DIR").ok().as_deref())
}

fn configured_pith_review_dir(value: Option<&str>) -> Option<String> {
    value.map(str::trim).filter(|v| !v.is_empty()).map(str::to_string)
}

/// UTC civil date (YYYYMMDD) for a Unix time, without a date crate
/// (days-from-civil inverse, Howard Hinnant's algorithm).
fn utc_yyyymmdd(unix_secs: u64) -> String {
    let z = (unix_secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}{m:02}{d:02}")
}

/// The record for one request: what Pith composed (the outgoing `messages`,
/// verbatim) or why it failed, never the incoming history.
fn review_record(
    ts: f64,
    zero_replay: bool,
    path: &str,
    stripped: usize,
    session: Option<&str>,
    msgs_in: usize,
    composed: Option<&[u8]>,
    failure: Option<&PithFailure>,
    window: Option<&Value>,
) -> Value {
    let composed_messages = composed
        .and_then(|bytes| serde_json::from_slice::<Value>(bytes).ok())
        .map(|mut body| body["messages"].take());
    serde_json::json!({
        "ts": ts,
        "mode": if zero_replay { "live" } else { "shadow" },
        "path": path,
        "stripped": stripped,
        "session_sha256": session.map(|k| {
            Sha256::digest(k.as_bytes()).iter().map(|b| format!("{b:02x}")).collect::<String>()
        }),
        "msgs_in": msgs_in,
        "failure": failure.map(|f| serde_json::json!({"what": f.what, "why": f.why})),
        "composed_messages": composed_messages,
        "window": window,
    })
}

/// #717 path 1 (Card 9 merge): await the response accumulator.  A panicked or
/// cancelled accumulator leaves no answer to deposit; on a /v1/messages request
/// that answer is one lost turn, counted on `lost`.  Other requests carry none.
async fn await_accumulator(
    task: tokio::task::JoinHandle<Vec<u8>>,
    is_messages: bool,
    lost: &AtomicU64,
) -> Option<Vec<u8>> {
    match task.await {
        Ok(bytes) => Some(bytes),
        Err(_) => {
            if is_messages {
                lost.fetch_add(1, Ordering::Relaxed);
            }
            None
        }
    }
}

/// Card 9: the bytes proxy() forwards.  Pith's composed request only when the
/// zero-replay switch is on AND Pith composed one; otherwise the original
/// inbound bytes, byte-for-byte (shadow mode, and every Pith failure).
fn select_forwarded(
    composed: Option<&axum::body::Bytes>,
    original: axum::body::Bytes,
    zero_replay: bool,
) -> axum::body::Bytes {
    match composed {
        Some(c) if zero_replay => c.clone(),
        _ => original,
    }
}

/// Append one record (one line) under a process-wide lock so concurrent
/// requests never interleave.  `Err` is counted by the caller.
fn write_review_record(dir: &str, unix_secs: u64, record: &Value) -> std::io::Result<()> {
    use std::io::Write as _;
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
    static LOCK: Mutex<()> = Mutex::new(());
    let mut line = serde_json::to_vec(record).map_err(std::io::Error::other)?;
    line.push(b'\n');
    let _held = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    use std::os::unix::fs::PermissionsExt;
    std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    // mode() applies only on creation: enforce it on a pre-existing dir/file too (LE finding 6).
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    let path = format!("{dir}/pith-review-{}.jsonl", utc_yyyymmdd(unix_secs));
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .mode(0o600)
        .open(&path)?;
    file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    file.write_all(&line)
}

fn deposit_experience_entry(path: &str, source: &str, content: String) -> std::io::Result<()> {
    if content.trim().is_empty() {
        return Ok(());
    }
    let entry = ng_tract::ExperienceEntry {
        timestamp: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0),
        source: source.to_string(),
        content_type: "text".to_string(),
        content: content.into_bytes(),
    };
    let bytes = ng_tract::write::write_experience(&entry);
    append_frame_locked(path, &bytes)
}

/// #1176 (2026-10-23): append one frame the way ng_tract's deposit_to_file does (open by path with O_APPEND,
/// flock(LOCK_EX), write all, unlock) PLUS one check after the lock is held: the path must still be the inode we
/// locked. The CC drain trims the tract's head by renaming the remainder over the tract while it holds this same lock;
/// a writer that opened the old inode and waited on the lock would otherwise append to the replaced file and the frame
/// would be lost. On a mismatch: unlock, close, re-open the path. Not a vendored file: miniTID's own write path.
fn append_frame_locked(path: &str, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use std::os::unix::io::AsRawFd;
    for _ in 0..64 {
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .mode(0o664)
            .open(path)?;
        let fd = f.as_raw_fd();
        if unsafe { libc::flock(fd, libc::LOCK_EX) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let same = match (f.metadata(), std::fs::metadata(path)) {
            (Ok(a), Ok(b)) => a.ino() == b.ino() && a.dev() == b.dev(),
            _ => false,
        };
        if !same {
            unsafe { libc::flock(fd, libc::LOCK_UN) };
            continue;
        }
        // #1189: the first append to this path in this process repairs a torn tail (under the lock).
        if tract_durability().first_append(path) {
            if let Err(e) = repair_torn_tail_locked(&mut f, path) {
                eprintln!("<4>miniTID: torn-tail check of {path} failed (nothing truncated): {e}");
            }
        }
        let result = f.write_all(data).and_then(|_| {
            if tract_durability().sync_due(path) {
                f.sync_data()
            } else {
                Ok(())
            }
        });
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        return result;
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::Other,
        "tract path kept changing under the lock",
    ))
}

/// #1189: per-path fdatasync cadence + "checked once" state (process-wide).
struct TractDurability {
    every: u64,
    interval: Option<std::time::Duration>,
    paths: Mutex<HashMap<String, (u64, std::time::Instant, bool)>>, // pending, last_sync, checked
}

fn tract_durability() -> &'static TractDurability {
    static D: std::sync::OnceLock<TractDurability> = std::sync::OnceLock::new();
    D.get_or_init(|| {
        let num = |name: &str, default: u64| -> u64 {
            env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        let ms = num("NG_TRACT_FSYNC_INTERVAL_MS", 1000);
        TractDurability {
            every: num("NG_TRACT_FSYNC_EVERY_FRAMES", 64),
            interval: if ms == 0 { None } else { Some(std::time::Duration::from_millis(ms)) },
            paths: Mutex::new(HashMap::new()),
        }
    })
}

impl TractDurability {
    fn first_append(&self, path: &str) -> bool {
        let mut m = self.paths.lock().unwrap_or_else(|p| p.into_inner());
        let e = m.entry(path.to_string()).or_insert((0, std::time::Instant::now(), false));
        let first = !e.2;
        e.2 = true;
        first
    }

    fn sync_due(&self, path: &str) -> bool {
        let mut m = self.paths.lock().unwrap_or_else(|p| p.into_inner());
        let e = m.entry(path.to_string()).or_insert((0, std::time::Instant::now(), true));
        e.0 += 1;
        let due = (self.every > 0 && e.0 >= self.every)
            || self.interval.map_or(false, |iv| e.1.elapsed() >= iv);
        if due {
            e.0 = 0;
            e.1 = std::time::Instant::now();
        }
        due
    }
}

/// A whole CRC-valid BTF frame at buf[i..] (magic "BT", version 1, type 1..3, LE length, payload CRC32): its length.
fn btf_valid_frame_at(buf: &[u8], i: usize, max_frame: usize) -> Option<usize> {
    let h = buf.get(i..i + 24)?;
    if h[0] != 0x42 || h[1] != 0x54 || h[2] != 1 || !(1..=3).contains(&h[3]) {
        return None;
    }
    let total = u32::from_le_bytes([h[4], h[5], h[6], h[7]]) as usize;
    if total < 24 || total > max_frame || i + total > buf.len() {
        return None;
    }
    let crc = u32::from_le_bytes([h[16], h[17], h[18], h[19]]);
    (crc32fast::hash(&buf[i + 24..i + total]) == crc).then_some(total)
}

/// Under the caller's flock: cut a torn tail (bytes after the last whole valid frame), keeping it in <path>.damaged.
fn repair_torn_tail_locked(f: &mut std::fs::File, path: &str) -> std::io::Result<Option<(u64, u64)>> {
    use std::io::{Read as _, Seek as _, Write as _};
    let max_frame = env::var("NG_TRACT_DRAIN_CHUNK_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 24)
        .unwrap_or(64 * 1024 * 1024);
    let size = f.metadata()?.len();
    if size == 0 {
        return Ok(None);
    }
    let win = size.min(4 * 1024 * 1024);
    let base = size - win;
    let mut buf = vec![0u8; win as usize];
    f.seek(std::io::SeekFrom::Start(base))?;
    f.read_exact(&mut buf)?;
    let (mut i, mut last) = (0usize, None);
    while i + 24 <= buf.len() {
        if let Some(n) = btf_valid_frame_at(&buf, i, max_frame) {
            i += n;
            last = Some(i);
        } else {
            i += 1;
        }
    }
    let end = match last {
        Some(e) if e < buf.len() => e,
        _ => return Ok(None), // clean, or no valid frame to anchor on: not provably torn
    };
    if buf[end] == b'{' || f.metadata()?.len() != size {
        return Ok(None);
    }
    let tail = &buf[end..];
    let cut_at = base + end as u64;
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let mut rec = format!(
        "#ng-tract-damaged v1 offset={cut_at} length={} reason=torn-tail ts={ts:.6}\n",
        tail.len()
    )
    .into_bytes();
    rec.extend_from_slice(tail);
    rec.push(b'\n');
    let mut d = std::fs::OpenOptions::new().append(true).create(true).open(format!("{path}.damaged"))?;
    d.write_all(&rec)?;
    d.sync_all()?;
    f.set_len(cut_at)?;
    f.sync_data()?;
    eprintln!(
        "<4>miniTID: {path}: TORN TAIL repaired: {} byte(s) after the last valid frame (offset {cut_at}) copied to {path}.damaged and truncated",
        tail.len()
    );
    Ok(Some((cut_at, tail.len() as u64)))
}

/// Deposit both sides of one turn as raw experience (LAW 7) -- no
/// classification, no embedding computed here (deferred to the daemon's
/// ng_embed boundary), no success/failure label (write_experience, never
/// write_outcome). Two independent entries, not one combined/paired
/// record -- the daemon's own dual-pass chains consecutive conversational
/// deposits via a delayed synapse regardless of physical turn boundaries.
/// Fails soft: this must never affect the proxied response to the client.
/// Returns the USER frame's write result (None when there was no user text to
/// write), so the caller can release a claim whose frame never landed (#1173
/// law review 2026-10-24: a failed append must not silently lose the prompt).
/// A failed ASSISTANT frame cannot be retried (the next request carries a new
/// answer); it is logged at ERROR here, never dropped silently (LAW 7).
fn deposit_turn(user_message: Option<String>, assistant_text: String) -> Option<std::io::Result<()>> {
    deposit_turn_at(&cc_gateway_tract_path(), user_message, assistant_text, &TURN_DEPOSITS_LOST)
}

fn deposit_turn_at(
    path: &str,
    user_message: Option<String>,
    assistant_text: String,
    lost: &AtomicU64,
) -> Option<std::io::Result<()>> {
    if let Some(dir) = std::path::Path::new(path).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let user_result = user_message.map(|user_text| deposit_experience_entry(path, "cc_gateway", user_text));
    if let Err(e) = deposit_experience_entry(path, "cc_gateway", assistant_text) {
        // "<3>": journald's syslog-level prefix (SyslogLevelPrefix=, on by default) -> priority err.
        eprintln!("<3>miniTID deposit ERROR: assistant frame NOT written to {path}: {e} (this answer is lost from the tract)");
        lost.fetch_add(1, Ordering::Relaxed); // Card 9 merge: a definite loss, counted (#714)
    }
    user_result
}

/// #1173 law review 2026-10-24 (LAW 7): after the user frame was attempted, a
/// failed write must not lose the prompt for the whole turn. Before #1173 the
/// next tool round trip re-deposited it by accident; with once-per-turn nothing
/// would. So on Err: release the claim (the next request of this turn deposits
/// the prompt again) and log one ERROR line naming the session key (a digest,
/// no text) and the failure. Returns true when a claim was released.
fn settle_user_deposit(
    tracker: &Mutex<UserDepositTracker>,
    decision: Option<&UserDeposit>,
    user_result: Option<&std::io::Result<()>>,
) -> bool {
    settle_user_deposit_counted(tracker, decision, user_result, &GLOBAL_LOSS)
}

fn settle_user_deposit_counted(
    tracker: &Mutex<UserDepositTracker>,
    decision: Option<&UserDeposit>,
    user_result: Option<&std::io::Result<()>>,
    counters: &LossCounters,
) -> bool {
    let Some(Err(e)) = user_result else {
        return false;
    };
    let (who, outcome) = match decision {
        Some(d @ UserDeposit::Deposit(DepositClaim::Session { key, .. })) => {
            (format!("session={key}"), release_user_deposit(tracker, d))
        }
        Some(d @ UserDeposit::Deposit(DepositClaim::Recent { digest, .. })) => (
            format!("recent text_sha256={}", digest.iter().map(|b| format!("{b:02x}")).collect::<String>()),
            release_user_deposit(tracker, d),
        ),
        // Tracker off: every request deposits, so the turn's next request writes it (deferred).
        _ => ("untracked (tracker off, MINITID_USER_DEPOSIT_ONCE=0, or its lock poisoned)".to_string(), ReleaseOutcome::NoClaim),
    };
    // Card 9: lost only when a newer claim holds the session; otherwise deferred (released=).
    account_release(outcome, counters);
    let next = match outcome {
        ReleaseOutcome::Restored => "claim RELEASED: the next request of this turn deposits the prompt",
        ReleaseOutcome::NewerClaim => "a newer claim holds the session: the prompt is LOST (turn_deposits_lost)",
        ReleaseOutcome::Poisoned => "tracker lock poisoned: requests deposit untracked, so the next request of this turn writes it",
        ReleaseOutcome::NoClaim => "untracked (tracker off or its lock poisoned): the next request of this turn writes it",
    };
    eprintln!("<3>miniTID deposit ERROR: user frame NOT written ({who}): {e}; {next}");
    outcome == ReleaseOutcome::Restored
}

// ── #1173: the user prompt once per human turn ──────────────────────────────

const DEFAULT_USER_DEPOSIT_RECENT_WINDOW_S: u64 = 1_800;
const MIN_USER_DEPOSIT_RECENT_WINDOW_S: u64 = 1;
const MAX_USER_DEPOSIT_RECENT_WINDOW_S: u64 = 86_400;

/// MINITID_USER_DEPOSIT_ONCE (LAW 5): default on. "0" restores the old
/// behaviour (the user text deposited on every request) without a rebuild.
fn user_deposit_once() -> bool {
    configured_user_deposit_once(env::var("MINITID_USER_DEPOSIT_ONCE").ok().as_deref())
}

fn configured_user_deposit_once(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0"))
}

/// MINITID_USER_DEPOSIT_RECENT_WINDOW_S (LAW 5): how long a text seen on a
/// request WITHOUT session identity suppresses another deposit of the same
/// text (sliding: every sighting restarts it). Default 1800 s.
fn user_deposit_recent_window_s() -> u64 {
    configured_user_deposit_recent_window_s(
        env::var("MINITID_USER_DEPOSIT_RECENT_WINDOW_S").ok().as_deref(),
    )
}

fn configured_user_deposit_recent_window_s(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|v| v.clamp(MIN_USER_DEPOSIT_RECENT_WINDOW_S, MAX_USER_DEPOSIT_RECENT_WINDOW_S))
        .unwrap_or(DEFAULT_USER_DEPOSIT_RECENT_WINDOW_S)
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DepositMark {
    marker: [u8; 32],
    count: usize,
    last_access: u64,
    /// The id of the claim that set `marker` (a same-turn request updates count/last_access, never this).
    claim: u64,
}

/// What a request does with its user text. A Deposit holds the claim that
/// must be released if the deposit never happens.
#[derive(Clone, Debug, Eq, PartialEq)]
enum UserDeposit {
    /// Deposit the user text. `release` undoes the claim when nothing was written.
    Deposit(DepositClaim),
    /// Same human turn as the last user deposit for this session key.
    SkipSameTurn,
    /// The same text was seen within the recent window (no session identity).
    SkipRecent,
    /// The tracker is switched off (MINITID_USER_DEPOSIT_ONCE=0): always deposit.
    Untracked,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum DepositClaim {
    Session { key: String, prev: Option<DepositMark>, id: u64 },
    Recent { digest: [u8; 32], prev: Option<(u64, u64)>, id: u64 },
}

/// Per-session (and, for requests without identity, per-text) memory of the
/// last user deposit. Bounded like SessionStore: least recently used entries
/// are evicted at `capacity`.
struct UserDepositTracker {
    sessions: HashMap<String, DepositMark>,
    /// Card 9 (LE finding 1): session key -> turn marker of a claim that was
    /// RELEASED and not yet re-deposited.  The next claim for the key settles it:
    /// the same marker re-deposits the prompt; a different marker means the turn
    /// moved on and the released prompt was never written (one lost turn).
    deferred: HashMap<String, ([u8; 32], u64)>, // (turn marker, access-clock age)
    /// Lost turns settled here (session key, reason), not yet published by the
    /// caller onto TURN_DEPOSITS_LOST with an ERROR line each (LE re-check N2).
    settled: Vec<(String, &'static str)>,
    /// digest -> (last seen, id of the claim that last deposited it)
    recent: HashMap<[u8; 32], (u64, u64)>,
    access_clock: u64,
    claim_clock: u64,
    capacity: usize,
}

impl UserDepositTracker {
    fn new(capacity: usize) -> Self {
        Self {
            sessions: HashMap::new(),
            deferred: HashMap::new(),
            settled: Vec::new(),
            recent: HashMap::new(),
            access_clock: 0,
            claim_clock: 0,
            capacity: capacity.max(1),
        }
    }

    fn next_access(&mut self) -> u64 {
        self.access_clock = self.access_clock.saturating_add(1);
        self.access_clock
    }

    fn next_claim(&mut self) -> u64 {
        self.claim_clock = self.claim_clock.saturating_add(1);
        self.claim_clock
    }

    fn evict_session_if_full(&mut self) {
        if self.sessions.len() < self.capacity {
            return;
        }
        let victim = self
            .sessions
            .iter()
            .min_by(|(ka, a), (kb, b)| a.last_access.cmp(&b.last_access).then_with(|| ka.cmp(kb)))
            .map(|(k, _)| k.clone());
        if let Some(k) = victim {
            // A pending released prompt is NOT settled here: an evicted key's retry
            // takes the new-key branch and still deposits it (LE re-check N3).
            self.sessions.remove(&k);
        }
    }

    /// Settle a key's released prompt against the claim now being made.
    fn settle_deferred(&mut self, key: &str, marker: &[u8; 32]) {
        if let Some((released, _)) = self.deferred.remove(key) {
            if &released != marker {
                self.settled.push((key.to_string(), "the turn moved on before the released prompt was re-deposited"));
            }
        }
    }

    /// Losses settled since the last call; the caller publishes them (publish_settled).
    fn take_settled(&mut self) -> Vec<(String, &'static str)> {
        std::mem::take(&mut self.settled)
    }

    fn evict_recent_if_full(&mut self) {
        if self.recent.len() < self.capacity {
            return;
        }
        let victim = self
            .recent
            .iter()
            .min_by(|(ka, a), (kb, b)| a.0.cmp(&b.0).then_with(|| ka.cmp(kb)))
            .map(|(k, _)| *k);
        if let Some(k) = victim {
            self.recent.remove(&k);
        }
    }

    /// A request WITH session identity: deposit only when the human turn
    /// advanced since this key's last user deposit (marker_advances, the KISS
    /// gate's rule). The first request of an unknown key deposits.
    fn claim_session(&mut self, key: String, marker: [u8; 32], count: usize) -> UserDeposit {
        let access = self.next_access();
        let id = self.next_claim();
        match self.sessions.get_mut(&key) {
            Some(mark) => {
                if !marker_advances(&mark.marker, mark.count, &marker, count) {
                    // Same turn. Keep the count current so a later genuine
                    // re-send is measured against what was last visible.
                    mark.count = count;
                    mark.last_access = access;
                    return UserDeposit::SkipSameTurn;
                }
                let prev = *mark;
                *mark = DepositMark { marker, count, last_access: access, claim: id };
                self.settle_deferred(&key, &marker);
                UserDeposit::Deposit(DepositClaim::Session { key, prev: Some(prev), id })
            }
            None => {
                self.settle_deferred(&key, &marker);
                self.evict_session_if_full();
                self.sessions
                    .insert(key.clone(), DepositMark { marker, count, last_access: access, claim: id });
                UserDeposit::Deposit(DepositClaim::Session { key, prev: None, id })
            }
        }
    }

    /// A request WITHOUT session identity (or Claude's compaction request):
    /// deposit a text only when it was not seen within `window_s`. Every
    /// sighting restarts the window, so a burst with gaps shorter than the
    /// window is one deposit.
    fn claim_recent(&mut self, text: &str, now: u64, window_s: u64) -> UserDeposit {
        let digest: [u8; 32] = Sha256::digest(text.as_bytes()).into();
        let id = self.next_claim();
        match self.recent.get_mut(&digest) {
            Some(seen) if now.saturating_sub(seen.0) < window_s => {
                seen.0 = now;
                UserDeposit::SkipRecent
            }
            Some(seen) => {
                let prev = *seen;
                *seen = (now, id);
                UserDeposit::Deposit(DepositClaim::Recent { digest, prev: Some(prev), id })
            }
            None => {
                self.evict_recent_if_full();
                self.recent.insert(digest, (now, id));
                UserDeposit::Deposit(DepositClaim::Recent { digest, prev: None, id })
            }
        }
    }

    /// Undo a claim whose deposit never happened, so the next request of the
    /// same turn deposits the text instead (nothing lost, LAW 7). Only while
    /// the entry still carries THIS claim's id: a same-turn request in between
    /// (which only touches count / last seen) does not block the release, and a
    /// newer claim is never undone.
    /// Returns true when THIS claim was undone (the prompt will be re-deposited
    /// by the turn's next request); false when a newer claim already holds the
    /// entry, i.e. the turn moved on and this prompt is lost (Grok finding 1).
    fn release(&mut self, claim: &DepositClaim) -> bool {
        match claim {
            DepositClaim::Session { key, prev, id } => {
                if let Some(released) = self.sessions.get(key).filter(|m| m.claim == *id).map(|m| m.marker) {
                    // Bounded like `sessions`: a full list gives up on its OLDEST pending
                    // prompt, presumed lost (LE re-check N3: by age, not key order).
                    if !self.deferred.contains_key(key) && self.deferred.len() >= self.capacity {
                        let oldest = self.deferred.iter().min_by_key(|(_, (_, age))| *age).map(|(k, _)| k.clone());
                        if let Some(k) = oldest {
                            self.deferred.remove(&k);
                            self.settled.push((k, "presumed lost: the deferred-prompt list was full"));
                        }
                    }
                    let age = self.next_access();
                    self.deferred.insert(key.clone(), (released, age));
                    match prev {
                        Some(p) => {
                            self.sessions.insert(key.clone(), *p);
                        }
                        None => {
                            self.sessions.remove(key);
                        }
                    }
                    true
                } else {
                    false
                }
            }
            DepositClaim::Recent { digest, prev, id } => {
                if self.recent.get(digest).map(|r| r.1) == Some(*id) {
                    match prev {
                        Some(p) => {
                            self.recent.insert(*digest, *p);
                        }
                        None => {
                            self.recent.remove(digest);
                        }
                    }
                    true
                } else {
                    false
                }
            }
        }
    }
}

/// Deposit one Pith failure as raw experience (LAW 7) on the gateway tract,
/// the same unlabeled `cc_gateway` frame deposit_turn writes.  The path is a
/// parameter so tests need not mutate process env.  Fails soft: `Err` when
/// the deposit could not be written; the caller counts it.
fn deposit_pith_failure(path: &str, failure: &PithFailure) -> std::io::Result<()> {
    if let Some(dir) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(dir)?;
    }
    deposit_experience_entry(path, "cc_gateway", failure.deposit_text())
}

/// Decide what this /v1/messages request does with its user text. `body` is the
/// ORIGINAL request (before any rewrite), `user_text` its latest genuine human
/// text (extract_last_user_message). Never fails: a poisoned lock deposits.
fn user_deposit_for_request(
    body: Option<&Value>,
    headers: &HeaderMap,
    user_text: &str,
    tracker: &Mutex<UserDepositTracker>,
    enabled: bool,
    now: u64,
    window_s: u64,
) -> UserDeposit {
    if !enabled {
        return UserDeposit::Untracked;
    }
    let Ok(mut t) = tracker.lock() else {
        return UserDeposit::Untracked;
    };
    let messages = body.and_then(|b| b.get("messages")).and_then(Value::as_array);
    let compaction = headers.contains_key("x-cc-compaction-request")
        || messages.map(|m| latest_user_role_is_compaction_request(m)).unwrap_or(false);
    if !compaction {
        if let (Some(b), Some(m)) = (body, messages) {
            if let (Some(key), Some((marker, count))) = (session_key(b, headers), human_turn_marker(m)) {
                let decision = t.claim_session(key, marker, count);
                publish_settled(t.take_settled(), &TURN_DEPOSITS_LOST);
                return decision;
            }
        }
    }
    t.claim_recent(user_text, now, window_s)
}

/// Holds a request's user-deposit decision until the deposit is written. Dropped
/// without `take()` -- the upstream send failed, the client went away and axum
/// dropped the handler future, or the accumulator task died -- it RELEASES the
/// claim, so the next request of the same turn deposits the prompt (LAW 7).
struct UserDepositGuard {
    state: Arc<AppState>,
    decision: Option<UserDeposit>,
}

impl UserDepositGuard {
    /// Disarm: the deposit is about to be written.
    fn take(&mut self) -> Option<UserDeposit> {
        self.decision.take()
    }
}

impl Drop for UserDepositGuard {
    fn drop(&mut self) {
        if let Some(decision) = self.decision.take() {
            if user_deposit_writes(&decision) {
                // Card 9: Deposit releases its claim; Untracked (tracker off or poisoned) has none,
                // and its next request deposits anyway. Either way counted (LE re-check N1).
                let outcome = release_user_deposit(&self.state.user_deposits, &decision);
                account_release(outcome, &GLOBAL_LOSS);
                if outcome == ReleaseOutcome::NewerClaim {
                    eprintln!("<3>miniTID deposit ERROR: user=lost via=no_deposit (a newer claim holds the session)");
                } else {
                    eprintln!("miniTID deposit: user=released via=no_deposit ({outcome:?})");
                }
            }
        }
    }
}

/// What releasing a prompt's claim achieved (LE re-check N1).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReleaseOutcome {
    /// The claim was undone: the turn's next request re-deposits the prompt.
    Restored,
    /// A newer claim holds the session: this prompt will not be re-deposited (lost).
    NewerClaim,
    /// The tracker lock is poisoned: user_deposit_for_request then answers Untracked,
    /// which deposits on every request, so the prompt is deferred, not lost.
    Poisoned,
    /// No claim (tracker off / Untracked): every request deposits, so deferred.
    NoClaim,
}

fn release_user_deposit(tracker: &Mutex<UserDepositTracker>, decision: &UserDeposit) -> ReleaseOutcome {
    let UserDeposit::Deposit(claim) = decision else {
        return ReleaseOutcome::NoClaim;
    };
    let Ok(mut t) = tracker.lock() else {
        return ReleaseOutcome::Poisoned;
    };
    let restored = t.release(claim);
    publish_settled(t.take_settled(), &TURN_DEPOSITS_LOST); // a release can overflow the deferred list
    if restored {
        ReleaseOutcome::Restored
    } else {
        ReleaseOutcome::NewerClaim
    }
}

/// Count and name each loss the tracker settled: one ERROR line per prompt,
/// with the session key (already a SHA-256 digest) and the reason (#560).
fn publish_settled(settled: Vec<(String, &'static str)>, lost: &AtomicU64) {
    for (key, why) in settled {
        lost.fetch_add(1, Ordering::Relaxed);
        eprintln!("<3>miniTID deposit ERROR: user prompt LOST (session={key}): {why}");
    }
}

/// Card 9: the loss counters a release is accounted on (injectable for exact tests).
struct LossCounters<'a> {
    released: &'a AtomicU64,
    lost: &'a AtomicU64,
}

const GLOBAL_LOSS: LossCounters<'static> =
    LossCounters { released: &USER_CLAIMS_RELEASED, lost: &TURN_DEPOSITS_LOST };

/// A prompt whose deposit did not happen: lost only when a newer claim holds
/// its session; otherwise deferred to the turn's next request (released=).
fn account_release(outcome: ReleaseOutcome, counters: &LossCounters) {
    if outcome == ReleaseOutcome::NewerClaim {
        counters.lost.fetch_add(1, Ordering::Relaxed);
    } else {
        counters.released.fetch_add(1, Ordering::Relaxed);
    }
}

fn user_deposit_label(decision: &UserDeposit) -> (&'static str, &'static str) {
    match decision {
        UserDeposit::Deposit(DepositClaim::Session { .. }) => ("deposited", "session"),
        UserDeposit::Deposit(DepositClaim::Recent { .. }) => ("deposited", "recent"),
        UserDeposit::SkipSameTurn => ("skipped_same_turn", "session"),
        UserDeposit::SkipRecent => ("skipped_recent", "recent"),
        UserDeposit::Untracked => ("deposited", "off"),
    }
}

fn user_deposit_writes(decision: &UserDeposit) -> bool {
    matches!(decision, UserDeposit::Deposit(_) | UserDeposit::Untracked)
}

/// Reconstruct the assistant's full generated text from accumulated SSE
/// bytes by concatenating every `content_block_delta` event whose
/// `delta.type` is `text_delta`. Malformed/non-text events are skipped,
/// never panicked on -- this runs on every response and must never crash
/// the proxy. Returns "" if nothing could be reconstructed.
fn reconstruct_assistant_text(sse_bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(sse_bytes);
    let mut out = String::new();
    for line in text.lines() {
        let Some(json_str) = line.strip_prefix("data: ") else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<Value>(json_str) else {
            continue;
        };
        if value["type"].as_str() != Some("content_block_delta") {
            continue;
        }
        if value["delta"]["type"].as_str() != Some("text_delta") {
            continue;
        }
        if let Some(t) = value["delta"]["text"].as_str() {
            out.push_str(t);
        }
    }
    out
}

/// What the proxy forwards for one `/v1/messages` request.  `body: None`
/// means forward the original bytes; `failure` is the Pith failure the caller
/// deposits raw, if any.
#[derive(Debug, PartialEq)]
struct PithRewrite {
    body: Option<Vec<u8>>,
    failure: Option<PithFailure>,
    stripped: usize,
    /// KISS step 5 (shadow): see PithOutcome.window.  For the review record.
    window: Option<Value>,
}

/// Run every `/v1/messages` request body through Pith.  On success the result
/// is the fresh context; on any Pith failure the original request bytes are
/// forwarded byte-for-byte (LAW 3 restore of pre-951f360 behavior; the failure
/// envelope is superseded).  Two cases forward the original bytes without a
/// Pith failure:
///   - Claude's native compaction request, a deliberate exemption and not a
///     Pith failure.  It is CC's own summarization call and carries the full
///     history by design; rewriting it would break compaction.  No deposit.
///   - A body that is not JSON or has no messages array.  Nothing in it can be
///     rewritten (there is no message array), so the bytes go upstream
///     unchanged and the failure is deposited raw.  Never a 4xx.
async fn rewrite_request_body(
    body_bytes: &[u8],
    headers: &HeaderMap,
    sessions: &Mutex<SessionStore>,
    sock: impl Into<PithDaemon>,
) -> PithRewrite {
    let sock: PithDaemon = sock.into();
    let mut body = match serde_json::from_slice::<Value>(body_bytes) {
        Ok(body) => body,
        Err(err) => {
            return PithRewrite {
                body: None,
                failure: Some(PithFailure::new(
                    "request body",
                    format!("not valid JSON: {err}"),
                )),
                stripped: 0,
                window: None,
            }
        }
    };
    let outcome = match gate_for_body(&body, headers, sessions) {
        Ok(decision) => {
            // A decision implies gate_for_body found the messages array.
            let messages = body["messages"].as_array().cloned().unwrap_or_default();
            apply_pith_peninsula(&messages, decision, sock).await
        }
        Err(refusal) => {
            let Some(failure) = refusal.pith_failure() else {
                // The compaction exemption: forward unchanged, deposit nothing.
                return PithRewrite {
                    body: None,
                    failure: None,
                    stripped: 0,
                    window: None,
                };
            };
            let Some(messages) = body["messages"].as_array().cloned() else {
                // No message array to rewrite: forward unchanged, deposit raw.
                return PithRewrite {
                    body: None,
                    failure: Some(failure),
                    stripped: 0,
                    window: None,
                };
            };
            pith_failure_outcome(&messages, failure)
        }
    };
    if outcome.failure.is_some() {
        // Pith failed: forward the original request bytes byte-for-byte.
        return PithRewrite {
            body: None,
            failure: outcome.failure,
            stripped: outcome.stripped,
            window: outcome.window,
        };
    }
    let review_window = outcome.window;
    body["messages"] = Value::Array(outcome.messages);
    // Serializing a serde_json::Value cannot fail: every map key is a string.
    let bytes = serde_json::to_vec(&body).expect("a serde_json::Value always serializes");
    PithRewrite {
        body: Some(bytes),
        failure: None,
        stripped: outcome.stripped,
        window: review_window,
    }
}

/// Which way a rewrite went: fresh Pith context, a Pith failure (original
/// bytes forwarded), the compaction exemption, or a body that could not be
/// parsed into messages.  A rewritten body never carries a failure: every
/// failure site in rewrite_request_body returns `body: None`, and its one
/// `Some` body is built with `failure: None`.  Rust checks exhaustiveness by
/// type, not by that invariant, so the match needs a `(Some, Some)` case; it
/// shares the failure arm rather than standing as a dead arm of its own.
fn request_path_class(rewrite: &PithRewrite) -> &'static str {
    match (&rewrite.body, &rewrite.failure) {
        (Some(_), None) => "pith",
        (None, None) => "compaction",
        (None, Some(failure)) if failure.what == "request body" => "unparsable",
        (_, Some(_)) => "failure",
    }
}

/// One line per /v1/messages request, counted from the bytes that arrived and
/// the bytes forwarded (Packet 173(4)): counts only, never message text,
/// headers or session identity.  `human_turns_out` above 1 outside compaction
/// means history was replayed.  `stripped` is the count of learned assemblies
/// miniTID removed from the received provider context (Packet 177); the
/// daemon's own assembly count overstates what reached the model by exactly
/// that much.  `deposits_lost` is (Pith-failure, turn) deposits lost, read
/// from the two #714 counters.  pith_pass() (and a shadow skip) appends `mode=
/// pith_bytes= released= review_lost= shadow_skipped=` (Card 9).  Which counter
/// each path bumps: `released=` -- a prompt whose deposit is deferred to the
/// turn's next request: the request ended before its deposit (req_method or send
/// `?`, the handler dropped awaiting the send -- or awaiting Pith, live mode only
/// -- a dead accumulator) or the user frame failed to write, with its #1173
/// claim undone or no claim to undo (tracker off or its lock poisoned).
/// `turn_deposits_lost=` -- an assistant frame that cannot be written, a dead
/// accumulator on a turn (the answer), a release blocked by a newer claim, and a
/// deferred prompt settled lost later (its session moved on to a new turn, or the
/// deferred list overflowed), each with an ERROR line.  `review_lost=` -- a #433
/// review record that cannot be written.  `shadow_skipped=` -- shadow passes not
/// run (one in flight, or under the minimum interval).  All are
/// process-wide and cumulative: a loss is named on a later counts line (one
/// from the send path races this request's own line; a handler dropped
/// awaiting Pith has no line of its own), the last loss before idle or
/// restart is not named, and a restart zeroes them.
fn request_counts_line(
    path: &str,
    stripped: usize,
    original: &[u8],
    forwarded: &[u8],
    deposits_lost: (u64, u64),
) -> String {
    let messages_of = |bytes: &[u8]| {
        serde_json::from_slice::<Value>(bytes)
            .ok()
            .and_then(|mut body| match body["messages"].take() {
                Value::Array(messages) => Some(messages),
                _ => None,
            })
            .unwrap_or_default()
    };
    let msgs_in = messages_of(original).len();
    let out = messages_of(forwarded);
    let human_turns_out = out
        .iter()
        .filter(|msg| is_genuine_user_message(msg))
        .count();
    format!(
        "miniTID request path={path} msgs_in={msgs_in} msgs_out={} bytes_in={} bytes_out={} human_turns_out={human_turns_out} stripped={stripped} failure_deposits_lost={} turn_deposits_lost={}",
        out.len(),
        original.len(),
        forwarded.len(),
        deposits_lost.0,
        deposits_lost.1,
    )
}

/// Card 9: one Pith pass over a /v1/messages request -- rewrite, raw failure
/// deposit, #433 review record and counts line (the last two off the response
/// path).  Returns the bytes to forward (select_forwarded).
async fn pith_pass(
    state: Arc<AppState>,
    body_bytes: axum::body::Bytes,
    headers: HeaderMap,
    zero_replay: bool,
    daemon: PithDaemon,
    tract: String,
) -> axum::body::Bytes {
    let rewrite =
        rewrite_request_body(&body_bytes, &headers, &state.sessions, daemon)
            .await;
    let path = request_path_class(&rewrite);
    let stripped = rewrite.stripped;
    let review_window = rewrite.window.clone();
    let review_dir = pith_review_dir();
    let review_session = review_dir.as_ref().and_then(|_| {
        serde_json::from_slice::<Value>(&body_bytes)
            .ok()
            .and_then(|b| session_key(&b, &headers))
    });
    let failure_for_review = rewrite
        .failure
        .as_ref()
        .map(|f| PithFailure::new(f.what, f.why.clone()));
    // Josh 2026-10-29: "No reason for it to write and bloat the live mind." Shadow Pith writes NOTHING to
    // the tract: its failures go to the #433 review record and the counts line only. Live zero-replay
    // deposits each failure raw (Card 7/#714, P309(1)).
    if let Some(failure) = rewrite.failure.filter(|_| zero_replay) {
        tokio::spawn(async move {
            count_lost_deposit(deposit_pith_failure(&tract, &failure), &FAILURE_DEPOSITS_LOST);
        });
    }
    let original = body_bytes.clone();
    let composed: Option<axum::body::Bytes> = rewrite.body.map(Into::into);
    let pith_bytes = composed.as_ref().map_or(0, |c| c.len());
    let forwarded = select_forwarded(composed.as_ref(), body_bytes, zero_replay);
    let counted = forwarded.clone();
    tokio::spawn(async move {
        let deposits_lost = (
            FAILURE_DEPOSITS_LOST.load(Ordering::Relaxed),
            TURN_DEPOSITS_LOST.load(Ordering::Relaxed),
        );
        if let Some(dir) = review_dir {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            let msgs_in = serde_json::from_slice::<Value>(&original)
                .ok()
                .and_then(|b| b["messages"].as_array().map(Vec::len))
                .unwrap_or(0);
            let record = review_record(
                now.as_secs_f64(),
                zero_replay,
                path,
                stripped,
                review_session.as_deref(),
                msgs_in,
                composed.as_deref(),
                failure_for_review.as_ref(),
                review_window.as_ref(),
            );
            let written = tokio::task::spawn_blocking(move || {
                write_review_record(&dir, now.as_secs(), &record)
            })
            .await
            .unwrap_or_else(|e| Err(std::io::Error::other(e)));
            count_lost_deposit(written, &REVIEW_RECORDS_LOST);
        }
        eprintln!(
            "{} mode={} pith_bytes={pith_bytes} released={} review_lost={} shadow_skipped={}",
            request_counts_line(path, stripped, &original, &counted, deposits_lost),
            if zero_replay { "live" } else { "shadow" },
            USER_CLAIMS_RELEASED.load(Ordering::Relaxed),
            REVIEW_RECORDS_LOST.load(Ordering::Relaxed),
            SHADOW.skipped.load(Ordering::Relaxed),
        );
    });
    forwarded
}

/// Card 9 shadow single-flight + spacing (LE re-check N4/N7).  At most one
/// shadow pass at a time, and at least `interval` between two starts; a request
/// in between is recorded as shadow_skipped instead of queueing on the daemon's
/// graph lock (the 2026-10-04 SIGUSR1 dump: 66 queued provider_context requests
/// starved autosave).  Injectable so tests never touch the process-wide one.
/// LIVE mode (MINITID_PITH_ZERO_REPLAY=1) has no such gate: it must not be
/// switched on before #1201 is fixed (swap gate, LE re-check N4).
struct ShadowGate {
    in_flight: std::sync::atomic::AtomicBool,
    last_start_ms: AtomicU64,
    skipped: AtomicU64,
}

impl ShadowGate {
    const fn new() -> Self {
        Self {
            in_flight: std::sync::atomic::AtomicBool::new(false),
            last_start_ms: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
        }
    }

    /// Take the slot, or say why not ("in flight" / "spacing").
    fn try_start(&'static self, now_ms: u64, interval_ms: u64) -> Result<ShadowSlot, &'static str> {
        let last = self.last_start_ms.load(Ordering::Acquire);
        // A clock reading before the last start counts as elapsed, so the gate can never stick (Grok final F1).
        if last != 0 && now_ms >= last && now_ms - last < interval_ms {
            return Err("spacing: the previous shadow pass started under MINITID_PITH_SHADOW_MIN_INTERVAL_MS ago");
        }
        self.in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| "in flight: a previous shadow Pith call was still running")?;
        self.last_start_ms.store(now_ms.max(1), Ordering::Release);
        Ok(ShadowSlot(self))
    }
}

static SHADOW: ShadowGate = ShadowGate::new();

/// Clears the gate's in-flight flag when the background pass ends, however it ends.
struct ShadowSlot(&'static ShadowGate);

impl Drop for ShadowSlot {
    fn drop(&mut self) {
        self.0.in_flight.store(false, Ordering::Release);
    }
}

/// Milliseconds on a monotonic clock since the first call (never 0): shadow
/// spacing must not stall if the wall clock steps backwards (LE final F6).
fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// Card 9 shadow mode: the caller has already forwarded the original bytes.
fn shadow_pith(state: Arc<AppState>, body_bytes: axum::body::Bytes, headers: HeaderMap) {
    shadow_pith_with(
        state,
        body_bytes,
        headers,
        PithDaemon::shadow(peninsula_sock_path(), pith_shadow_timeout_ms()),
        cc_gateway_tract_path(),
        &SHADOW,
        pith_shadow_min_interval_ms(),
        now_ms(),
    );
}

/// Run pith_pass in the background, or record the skip: the KISS cadence gate
/// still advances (N8), the full counts line is written (N6), and under #433 a
/// "shadow_skipped" record says why.
#[allow(clippy::too_many_arguments)]
fn shadow_pith_with(
    state: Arc<AppState>,
    body_bytes: axum::body::Bytes,
    headers: HeaderMap,
    daemon: PithDaemon,
    tract: String,
    gate: &'static ShadowGate,
    interval_ms: u64,
    now_ms: u64,
) {
    let slot = match gate.try_start(now_ms, interval_ms) {
        Ok(slot) => slot,
        Err(why) => {
            gate.skipped.fetch_add(1, Ordering::Relaxed);
            tokio::spawn(async move {
                let original = serde_json::from_slice::<Value>(&body_bytes).ok();
                if let Some(b) = original.as_ref() {
                    let _ = gate_for_body(b, &headers, &state.sessions); // N8: cadence advances as if run
                }
                if let Some(dir) = pith_review_dir() {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default();
                    let msgs_in = original
                        .as_ref()
                        .and_then(|b| b["messages"].as_array().map(Vec::len))
                        .unwrap_or(0);
                    let session = original.as_ref().and_then(|b| session_key(b, &headers));
                    let why = PithFailure::new("shadow", why);
                    let record = review_record(
                        now.as_secs_f64(), false, "shadow_skipped", 0, session.as_deref(), msgs_in, None, Some(&why), None,
                    );
                    let written = tokio::task::spawn_blocking(move || write_review_record(&dir, now.as_secs(), &record))
                        .await
                        .unwrap_or_else(|e| Err(std::io::Error::other(e)));
                    count_lost_deposit(written, &REVIEW_RECORDS_LOST);
                }
                let deposits_lost = (
                    FAILURE_DEPOSITS_LOST.load(Ordering::Relaxed),
                    TURN_DEPOSITS_LOST.load(Ordering::Relaxed),
                );
                eprintln!(
                    "{} mode=shadow pith_bytes=0 released={} review_lost={} shadow_skipped={}",
                    request_counts_line("shadow_skipped", 0, &body_bytes, &body_bytes, deposits_lost),
                    USER_CLAIMS_RELEASED.load(Ordering::Relaxed),
                    REVIEW_RECORDS_LOST.load(Ordering::Relaxed),
                    gate.skipped.load(Ordering::Relaxed),
                );
            });
            return;
        }
    };
    tokio::spawn(async move {
        let _slot = slot;
        pith_pass(state, body_bytes, headers, false, daemon, tract).await;
    });
}

// ── Proxy handler ────────────────────────────────────────────────────────────

async fn proxy(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Result<Response<Body>, (axum::http::StatusCode, String)> {
    use axum::http::StatusCode;

    let method = req.method().clone();
    let uri = req.uri().clone();
    let headers = req.headers().clone();

    let is_messages = method == axum::http::Method::POST && uri.path() == "/v1/messages";

    // Buffer the request body to extract/deposit and to optionally rewrite via the peninsula.
    let body_bytes = axum::body::to_bytes(req.into_body(), MAX_BODY)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;

    // Extract the latest genuine user message from the original bytes, before any
    // rewrite. Trailing user-role entries may be tool results or injected harness context.
    // #1173: parsed once here; the same original body feeds the deposit decision.
    let original: Option<Value> = if is_messages {
        serde_json::from_slice(&body_bytes).ok()
    } else {
        None
    };
    let last_user_message = original.as_ref().and_then(last_user_message_of);
    // #1173: decide (and claim) the user-text deposit from the ORIGINAL request,
    // before any rewrite. Released below when no deposit happens.
    let user_deposit = match &last_user_message {
        Some(text) => {
            Some(user_deposit_for_request(
                original.as_ref(),
                &headers,
                text,
                &state.user_deposits,
                user_deposit_once(),
                now_secs(),
                user_deposit_recent_window_s(),
            ))
        }
        None => None,
    };
    drop(original); // #1173: the decision is made; do not hold the parsed body across the upstream call
    // #1173: from here every path that does not write the deposit releases the claim (the guard's Drop),
    // including axum dropping this future when the client goes away mid-request.
    let mut user_deposit = UserDepositGuard { state: Arc::clone(&state), decision: user_deposit };
    let deposit_state = Arc::clone(&state); // #1173: settle_user_deposit releases through it after a failed append

    // /v1/messages requests go through Pith (pith_pass; in shadow mode a sample,
    // see ShadowGate).  Card 9: the
    // zero-replay switch decides what is FORWARDED and whether the request
    // waits.  On: the request waits (live limits, 2 s) and Pith's composition is
    // forwarded when it composed one.  Off (the default, shadow): the original
    // bytes are forwarded at once, byte-for-byte, and Pith runs in the
    // background (shadow_pith), single-flight, so its output is still counted
    // and, under #433, kept for review -- no request waits on it.  Claude's
    // native summary request is the one deliberate exemption: it reaches the
    // provider byte-for-byte and consumes no human-turn gate decision.
    let body_bytes = if is_messages {
        if pith_zero_replay() {
            pith_pass(
                Arc::clone(&state),
                body_bytes,
                headers.clone(),
                true,
                PithDaemon::from(peninsula_sock_path()),
                cc_gateway_tract_path(),
            )
            .await
        } else {
            shadow_pith(Arc::clone(&state), body_bytes.clone(), headers.clone());
            body_bytes
        }
    } else {
        body_bytes
    };

    // Build upstream URL — read config file live so switching providers
    // takes effect immediately without restarting the service.
    let upstream = read_upstream(&state.upstream_fallback);
    let path_and_query = uri
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or(uri.path());
    let upstream_url = format!("{}{}", upstream, path_and_query);

    // Build reqwest request, forwarding safe headers.
    let req_method = reqwest::Method::from_bytes(method.as_str().as_bytes())
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    let mut rb = state.client.request(req_method, &upstream_url);
    for (name, value) in &headers {
        if !DROP_REQ_HEADERS.contains(&name.as_str()) {
            rb = rb.header(name.as_str(), value.as_bytes());
        }
    }
    rb = rb.body(body_bytes.to_vec());

    // #1173: a send error returns here; the guard releases the claim as it drops.
    let upstream_resp = rb
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, e.to_string()))?;

    // Map status and headers, stream body back.
    let status = StatusCode::from_u16(upstream_resp.status().as_u16())
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let resp_headers = upstream_resp.headers().clone();

    use futures_util::StreamExt;
    use tokio::sync::mpsc;
    let (tx, rx) = mpsc::unbounded_channel::<Result<axum::body::Bytes, std::io::Error>>();
    let mut upstream_stream = upstream_resp.bytes_stream();
    let accumulator_task = tokio::spawn(async move {
        let mut accumulated: Vec<u8> = Vec::new();
        let mut client_connected = true;
        while let Some(chunk) = upstream_stream.next().await {
            match chunk {
                Ok(bytes) => {
                    accumulated.extend_from_slice(&bytes);
                    if client_connected && tx.send(Ok(bytes)).is_err() {
                        client_connected = false; // client disconnected -- stop relaying, still finish accumulating for deposit
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(std::io::Error::new(
                        std::io::ErrorKind::Other,
                        e.to_string(),
                    )));
                    break;
                }
            }
        }
        accumulated
    });

    tokio::spawn(async move {
        // task panicked or was cancelled -- nothing to deposit, never crash the proxy;
        // #1173: the guard (moved in here) releases the claim as it drops.
        let Some(accumulated) = await_accumulator(accumulator_task, is_messages, &TURN_DEPOSITS_LOST).await else {
            return;
        };
        let assistant_text = reconstruct_assistant_text(&accumulated);
        let user_deposit = user_deposit.take();
        let (user_label, via) = match &user_deposit {
            Some(decision) => user_deposit_label(decision),
            None => ("none", "-"),
        };
        let user_text = match &user_deposit {
            Some(decision) if user_deposit_writes(decision) => last_user_message,
            _ => None,
        };
        if is_messages {
            eprintln!("miniTID deposit: user={user_label} via={via}");
        }
        let user_result = deposit_turn(user_text, assistant_text);
        // #1173 law review 2026-10-24: a failed user-frame append releases the claim and logs at ERROR.
        settle_user_deposit(&deposit_state.user_deposits, user_deposit.as_ref(), user_result.as_ref());
    });

    let out_stream = tokio_stream::wrappers::UnboundedReceiverStream::new(rx);
    let mut response = Response::new(Body::from_stream(out_stream));
    *response.status_mut() = status;
    for (k, v) in &resp_headers {
        response.headers_mut().insert(k, v.clone());
    }
    Ok(response)
}

// ── Entry point ──────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() {
    let port: u16 = env::var("MINITID_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_PORT);

    let upstream =
        env::var("MINITID_UPSTREAM").unwrap_or_else(|_| "https://api.anthropic.com".to_string());

    let state = Arc::new(AppState {
        client: Client::builder().build().expect("reqwest client"),
        sessions: Mutex::new(SessionStore::new(session_capacity())),
        user_deposits: Mutex::new(UserDepositTracker::new(session_capacity())),
        upstream_fallback: upstream.clone(),
    });

    let app = Router::new().fallback(proxy).with_state(state);

    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    eprintln!("miniTID  {}  →  {}", addr, upstream);

    let listener = TcpListener::bind(addr).await.expect("bind");
    axum::serve(listener, app).await.expect("serve");
}

// ── Tests ────────────────────────────────────────────────────────────────────
// Run: cargo test --features minitid --bin minitid
//
// These exercise the proxy's request handling and the Pith peninsula directly
// — no network. Faux KISS truncation has been removed. On any Pith failure the
// original request bytes are forwarded unchanged (pass-through restore, Exec
// P309(1)); the Pith PRD §12.1 failure envelope is superseded.

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const LONG: &str = "This is a deliberately long earlier message used as a long-history string for Pith tests.";

    fn headers(agent_id: Option<&str>) -> HeaderMap {
        let mut headers = HeaderMap::new();
        if let Some(agent_id) = agent_id {
            headers.insert(
                "x-claude-code-agent-id",
                agent_id.parse().expect("valid agent header"),
            );
        }
        headers
    }

    fn test_sessions() -> Mutex<SessionStore> {
        Mutex::new(SessionStore::new(DEFAULT_SESSION_CAPACITY))
    }

    fn body(session_id: &str, messages: Vec<Value>) -> Value {
        json!({
            "metadata": {
                "user_id": serde_json::to_string(&json!({
                    "device_id": "device",
                    "account_uuid": "account",
                    "session_id": session_id
                })).unwrap()
            },
            "messages": messages
        })
    }

    fn conversation(human_texts: &[&str]) -> Vec<Value> {
        let mut messages = Vec::new();
        for (index, text) in human_texts.iter().enumerate() {
            if index > 0 {
                messages.push(json!({"role": "assistant", "content": "reply"}));
            }
            messages.push(json!({"role": "user", "content": text}));
        }
        messages
    }

    fn advance_human_turns(
        sessions: &Mutex<SessionStore>,
        session_id: &str,
        human_texts: &[&str],
    ) -> GateDecision {
        let mut decision = GateDecision::FullPass;
        for index in 0..human_texts.len() {
            decision = gate_decision_for_body(
                &body(session_id, conversation(&human_texts[..=index])),
                &headers(None),
                sessions,
            )
            .unwrap();
        }
        decision
    }

    const INCIDENT_TASK: &str = "You are the bounded source-and-runtime analyst for the current Claude Code NeuroGraph surfacing mission. Trace the exact path, preserve all restrictions, write the requested PLAN.md, and do not edit repositories or runtime state. This text intentionally exceeds the Pith keyframe budget.";

    fn current_turn_with_tool_pairs(pair_count: usize, array_prompt: bool) -> Vec<Value> {
        let first = if array_prompt {
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": INCIDENT_TASK},
                    {"type": "text", "text": "The second human text block must also survive."}
                ]
            })
        } else {
            json!({"role": "user", "content": INCIDENT_TASK})
        };
        let mut messages = vec![first];
        for i in 0..pair_count {
            messages.push(json!({
                "role": "assistant",
                "content": [{
                    "type": "tool_use",
                    "id": format!("tool_{i}"),
                    "name": "Read",
                    "input": {"file_path": format!("file_{i}.rs")}
                }]
            }));
            messages.push(json!({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": format!("tool_{i}"),
                    "content": format!("tool output {i}")
                }]
            }));
        }
        messages
    }

    #[test]
    fn provider_composition_evicts_old_history_and_keeps_the_instruction_once() {
        let reminder = "<system-reminder>\nSessionStart hook additional context: earlier orientation\n</system-reminder>";
        let current = json!({
            "role": "user",
            "content": [{"type": "text", "text": INCIDENT_TASK}]
        });
        let messages = vec![
            json!({"role": "user", "content": reminder}),
            json!({"role": "assistant", "content": LONG}),
            current.clone(),
        ];
        let out = compose_provider_messages(
            &messages,
            "## Who I Am\n- constitutional core\n\n## Learned Situation\n- learned topology",
        )
        .unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[1], current);
        assert_eq!(count_marker(&out, NEUROGRAPH_SURFACED_MARKER), 1);
        assert_eq!(genuine_user_text(&out[0]), None);
        let escaped = serde_json::to_string(reminder).unwrap();
        let escaped = &escaped[1..escaped.len() - 1];
        assert!(serde_json::to_string(&messages).unwrap().contains(escaped));
        assert!(!serde_json::to_string(&out).unwrap().contains(escaped));
        assert!(!serde_json::to_string(&out).unwrap().contains(LONG));
        assert!(!serde_json::to_string(&out).unwrap().contains('…'));
        assert_eq!(
            serde_json::to_string(&out)
                .unwrap()
                .matches(INCIDENT_TASK)
                .count(),
            1
        );
    }

    #[test]
    fn blank_session_receives_fresh_mind_and_exact_instruction() {
        let current = json!({"role": "user", "content": "Begin the active mission"});
        let out = compose_provider_messages(
            &[current.clone()],
            "## Who I Am\n- constitutional core\n\n## Learned Situation\n- active mission",
        )
        .unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[1], current);
        assert_eq!(count_marker(&out, NEUROGRAPH_SURFACED_MARKER), 1);
    }

    #[test]
    fn metadata_identity_survives_first_message_replacement() {
        let a = body("session-alpha", conversation(&["original first prompt"]));
        let b = body(
            "session-alpha",
            conversation(&["replacement after compaction"]),
        );
        assert_eq!(
            session_key(&a, &headers(None)),
            session_key(&b, &headers(None))
        );
    }

    #[test]
    fn sessions_with_the_same_first_prompt_are_isolated() {
        let messages = conversation(&["shared opening prompt"]);
        let a = body("session-alpha", messages.clone());
        let b = body("session-beta", messages);
        let sessions = test_sessions();
        assert_eq!(
            gate_decision_for_body(&a, &headers(None), &sessions),
            Some(GateDecision::FullPass)
        );
        assert_eq!(
            gate_decision_for_body(&b, &headers(None), &sessions),
            Some(GateDecision::FullPass)
        );
        assert_eq!(sessions.lock().unwrap().entries.len(), 2);
    }

    #[test]
    fn missing_or_malformed_metadata_fails_open_without_state() {
        let messages = conversation(&["human prompt"]);
        let cases = [
            json!({"messages": messages}),
            json!({"metadata": {"user_id": "not-json"}, "messages": conversation(&["human prompt"])}),
            json!({"metadata": {"user_id": "{}"}, "messages": conversation(&["human prompt"])}),
        ];
        let sessions = test_sessions();
        for body in &cases {
            assert_eq!(
                gate_decision_for_body(body, &headers(None), &sessions),
                None
            );
        }
        assert!(sessions.lock().unwrap().entries.is_empty());
    }

    #[test]
    fn configured_session_capacity_is_finitely_clamped() {
        assert_eq!(configured_session_capacity(None), DEFAULT_SESSION_CAPACITY);
        assert_eq!(
            configured_session_capacity(Some("invalid")),
            DEFAULT_SESSION_CAPACITY
        );
        assert_eq!(configured_session_capacity(Some("0")), MIN_SESSION_CAPACITY);
        assert_eq!(configured_session_capacity(Some("1")), MIN_SESSION_CAPACITY);
        assert_eq!(configured_session_capacity(Some("128")), 128);
        assert_eq!(
            configured_session_capacity(Some("999999999")),
            MAX_SESSION_CAPACITY
        );
    }

    #[test]
    fn configured_kiss_warmup_turns_defaults_and_clamps() {
        assert_eq!(configured_kiss_warmup_turns(None), DEFAULT_KISS_WARMUP_TURNS);
        assert_eq!(
            configured_kiss_warmup_turns(Some("invalid")),
            DEFAULT_KISS_WARMUP_TURNS
        );
        assert_eq!(
            configured_kiss_warmup_turns(Some("0")),
            MIN_KISS_WARMUP_TURNS
        );
        assert_eq!(configured_kiss_warmup_turns(Some("7")), 7);
        assert_eq!(
            configured_kiss_warmup_turns(Some("999999999")),
            MAX_KISS_WARMUP_TURNS
        );
    }

    #[test]
    fn configured_kiss_force_full_every_defaults_and_clamps() {
        assert_eq!(
            configured_kiss_force_full_every(None),
            DEFAULT_KISS_FORCE_FULL_EVERY
        );
        assert_eq!(
            configured_kiss_force_full_every(Some("invalid")),
            DEFAULT_KISS_FORCE_FULL_EVERY
        );
        assert_eq!(
            configured_kiss_force_full_every(Some("0")),
            MIN_KISS_FORCE_FULL_EVERY
        );
        assert_eq!(configured_kiss_force_full_every(Some("50")), 50);
        assert_eq!(
            configured_kiss_force_full_every(Some("999999999")),
            MAX_KISS_FORCE_FULL_EVERY
        );
    }

    #[test]
    fn configured_pith_tool_tail_bytes_defaults_and_clamps() {
        assert_eq!(
            configured_pith_tool_tail_bytes(None),
            DEFAULT_PITH_TOOL_TAIL_BYTES
        );
        assert_eq!(
            configured_pith_tool_tail_bytes(Some("malformed")),
            DEFAULT_PITH_TOOL_TAIL_BYTES
        );
        assert_eq!(
            configured_pith_tool_tail_bytes(Some("0")),
            MIN_PITH_TOOL_TAIL_BYTES
        );
        assert_eq!(
            configured_pith_tool_tail_bytes(Some("65536")),
            DEFAULT_PITH_TOOL_TAIL_BYTES
        );
        assert_eq!(
            configured_pith_tool_tail_bytes(Some("999999999")),
            MAX_PITH_TOOL_TAIL_BYTES
        );
    }

    #[test]
    fn poisoned_session_lock_fails_open() {
        let sessions = test_sessions();
        let _ = std::panic::catch_unwind(|| {
            let _guard = sessions.lock().unwrap();
            panic!("poison cadence state for regression coverage");
        });
        let request = body("poisoned-session", conversation(&["human prompt"]));
        assert_eq!(
            gate_decision_for_body(&request, &headers(None), &sessions),
            None
        );
    }

    #[test]
    fn agent_header_partitions_concurrent_sidechains() {
        let request = body("parent-session", conversation(&["delegated prompt"]));
        let parent = session_key(&request, &headers(None)).unwrap();
        let agent_a = session_key(&request, &headers(Some("agent-a"))).unwrap();
        let agent_b = session_key(&request, &headers(Some("agent-b"))).unwrap();
        assert_ne!(parent, agent_a);
        assert_ne!(agent_a, agent_b);

        let oversized = "a".repeat(MAX_AGENT_ID_BYTES + 1);
        assert_eq!(session_key(&request, &headers(Some(&oversized))), None);
    }

    #[test]
    fn tool_loop_reuses_one_human_turn_decision() {
        let sessions = test_sessions();
        let mut messages = conversation(&["one human turn"]);
        for i in 0..8 {
            let request = body("tool-loop-session", messages.clone());
            assert_eq!(
                gate_decision_for_body(&request, &headers(None), &sessions),
                Some(GateDecision::FullPass)
            );
            messages.push(json!({
                "role": "assistant",
                "content": [{"type": "tool_use", "id": format!("tool-{i}"), "name": "Read", "input": {}}]
            }));
            messages.push(json!({
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": format!("tool-{i}"), "content": "result"}]
            }));
        }
        let map = sessions.lock().unwrap();
        let state = map.entries.values().next().unwrap();
        assert_eq!(state.turn_count, 1);
    }

    #[test]
    fn changed_and_repeated_identical_human_turns_advance() {
        let sessions = test_sessions();
        let first = body("cadence-session", conversation(&["same prompt"]));
        let repeated = body(
            "cadence-session",
            conversation(&["same prompt", "same prompt"]),
        );
        let changed = body(
            "cadence-session",
            conversation(&["same prompt", "same prompt", "different prompt"]),
        );
        assert_eq!(
            gate_decision_for_body(&first, &headers(None), &sessions),
            Some(GateDecision::FullPass)
        );
        assert_eq!(
            gate_decision_for_body(&repeated, &headers(None), &sessions),
            Some(GateDecision::FullPass)
        );
        assert_eq!(
            gate_decision_for_body(&changed, &headers(None), &sessions),
            Some(GateDecision::FullPass)
        );
        assert_eq!(
            sessions
                .lock()
                .unwrap()
                .entries
                .values()
                .next()
                .unwrap()
                .turn_count,
            3
        );
    }

    #[test]
    fn compaction_count_shrink_does_not_advance() {
        let sessions = test_sessions();
        for turns in [
            vec!["first"],
            vec!["first", "second"],
            vec!["first", "second", "third"],
        ] {
            let request = body("shrink-session", conversation(&turns));
            gate_decision_for_body(&request, &headers(None), &sessions).unwrap();
        }

        let shrunk = body("shrink-session", conversation(&["third"]));
        assert_eq!(
            gate_decision_for_body(&shrunk, &headers(None), &sessions),
            Some(GateDecision::FullPass)
        );
        assert_eq!(
            sessions
                .lock()
                .unwrap()
                .entries
                .values()
                .next()
                .unwrap()
                .turn_count,
            3
        );

        let next = body("shrink-session", conversation(&["third", "fourth"]));
        assert_eq!(
            gate_decision_for_body(&next, &headers(None), &sessions),
            Some(GateDecision::Compress)
        );
    }

    #[test]
    fn first_three_human_turns_are_full_and_fourth_compresses() {
        let sessions = test_sessions();
        let expected = [
            GateDecision::FullPass,
            GateDecision::FullPass,
            GateDecision::FullPass,
            GateDecision::Compress,
        ];
        let all = ["one", "two", "three", "four"];
        for (index, expected) in expected.iter().enumerate() {
            let request = body("warmup-session", conversation(&all[..=index]));
            assert_eq!(
                gate_decision_for_body(&request, &headers(None), &sessions),
                Some(*expected)
            );
        }
    }

    #[test]
    fn force_full_cadence_counts_human_turns() {
        let sessions = test_sessions();
        let human_turns: Vec<String> = (1..=DEFAULT_KISS_WARMUP_TURNS + DEFAULT_KISS_FORCE_FULL_EVERY)
            .map(|n| format!("turn {n}"))
            .collect();
        for index in 0..human_turns.len() {
            let texts: Vec<&str> = human_turns[..=index].iter().map(String::as_str).collect();
            let request = body("force-full-session", conversation(&texts));
            let decision = gate_decision_for_body(&request, &headers(None), &sessions).unwrap();
            if index + 1 == human_turns.len() {
                assert_eq!(decision, GateDecision::FullPass);
            } else if index >= DEFAULT_KISS_WARMUP_TURNS as usize {
                assert_eq!(decision, GateDecision::Compress);
            }
        }
    }

    #[test]
    fn compaction_header_bypasses_without_advancing() {
        let sessions = test_sessions();
        let request = body("compaction-session", conversation(&["human prompt"]));
        let mut request_headers = headers(None);
        request_headers.insert("x-cc-compaction-request", "1".parse().unwrap());
        assert_eq!(
            gate_decision_for_body(&request, &request_headers, &sessions),
            None
        );
        assert!(sessions.lock().unwrap().entries.is_empty());
    }

    #[test]
    fn compaction_prompt_bypasses_without_header_or_state_change() {
        let sessions = test_sessions();
        let normal_messages = conversation(&["one", "two", "three", "four"]);
        let normal = body("compaction-session", normal_messages.clone());
        assert_eq!(
            advance_human_turns(
                &sessions,
                "compaction-session",
                &["one", "two", "three", "four"]
            ),
            GateDecision::Compress
        );

        let key = session_key(&normal, &headers(None)).unwrap();
        let (before_map, before_clock) = {
            let store = sessions.lock().unwrap();
            (store.entries.clone(), store.access_clock)
        };
        let mut compacting_messages = normal_messages.clone();
        compacting_messages.push(json!({"role": "assistant", "content": "ready"}));
        compacting_messages.push(json!({
            "role": "user",
            "content": format!("{CLAUDE_COMPACTION_PROMPT_PREFIX}\n\nSummarize now.")
        }));
        let compacting = body("compaction-session", compacting_messages);
        let original = compacting.clone();
        assert_eq!(
            gate_decision_for_body(&compacting, &headers(None), &sessions),
            None
        );
        assert_eq!(compacting, original, "bypass must not mutate the body");
        let store = sessions.lock().unwrap();
        assert_eq!(store.entries, before_map);
        assert_eq!(store.access_clock, before_clock);
        drop(store);

        let mut tool_loop = normal_messages;
        tool_loop.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tool-1", "name": "Read", "input": {}}]
        }));
        tool_loop.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tool-1", "content": "result"}]
        }));
        assert_eq!(
            gate_decision_for_body(
                &body("compaction-session", tool_loop),
                &headers(None),
                &sessions
            ),
            Some(GateDecision::Compress)
        );
        assert_eq!(
            sessions
                .lock()
                .unwrap()
                .entries
                .get(&key)
                .unwrap()
                .turn_count,
            4
        );
    }

    #[test]
    fn compacted_summary_preamble_is_not_a_request_bypass() {
        let sessions = test_sessions();
        let mut messages = conversation(&["one", "two", "three", "four"]);
        assert_eq!(
            advance_human_turns(
                &sessions,
                "summary-session",
                &["one", "two", "three", "four"]
            ),
            GateDecision::Compress
        );
        messages.push(json!({"role": "assistant", "content": "summary follows"}));
        messages.push(json!({
            "role": "user",
            "content": format!("{CLAUDE_COMPACTED_PREAMBLE}retained context")
        }));
        assert_eq!(
            gate_decision_for_body(
                &body("summary-session", messages),
                &headers(None),
                &sessions
            ),
            Some(GateDecision::Compress)
        );
    }

    #[test]
    fn injected_blocks_do_not_advance_mixed_human_turn() {
        let sessions = test_sessions();
        assert_eq!(
            advance_human_turns(&sessions, "mixed-block-session", &["one", "two", "three"]),
            GateDecision::FullPass
        );
        let mut messages = conversation(&["one", "two", "three"]);
        messages.push(json!({"role": "assistant", "content": "reply"}));
        messages.push(json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "the real fourth instruction"},
                {"type": "text", "text": "[NeuroGraph Surfaced Knowledge]\nold surface"},
                {"type": "text", "text": "<system-reminder>old reminder</system-reminder>"},
                {"type": "text", "text": "<task-notification>old task</task-notification>"},
                {"type": "text", "text": "<local-command-stdout>old output</local-command-stdout>"},
                {"type": "text", "text": "<local-command-caveat>old caveat</local-command-caveat>"}
            ]
        }));
        let first = body("mixed-block-session", messages.clone());
        assert_eq!(
            gate_decision_for_body(&first, &headers(None), &sessions),
            Some(GateDecision::Compress)
        );

        let blocks = messages.last_mut().unwrap()["content"]
            .as_array_mut()
            .unwrap();
        blocks[1]["text"] = json!("[NeuroGraph Surfaced Knowledge]\nnew surface");
        blocks[2]["text"] = json!("<system-reminder>new reminder</system-reminder>");
        blocks[3]["text"] = json!("<task-notification>new task</task-notification>");
        blocks[4]["text"] = json!("<local-command-stdout>new output</local-command-stdout>");
        blocks[5]["text"] = json!("<local-command-caveat>new caveat</local-command-caveat>");
        assert_eq!(
            gate_decision_for_body(
                &body("mixed-block-session", messages),
                &headers(None),
                &sessions
            ),
            Some(GateDecision::Compress)
        );
        let store = sessions.lock().unwrap();
        let state = store.entries.values().next().unwrap();
        assert_eq!(state.turn_count, 4);
        assert_eq!(state.visible_human_count, 4);
    }

    #[test]
    fn capped_session_store_evicts_stale_and_preserves_active_cadence() {
        let sessions = Mutex::new(SessionStore::new(2));
        let stale = body("stale-session", conversation(&["stale"]));
        gate_decision_for_body(&stale, &headers(None), &sessions).unwrap();

        let active_messages = conversation(&["one", "two", "three", "four"]);
        let active = body("active-session", active_messages.clone());
        assert_eq!(
            advance_human_turns(
                &sessions,
                "active-session",
                &["one", "two", "three", "four"]
            ),
            GateDecision::Compress
        );
        let stale_key = session_key(&stale, &headers(None)).unwrap();
        let active_key = session_key(&active, &headers(None)).unwrap();

        let newcomer = body("new-session", conversation(&["new"]));
        gate_decision_for_body(&newcomer, &headers(None), &sessions).unwrap();
        let newcomer_key = session_key(&newcomer, &headers(None)).unwrap();
        {
            let store = sessions.lock().unwrap();
            assert_eq!(store.entries.len(), 2);
            assert!(!store.entries.contains_key(&stale_key));
            assert!(store.entries.contains_key(&active_key));
            assert!(store.entries.contains_key(&newcomer_key));
        }

        let mut active_tool_loop = active_messages;
        active_tool_loop.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tool", "name": "Read", "input": {}}]
        }));
        active_tool_loop.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tool", "content": "result"}]
        }));
        assert_eq!(
            gate_decision_for_body(
                &body("active-session", active_tool_loop),
                &headers(None),
                &sessions
            ),
            Some(GateDecision::Compress)
        );
        assert_eq!(
            sessions
                .lock()
                .unwrap()
                .entries
                .get(&active_key)
                .unwrap()
                .turn_count,
            4
        );
    }

    #[test]
    fn current_claude_wire_preamble_is_not_genuine_human_text() {
        let summary = json!({
            "role": "user",
            "content": format!("{CLAUDE_COMPACTED_PREAMBLE}Summary: retained context")
        });
        let prompt = json!({
            "role": "user",
            "content": format!("{CLAUDE_COMPACTION_PROMPT_PREFIX} — you will fail the task.")
        });
        assert!(!is_genuine_user_message(&summary));
        assert!(!is_genuine_user_message(&prompt));
        assert_eq!(human_turn_marker(&[summary, prompt]), None);
    }

    #[test]
    fn mixed_human_and_surface_blocks_keep_human_block_exact() {
        let human =
            json!({"type": "text", "text": INCIDENT_TASK, "cache_control": {"type": "ephemeral"}});
        let noise =
            json!({"type": "text", "text": format!("{NEUROGRAPH_SURFACED_MARKER}\nold noise")});
        let current = json!({"role": "user", "content": [human.clone(), noise]});
        let out = compose_provider_messages(&[current], "## Who I Am\n- identity").unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[1]["content"].as_array().unwrap(), &[human]);
        assert_eq!(count_marker(&out, NEUROGRAPH_SURFACED_MARKER), 1);
    }

    #[test]
    fn mixed_tool_result_and_surface_keep_tool_block_exact() {
        let human = json!({"role": "user", "content": INCIDENT_TASK});
        let use_message = json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tool-live", "name": "Read", "input": {"file_path": "x"}}]
        });
        let result = json!({"type": "tool_result", "tool_use_id": "tool-live", "content": "exact output", "is_error": false});
        let delivery = json!({
            "role": "user",
            "content": [
                result.clone(),
                {"type": "text", "text": format!("{NEUROGRAPH_SURFACED_MARKER}\nold noise")}
            ]
        });
        let out = compose_provider_messages(
            &[human.clone(), use_message.clone(), delivery],
            "## Who I Am\n- identity",
        )
        .unwrap();
        assert_eq!(out[1], human);
        assert_eq!(out[2], use_message);
        assert_eq!(out[3]["content"].as_array().unwrap(), &[result]);
    }

    #[test]
    fn event_prefixed_surface_wrappers_are_removed_but_quotes_are_not() {
        for event in ["UserPromptSubmit", "PreToolUse", "SessionStart"] {
            let wrapped = format!(
                "<system-reminder>\n{event} hook additional context: {NEUROGRAPH_SURFACED_MARKER}\nold\n</system-reminder>"
            );
            assert!(is_standalone_neurograph_surface_text(&wrapped));
        }
        let quote = format!("Human quotation before {NEUROGRAPH_SURFACED_MARKER} must remain");
        assert!(!is_standalone_neurograph_surface_text(&quote));
        let messages = vec![
            json!({"role": "user", "content": INCIDENT_TASK}),
            json!({"role": "user", "content": quote.clone()}),
        ];
        let outcome = apply_provider_result(
            &messages,
            GateDecision::Compress,
            Some("## Who I Am\n- identity"),
        );
        // An inseparable marker quote cannot be stripped, so composition fails
        // and the original messages are carried for pass-through.
        let failure = outcome.failure.expect("composition failure is reported");
        assert_eq!(failure.what, "composition");
        assert_eq!(outcome.messages, messages);
    }

    #[test]
    fn meta_and_compact_clutter_leave_l1_but_tool_metadata_fails_open() {
        let human = json!({"role": "user", "content": INCIDENT_TASK});
        let meta = json!({"role": "user", "isMeta": true, "content": "stale harness data"});
        let compact =
            json!({"role": "user", "isCompactSummary": true, "content": "old L3 summary"});
        let out = compose_provider_messages(
            &[human.clone(), meta, compact],
            "## Who I Am\n- identity",
        )
        .unwrap();
        assert_eq!(
            out,
            vec![
                json!({"role": "user", "content": format!("{NEUROGRAPH_SURFACED_MARKER}\n\n## Who I Am\n- identity")}),
                human.clone(),
            ]
        );

        let suspicious = json!({
            "role": "user",
            "isMeta": true,
            "content": [{"type": "tool_result", "tool_use_id": "live", "content": "result"}]
        });
        let original = vec![human, suspicious];
        let outcome = apply_provider_result(
            &original,
            GateDecision::Compress,
            Some("## Who I Am\n- identity"),
        );
        outcome.failure.expect("tool metadata on isMeta is a failure");
        assert_eq!(
            outcome.messages, original,
            "tool traffic hidden in isMeta yields the original messages for pass-through"
        );
    }

    #[test]
    fn long_tool_turn_is_bounded_pair_complete_and_exact() {
        let original = current_turn_with_tool_pairs(50, true);
        let out = compose_provider_messages(
            &original,
            "## Who I Am\n- identity\n\n## Learned Situation\n- current",
        )
        .unwrap();
        // Surface + exact human + five complete recent pairs.
        assert_eq!(out.len(), 12);
        assert_eq!(out[1], original[0]);
        assert_eq!(&out[2..], &original[original.len() - KISS_RECENT_WINDOW..]);
        for msg in &out {
            for result_id in tool_ids(msg, "tool_result", "tool_use_id") {
                assert!(out.iter().any(|candidate| {
                    tool_ids(candidate, "tool_use", "id")
                        .iter()
                        .any(|use_id| use_id == &result_id)
                }));
            }
        }
    }

    #[test]
    fn tool_tail_byte_budget_admits_whole_pairs_only() {
        let mut original = vec![json!({"role": "user", "content": INCIDENT_TASK})];
        let large_result = "x".repeat(20_000);
        for i in 0..20 {
            original.push(json!({
                "role": "assistant",
                "content": [{"type": "tool_use", "id": format!("big-{i}"), "name": "Read", "input": {}}]
            }));
            original.push(json!({
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": format!("big-{i}"), "content": large_result.clone()}]
            }));
        }
        let out = compose_provider_messages(&original, "## Who I Am\n- identity").unwrap();
        let exact_tail = &out[2..];
        assert!(serialized_messages_bytes(exact_tail) <= DEFAULT_PITH_TOOL_TAIL_BYTES);
        assert_eq!(exact_tail.len() % 2, 0);
        for msg in exact_tail {
            for result_id in tool_ids(msg, "tool_result", "tool_use_id") {
                assert!(exact_tail.iter().any(|candidate| {
                    tool_ids(candidate, "tool_use", "id").contains(&result_id)
                }));
            }
        }
    }

    #[test]
    fn oversized_pairs_reduce_to_newest_indivisible_pair() {
        let mut original = vec![json!({"role": "user", "content": INCIDENT_TASK})];
        let oversized = "z".repeat(DEFAULT_PITH_TOOL_TAIL_BYTES + 1024);
        for i in 0..8 {
            original.push(json!({
                "role": "assistant",
                "content": [{"type": "tool_use", "id": format!("huge-{i}"), "name": "Read", "input": {}}]
            }));
            original.push(json!({
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": format!("huge-{i}"), "content": oversized.clone()}]
            }));
        }
        let out = compose_provider_messages(&original, "## Who I Am\n- identity").unwrap();
        assert_eq!(out.len(), 4, "surface + human + newest whole pair");
        assert_eq!(&out[2..], &original[original.len() - 2..]);
        assert!(serialized_messages_bytes(&out[2..]) > DEFAULT_PITH_TOOL_TAIL_BYTES);
    }

    #[test]
    fn provider_socket_request_carries_the_cue_and_the_window_as_texts() {
        // KISS step 5 (2026-12-22): the window goes as texts in order; raw messages never do.
        let window = conversation_window(&[
            json!({"role": "user", "content": "first ask"}),
            json!({"role": "assistant", "content": [
                {"type": "text", "text": "part one, "},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
                {"type": "text", "text": "part two"}]}),
            json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "out"}]}),
            json!({"role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "Bash", "input": {}}]}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "<system-reminder>\ninjected</system-reminder>"},
                {"type": "text", "text": "block a"},
                {"type": "text", "text": "block b"}]}),
        ]);
        assert_eq!(
            window,
            vec![
                json!({"who": "human", "text": "first ask"}),
                json!({"who": "assistant", "text": "part one, part two"}),
                json!({"who": "human", "text": "block a\nblock b", "parts": ["block a", "block b"]}),
            ],
            "tool traffic, a turn with no text and injected context are left out; a human turn is cut as the deposit cuts it"
        );
        // the human text IS the deposit's own text for that message
        assert_eq!(
            window[2]["text"].as_str().map(str::to_string),
            genuine_user_text(&json!({"role": "user", "content": [
                {"type": "text", "text": "block a"}, {"type": "text", "text": "block b"}]}))
        );
        let request = provider_context_request(INCIDENT_TASK, &window);
        assert_eq!(request["event"], "provider_context");
        assert_eq!(request["data"]["current_instruction"], INCIDENT_TASK);
        assert_eq!(request["data"]["window"], json!(window));
        assert_eq!(request["data"].as_object().unwrap().len(), 2);
        assert!(request.get("messages").is_none());
        assert!(request["data"].get("history").is_none());
    }

    #[test]
    fn window_review_holds_no_second_copy_of_the_text() {
        let window = vec![
            json!({"who": "human", "text": "a private sentence nobody else wrote"}),
            json!({"who": "assistant", "text": "its equally private answer"}),
        ];
        let review = window_review(&window);
        let line = serde_json::to_string(&review).unwrap();
        assert!(!line.contains("private"), "{line}");
        assert_eq!(review["turns"][0][0], "h");
        assert_eq!(review["turns"][0][1], 36);
        assert_eq!(review["turns"][1][0], "a");
        assert_eq!(review["turns"][0][2].as_str().unwrap().len(), 8);
        assert_ne!(review["turns"][0][2], review["turns"][1][2]);
        assert_eq!(review["bytes"], serialized_messages_bytes(&window));
        // a changed character changes the digest
        let other = window_review(&[json!({"who": "human", "text": "a private sentence nobody else wrote."})]);
        assert_ne!(other["turns"][0][2], review["turns"][0][2]);
    }

    #[test]
    fn the_conversation_part_is_read_from_a_failed_answer_too() {
        let conv = json!({"state": "ok", "text": "USER turn, as phrases:\n- x", "held": 1});
        let busy = serde_json::to_vec(&json!({
            "ok": true, "state": "unavailable", "warnings": ["graph_busy"], "conversation": conv
        })).unwrap();
        assert_eq!(parse_provider_response(&busy), None, "the context itself is not fresh");
        assert_eq!(conversation_of(&busy), Some(conv));
        assert_eq!(conversation_of(br#"{"ok":true,"conversation":"text"}"#), None, "only an object is a part");
        assert_eq!(conversation_of(br#"{"ok":true}"#), None);
        assert_eq!(conversation_of(b"not json"), None);
    }

    #[test]
    fn provider_response_contract_rejects_every_unavailable_shape() {
        let valid = json!({
            "ok": true,
            "state": "empty",
            "context": "## Who I Am\n- identity",
            "source": "cc_neurograph_topology",
            "coherence": "empty",
            "anchors": [],
            "warnings": ["topology_empty"],
            "assemblies": 0
        });
        assert_eq!(
            parse_provider_response(&serde_json::to_vec(&valid).unwrap()),
            Some("## Who I Am\n- identity".to_string())
        );
        let populated = json!({
            "ok": true,
            "state": "ok",
            "context": "## Who I Am\n- identity\n\n## Learned Situation\n- connected",
            "source": "cc_neurograph_topology",
            "coherence": "shared",
            "anchors": ["commit:abc123"],
            "warnings": ["coherence_unknown"],
            "assemblies": 1
        });
        assert!(parse_provider_response(&serde_json::to_vec(&populated).unwrap()).is_some());
        for invalid in [
            json!({"ok": false, "state": "unavailable", "context": "status", "source": "cc_neurograph_topology", "coherence": "unavailable", "anchors": [], "warnings": ["ng_unavailable"], "assemblies": 0}),
            json!({"ok": true, "state": "other", "context": "context", "source": "cc_neurograph_topology", "coherence": "empty", "anchors": [], "warnings": [], "assemblies": 0}),
            json!({"ok": true, "state": "ok", "context": "", "source": "cc_neurograph_topology", "coherence": "shared", "anchors": [], "warnings": [], "assemblies": 1}),
            json!({"ok": true, "state": "ok", "context": "context", "source": "database", "coherence": "shared", "anchors": [], "warnings": [], "assemblies": 1}),
            json!({"ok": true, "state": "ok", "context": "context", "source": "cc_neurograph_topology", "coherence": "shared", "anchors": [], "warnings": []}),
            json!({"ok": true, "state": "ok", "context": "context", "source": "cc_neurograph_topology", "coherence": 7, "anchors": [], "warnings": [], "assemblies": 1}),
            json!({"ok": true, "state": "ok", "context": "context", "source": "cc_neurograph_topology", "coherence": "shared", "anchors": "path", "warnings": [], "assemblies": 1}),
            json!({"ok": true, "state": "ok", "context": "context", "source": "cc_neurograph_topology", "coherence": "shared", "anchors": [], "warnings": [4], "assemblies": 1}),
            json!({"ok": true, "state": "empty", "context": "context", "source": "cc_neurograph_topology", "coherence": "empty", "anchors": [], "warnings": [], "assemblies": 1}),
            json!({"ok": true, "state": "ok", "context": "context", "source": "cc_neurograph_topology", "coherence": "shared", "anchors": [], "warnings": [], "assemblies": -1}),
        ] {
            assert_eq!(
                parse_provider_response(&serde_json::to_vec(&invalid).unwrap()),
                None
            );
        }
        assert_eq!(parse_provider_response(b"not json"), None);
    }

    /// Earlier turns, then the live turn with its tool episode.
    fn history_then_live_turn(pair_count: usize) -> Vec<Value> {
        let mut messages = conversation(&["obsolete human turn one", "obsolete human turn two"]);
        messages.push(json!({"role": "assistant", "content": "obsolete assistant reply"}));
        messages.extend(current_turn_with_tool_pairs(pair_count, false));
        messages
    }

    fn assert_no_history(out: &[Value]) {
        let rendered = serde_json::to_string(out).unwrap();
        for earlier in [
            "obsolete human turn one",
            "obsolete human turn two",
            "obsolete assistant reply",
        ] {
            assert!(!rendered.contains(earlier), "history replayed: {earlier}");
        }
    }

    #[test]
    fn every_provider_failure_passes_the_original_messages_through() {
        // Four pairs fit KISS_RECENT_WINDOW, so the whole live turn is present;
        // every failure class still carries the original array unchanged.
        let original = history_then_live_turn(4);
        for (failed, what) in [
            (None, "daemon provider_context"),
            (Some(""), "provider context"),
            (Some(NEUROGRAPH_SURFACED_MARKER), "provider context"),
        ] {
            let outcome = apply_provider_result(&original, GateDecision::Compress, failed);
            let failure = outcome.failure.expect("every provider failure is reported");
            assert_eq!(failure.what, what);
            assert_eq!(outcome.messages, original, "{what}");
            assert!(!serde_json::to_string(&outcome.messages).unwrap().contains('…'));
        }
    }

    // Pith-rendered context whose substrate node text echoes a surfaced hook
    // block, the shape found in the CC checkpoint (Packet 177).
    const SURFACED_NODE: &str = "- Keyframe: {\"type\":\"hook_additional_context\",\"content\":[\"[NeuroGraph Surfaced Knowledge]\\n- bash: ls\"]}";
    // ... and one echoing a bare surfaced block.
    const SURFACED_BARE_NODE: &str = "- Keyframe: [NeuroGraph Surfaced Knowledge]\n- read: notes.md";

    // Pith's alert section carries bullets, not assemblies.
    const UNCERTAINTY: &str = "## Uncertainty and Conflicts\n- A connected learned assembly is marked conflict; treat it as unresolved until live evidence confirms it.";

    fn assembly(keyframe: &str) -> String {
        format!("### Connected assembly [learned from substrate; coherence: 0.8]\n{keyframe}\n- Sources: transcript")
    }

    #[test]
    fn rail_marked_assemblies_are_removed_whole_and_empty_sections_disappear() {
        let context = [
            "## Who I Am\n- identity".to_string(),
            format!(
                "## Learned Situation\n{}\n\n{}",
                assembly("- Keyframe: kept situation"),
                assembly(SURFACED_NODE)
            ),
            format!("## Learned Corrections and Failures\n{}", assembly(SURFACED_BARE_NODE)),
            UNCERTAINTY.to_string(),
        ]
        .join("\n\n");
        let (kept, removed) = strip_rail_marked_assemblies(&context).unwrap();
        assert_eq!(removed, 2);
        assert_eq!(
            kept,
            [
                "## Who I Am\n- identity".to_string(),
                format!("## Learned Situation\n{}", assembly("- Keyframe: kept situation")),
                UNCERTAINTY.to_string(),
            ]
            .join("\n\n")
        );
        assert!(!kept.contains(NEUROGRAPH_SURFACED_MARKER));
    }

    #[test]
    fn marked_assembly_goes_whole_across_raw_newlines_and_every_line_kind() {
        let marker = NEUROGRAPH_SURFACED_MARKER;
        for body in [
            // A real newline in node text; the marker sits on the continuation.
            format!("- Keyframe: first line\nsecond line {marker}"),
            // Heading-shaped node text after the marker must not survive.
            format!("- Keyframe: {marker}\n## Setup from an ingested doc\n### Step one\ntail"),
            // The marker only on a relation or sources line.
            format!("- Keyframe: plain\n- causes: {marker}"),
            format!("- Keyframe: plain\n- Sources: {marker}"),
        ] {
            let context = format!(
                "## Who I Am\n- identity\n\n## Learned Situation\n{}\n\n{}",
                assembly("- Keyframe: kept situation"),
                assembly(&body)
            );
            let (kept, removed) = strip_rail_marked_assemblies(&context).unwrap();
            assert_eq!(removed, 1, "{body}");
            assert_eq!(
                kept,
                format!(
                    "## Who I Am\n- identity\n\n## Learned Situation\n{}",
                    assembly("- Keyframe: kept situation")
                ),
                "{body}"
            );
        }
    }

    #[test]
    fn unmarked_context_passes_the_strip_byte_identical() {
        let context = format!("## Who I Am\n- identity\n\n## Learned Situation\n{}\n", assembly("- Keyframe: x"));
        assert_eq!(strip_rail_marked_assemblies(&context), Some((context.clone(), 0)));
    }

    #[test]
    fn rail_marker_outside_an_assembly_declines_the_context() {
        for marker in PROVIDER_RAIL_MARKERS {
            for context in [
                format!("## Who I Am\n- identity {marker}"),
                format!("{marker}\n\n## Who I Am\n- identity"),
                format!(
                    "## Who I Am\n- identity\n\n## Learned Situation {marker}\n{}",
                    assembly("- Keyframe: x")
                ),
            ] {
                assert_eq!(strip_rail_marked_assemblies(&context), None, "{context}");
            }
        }
    }

    #[test]
    fn provider_context_with_rail_marked_assembly_composes_one_marker() {
        let original = history_then_live_turn(4);
        for node in [SURFACED_NODE, SURFACED_BARE_NODE] {
            let context = format!(
                "## Who I Am\n- identity\n\n## Learned Situation\n{}\n\n{}",
                assembly("- Keyframe: kept situation"),
                assembly(node)
            );
            let outcome = apply_provider_result(&original, GateDecision::Compress, Some(&context));
            assert_eq!(outcome.failure, None, "{node}");
            assert_eq!(
                outcome.messages[0]["content"],
                format!(
                    "{NEUROGRAPH_SURFACED_MARKER}\n\n## Who I Am\n- identity\n\n## Learned Situation\n{}",
                    assembly("- Keyframe: kept situation")
                )
            );
            assert_eq!(count_marker(&outcome.messages, NEUROGRAPH_SURFACED_MARKER), 1);
            assert_no_history(&outcome.messages);
        }
    }

    #[test]
    fn provider_context_left_empty_by_the_strip_passes_the_original_through() {
        let original = history_then_live_turn(4);
        let context = format!(
            "## Learned Situation\n{}\n\n{}",
            assembly(SURFACED_NODE),
            assembly(SURFACED_BARE_NODE)
        );
        let outcome = apply_provider_result(&original, GateDecision::Compress, Some(&context));
        let failure = outcome.failure.expect("an emptied context is a failure");
        assert_eq!(failure.what, "provider context");
        assert_eq!(failure.why, "empty, oversized, or carrying a live rail marker");
        assert_eq!(outcome.messages, original);
        assert_eq!(outcome.stripped, 2);
    }

    #[test]
    fn rail_marker_in_identity_passes_the_original_through_naming_why() {
        let original = history_then_live_turn(4);
        for marker in PROVIDER_RAIL_MARKERS {
            let context = format!("## Who I Am\n- identity {marker}");
            let outcome =
                apply_provider_result(&original, GateDecision::Compress, Some(&context));
            let failure = outcome.failure.expect("identity is never silently cut");
            assert_eq!(failure.what, "provider context");
            assert_eq!(failure.why, "live rail marker outside a learned assembly");
            assert_eq!(outcome.messages, original);
        }
    }

    #[test]
    fn successful_pith_never_replays_history_on_warmup_or_gop() {
        let mut original = conversation(&["one", "two", "three", INCIDENT_TASK]);
        for i in 0..12 {
            original.push(json!({"role": "assistant", "content": format!("obsolete history {i}")}));
        }
        for legacy_decision in [GateDecision::FullPass, GateDecision::Compress] {
            let outcome = apply_provider_result(
                &original,
                legacy_decision,
                Some("## Who I Am\n- identity\n\n## Learned Situation\n- fresh"),
            );
            assert_eq!(outcome.failure, None);
            let out = outcome.messages;
            assert_eq!(out[1]["content"], INCIDENT_TASK);
            assert!(!serde_json::to_string(&out)
                .unwrap()
                .contains("obsolete history 0"));
        }
    }

    #[test]
    fn composing_messages_cannot_change_model_system_or_tools() {
        let original = json!({
            "model": "any-provider-model",
            "system": [{"type": "text", "text": "static system"}],
            "tools": [{"name": "Read", "input_schema": {"type": "object"}}],
            "messages": [
                {"role": "user", "content": "old"},
                {"role": "assistant", "content": "old reply"},
                {"role": "user", "content": INCIDENT_TASK}
            ]
        });
        let mut rewritten = original.clone();
        rewritten["messages"] = Value::Array(
            compose_provider_messages(
                original["messages"].as_array().unwrap(),
                "## Who I Am\n- model-neutral identity",
            )
            .unwrap(),
        );
        assert_eq!(rewritten["model"], original["model"]);
        assert_eq!(rewritten["system"], original["system"]);
        assert_eq!(rewritten["tools"], original["tools"]);
        assert!(!serde_json::to_string(&rewritten["messages"])
            .unwrap()
            .contains("old reply"));
    }

    fn missing_sock() -> String {
        format!("/tmp/minitid-test-no-daemon-{}.sock", std::process::id())
    }

    /// The bytes the proxy would forward, mirroring proxy()'s own choice:
    /// `body` when Pith rewrote it, otherwise the original inbound bytes.
    fn forwarded_bytes(rewrite: PithRewrite, original: &[u8]) -> Vec<u8> {
        rewrite.body.unwrap_or_else(|| original.to_vec())
    }

    /// Spawn a one-shot fake daemon on `sock` that answers one request with
    /// `response`.  The path is injected; no process env is mutated.
    fn spawn_fake_daemon(sock: String, response: Value) -> std::thread::JoinHandle<()> {
        use std::io::{BufRead, BufReader, Write};
        use std::os::unix::net::UnixListener;
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).expect("bind fake daemon socket");
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let clone = stream.try_clone().expect("clone fake daemon stream");
                let mut reader = BufReader::new(clone);
                let mut line = String::new();
                let _ = reader.read_line(&mut line);
                let mut body = serde_json::to_vec(&response).expect("encode fake response");
                body.push(b'\n');
                let _ = stream.write_all(&body);
                let _ = stream.flush();
            }
            let _ = std::fs::remove_file(&sock);
        })
    }

    fn daemon_response(context: &str, assemblies: u64) -> Value {
        json!({
            "ok": true,
            "state": if assemblies > 0 { "ok" } else { "empty" },
            "context": context,
            "source": "cc_neurograph_topology",
            "coherence": if assemblies > 0 { "shared" } else { "empty" },
            "anchors": [],
            "warnings": [],
            "assemblies": assemblies,
        })
    }

    #[tokio::test]
    async fn peninsula_daemon_absent_forwards_original_bytes_byte_identical() {
        // Live-condition regression guard (requirements-trace-001.md
        // PITH-16): daemon.sock absent.  Exec P309(1) restored pass-through:
        // the original request bytes go upstream byte-for-byte, history and
        // all.  The socket path is injected rather than read from
        // MINITID_PENINSULA_SOCK so no process-global env state is mutated.
        let reminder = json!({
            "role": "user",
            "content": "<system-reminder>\nSessionStart hook additional context: orientation\n</system-reminder>"
        });
        let mut messages = vec![reminder];
        messages.extend(history_then_live_turn(3));
        let request_body = body("daemon-absent-session", messages);
        let sessions = test_sessions();
        let inbound = serde_json::to_vec(&request_body).unwrap();

        let rewrite = rewrite_request_body(
            &inbound,
            &headers(None),
            &sessions,
            missing_sock(),
        )
        .await;
        let failure = rewrite.failure.clone().expect("daemon absence is reported");
        assert_eq!(failure.what, "daemon provider_context");
        assert!(failure.why.starts_with("daemon socket unavailable: "), "{}", failure.why);
        assert_eq!(rewrite.body, None, "a Pith failure forwards the original bytes");
        assert_eq!(forwarded_bytes(rewrite, &inbound), inbound);
    }

    #[tokio::test]
    async fn unusable_provider_context_forwards_original_bytes_byte_identical() {
        // A valid daemon response whose only assembly carries the surfaced
        // marker: the strip empties the context, so it is unusable.
        let sock = format!(
            "/tmp/minitid-test-unusable-context-{}.sock",
            std::process::id()
        );
        let context = format!(
            "## Learned Situation\n### Connected assembly [learned from substrate; coherence: 0.8]\n{NEUROGRAPH_SURFACED_MARKER}\n- Sources: transcript"
        );
        let daemon = spawn_fake_daemon(sock.clone(), daemon_response(&context, 1));

        let request_body = body("unusable-context-session", history_then_live_turn(3));
        let sessions = test_sessions();
        let inbound = serde_json::to_vec(&request_body).unwrap();
        let rewrite = rewrite_request_body(&inbound, &headers(None), &sessions, sock).await;
        let failure = rewrite.failure.clone().expect("an emptied context is a failure");
        assert_eq!(failure.what, "provider context");
        assert_eq!(rewrite.body, None, "a Pith failure forwards the original bytes");
        assert_eq!(forwarded_bytes(rewrite, &inbound), inbound);
        let _ = daemon.join();
    }

    #[tokio::test]
    async fn the_window_goes_to_the_daemon_and_its_conversation_part_reaches_the_review_record() {
        // KISS step 5 (shadow), end to end over a real socket: the request line carries the window in
        // order; the daemon's conversation part is kept on a SUCCESS and on a FAILED lookup; nothing of
        // it is in what is forwarded.
        use std::io::{BufRead, BufReader, Write};
        use std::os::unix::net::UnixListener;
        let conv = json!({"state": "ok", "text": "KISS-CONVERSATION-PART", "held": 2, "not_held": 1});
        for (case, lookup_ok) in [("ok", true), ("busy", false)] {
            let sock = format!("/tmp/minitid-test-window-{case}-{}.sock", std::process::id());
            let _ = std::fs::remove_file(&sock);
            let listener = UnixListener::bind(&sock).unwrap();
            let mut response = if lookup_ok {
                daemon_response("## Who I Am\n- identity", 1)
            } else {
                json!({"ok": true, "state": "unavailable", "context": "", "source": "cc_neurograph_topology",
                       "coherence": "unavailable", "anchors": [], "warnings": ["graph_busy"], "assemblies": 0})
            };
            response["conversation"] = conv.clone();
            let (tx, rx) = std::sync::mpsc::channel::<String>();
            let daemon = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut line = String::new();
                BufReader::new(stream.try_clone().unwrap()).read_line(&mut line).unwrap();
                tx.send(line).unwrap();
                let mut body = serde_json::to_vec(&response).unwrap();
                body.push(b'\n');
                stream.write_all(&body).unwrap();
            });
            let messages = history_then_live_turn(2);
            let expected_window = conversation_window(&messages);
            assert!(expected_window.len() >= 4, "{expected_window:?}");
            let request_body = body(&format!("window-{case}-session"), messages);
            let sessions = test_sessions();
            let inbound = serde_json::to_vec(&request_body).unwrap();
            let rewrite = rewrite_request_body(&inbound, &headers(None), &sessions, sock.clone()).await;
            daemon.join().unwrap();
            let _ = std::fs::remove_file(&sock);

            let asked: Value = serde_json::from_str(&rx.recv().unwrap()).unwrap();
            assert_eq!(asked["data"]["window"], json!(expected_window), "{case}: the window, in order");
            assert_eq!(asked["data"]["window"][0], json!({"who": "human", "text": "obsolete human turn one"}));

            assert_eq!(rewrite.failure.is_none(), lookup_ok, "{case}");
            let window = rewrite.window.clone().expect("a daemon call leaves a window record");
            assert_eq!(window["conversation"], conv, "{case}: the part is kept whatever the lookup said");
            assert_eq!(window["turns"].as_array().unwrap().len(), expected_window.len());
            assert!(window["daemon_ms"].is_u64());
            let record = review_record(1.0, false, request_path_class(&rewrite), 0, None, 9,
                                       rewrite.body.as_deref(), rewrite.failure.as_ref(), rewrite.window.as_ref());
            assert_eq!(record["window"]["conversation"]["text"], "KISS-CONVERSATION-PART");
            let forwarded = forwarded_bytes(rewrite, &inbound);
            assert!(!String::from_utf8_lossy(&forwarded).contains("KISS-CONVERSATION-PART"),
                    "{case}: shadow -- the part reaches no model");
        }
    }

    #[tokio::test]
    async fn composition_failure_forwards_original_bytes_byte_identical() {
        // A usable provider context, but the live tail carries an inseparable
        // surfaced marker, so composition fails.
        let sock = format!(
            "/tmp/minitid-test-compose-fail-{}.sock",
            std::process::id()
        );
        let daemon = spawn_fake_daemon(sock.clone(), daemon_response("## Who I Am\n- identity", 1));

        let mut messages = history_then_live_turn(3);
        messages.push(json!({
            "role": "user",
            "content": format!("Human quotation before {NEUROGRAPH_SURFACED_MARKER} must remain")
        }));
        let request_body = body("compose-failure-session", messages);
        let sessions = test_sessions();
        let inbound = serde_json::to_vec(&request_body).unwrap();
        let rewrite = rewrite_request_body(&inbound, &headers(None), &sessions, sock).await;
        let failure = rewrite.failure.clone().expect("composition failure is reported");
        assert_eq!(failure.what, "composition");
        assert_eq!(rewrite.body, None, "a Pith failure forwards the original bytes");
        assert_eq!(forwarded_bytes(rewrite, &inbound), inbound);
        let _ = daemon.join();
    }

    #[tokio::test]
    async fn client_quest_text_is_ordinary_content_passed_through_untouched() {
        // Card 7 passthrough allowlist: miniTID does not know what Quest is.
        // A Quest trail the client sent, even one that repeats its banner, is
        // not extracted, verified, cued or re-injected.  In the live tail it
        // goes upstream byte-for-byte; in history it is evicted like any
        // other history.
        let sock = format!(
            "/tmp/minitid-test-quest-passthrough-{}.sock",
            std::process::id()
        );
        let daemon = spawn_fake_daemon(sock.clone(), daemon_response("## Who I Am\n- identity", 1));
        let trail = "ACTIVE QUEST TRAIL for this session (injected by the Quest Tracker).\nfirst\nACTIVE QUEST TRAIL for this session (injected by the Quest Tracker).\nsecond";
        let reminder = format!(
            "<system-reminder>\nSessionStart hook additional context: {trail}\n</system-reminder>"
        );
        let current = json!({
            "role": "user",
            "content": [
                {"type": "text", "text": reminder},
                {"type": "text", "text": "live human instruction"}
            ]
        });
        let mut messages = vec![json!({"role": "user", "content": reminder.clone()})];
        messages.extend(history_then_live_turn(0));
        messages.push(json!({"role": "assistant", "content": "working"}));
        messages.push(current.clone());
        let request_body = body("quest-passthrough-session", messages);
        let sessions = test_sessions();
        let inbound = serde_json::to_vec(&request_body).unwrap();

        let rewrite = rewrite_request_body(&inbound, &headers(None), &sessions, sock).await;
        assert_eq!(rewrite.failure, None, "client Quest text is not a failure");
        let forwarded: Value = serde_json::from_slice(&rewrite.body.expect("Pith rewrote")).unwrap();
        let out = forwarded["messages"].as_array().unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[1], current, "the live tail carries the trail byte-for-byte");
        // Once, not twice: the history copy is evicted, nothing is re-injected.
        let escaped = serde_json::to_string(trail).unwrap();
        let escaped = &escaped[1..escaped.len() - 1];
        assert_eq!(serde_json::to_string(out).unwrap().matches(escaped).count(), 1);
        assert_no_history(out);
        let _ = daemon.join();
    }

    #[tokio::test]
    async fn counts_line_reports_failure_counts_without_text() {
        // Daemon absent: 13 messages with three human turns arrive and, under
        // Exec P309(1) pass-through, the same bytes leave.  No text, header or
        // session identity is logged.
        let request_body = body("counts-failure-session", history_then_live_turn(4));
        let original = serde_json::to_vec(&request_body).unwrap();
        let rewrite = rewrite_request_body(
            &original,
            &headers(Some("counts-agent")),
            &test_sessions(),
            missing_sock(),
        )
        .await;
        assert_eq!(rewrite.body, None, "a Pith failure forwards the original bytes");
        let forwarded = original.clone();
        let failure = rewrite.failure.as_ref().expect("the daemon is absent");
        let line = request_counts_line(
            request_path_class(&rewrite),
            rewrite.stripped,
            &original,
            &forwarded,
            (0, 0),
        );
        assert_eq!(
            line,
            format!(
                "miniTID request path=failure msgs_in=13 msgs_out=13 bytes_in={} bytes_out={} human_turns_out=3 stripped=0 failure_deposits_lost=0 turn_deposits_lost=0",
                original.len(),
                forwarded.len()
            )
        );
        assert!(failure.why.contains("daemon socket unavailable"));
        for leaked in [
            "obsolete",
            "bounded source-and-runtime analyst",
            "tool output",
            "Pith unavailable",
            "counts-failure-session",
            "counts-agent",
            failure.what,
            failure.why.as_str(),
            "daemon socket unavailable",
        ] {
            assert!(!line.contains(leaked), "counts line leaked: {leaked}");
        }
    }

    #[test]
    fn counts_line_counts_one_human_turn_on_pith_context() {
        // The fresh context message carries the surfaced marker, so only the
        // live human turn counts.
        let messages = history_then_live_turn(4);
        let out = compose_provider_messages(&messages, "fresh topology context")
            .expect("usable context composes");
        let original = serde_json::to_vec(&json!({"messages": messages})).unwrap();
        let forwarded = serde_json::to_vec(&json!({"messages": out})).unwrap();
        let line = request_counts_line("pith", 0, &original, &forwarded, (0, 0));
        assert!(line.contains(" msgs_in=13 msgs_out=10 "), "{line}");
        assert!(line.ends_with(" human_turns_out=1 stripped=0 failure_deposits_lost=0 turn_deposits_lost=0"), "{line}");
    }

    #[test]
    fn counts_line_reports_assemblies_stripped_for_the_rail_marker() {
        let messages = history_then_live_turn(4);
        let original = serde_json::to_vec(&json!({"messages": messages})).unwrap();
        let context = format!(
            "## Who I Am\n- identity\n\n## Learned Situation\n{}\n\n{}\n\n{}",
            assembly("- Keyframe: kept situation"),
            assembly(SURFACED_NODE),
            assembly(SURFACED_BARE_NODE)
        );
        let outcome = apply_provider_result(&messages, GateDecision::Compress, Some(&context));
        assert_eq!((outcome.failure.as_ref(), outcome.stripped), (None, 2));
        let forwarded = serde_json::to_vec(&json!({"messages": outcome.messages})).unwrap();
        let line = request_counts_line("pith", outcome.stripped, &original, &forwarded, (0, 0));
        assert!(line.ends_with(" human_turns_out=1 stripped=2 failure_deposits_lost=0 turn_deposits_lost=0"), "{line}");
        assert!(!line.contains("Keyframe") && !line.contains("read: notes.md"), "{line}");

        // A context the strip empties is a failure that still reports the count.
        let emptied = format!("## Learned Situation\n{}", assembly(SURFACED_BARE_NODE));
        let outcome = apply_provider_result(&messages, GateDecision::Compress, Some(&emptied));
        assert!(outcome.failure.is_some());
        assert_eq!(outcome.stripped, 1);
    }

    #[test]
    fn counts_line_shows_unchanged_bodies_as_they_are() {
        // Compaction forwards the original bytes, so its replayed human turns
        // are visible in the count; an unparsable body counts zero messages.
        let original = serde_json::to_vec(&json!({"messages": history_then_live_turn(4)})).unwrap();
        let line = request_counts_line("compaction", 0, &original, &original, (0, 0));
        assert!(line.contains("path=compaction msgs_in=13 msgs_out=13 "), "{line}");
        assert!(line.ends_with(" human_turns_out=3 stripped=0 failure_deposits_lost=0 turn_deposits_lost=0"), "{line}");
        assert_eq!(
            request_counts_line("unparsable", 0, b"not json", b"not json", (0, 0)),
            "miniTID request path=unparsable msgs_in=0 msgs_out=0 bytes_in=8 bytes_out=8 human_turns_out=0 stripped=0 failure_deposits_lost=0 turn_deposits_lost=0"
        );
    }

    #[test]
    fn request_path_class_names_each_rewrite_outcome() {
        let failure = || Some(PithFailure::new("request body", "no messages array"));
        let class = |body: Option<Vec<u8>>, failure: Option<PithFailure>| {
            request_path_class(&PithRewrite {
                body,
                failure,
                stripped: 0,
                window: None,
            })
        };
        assert_eq!(class(Some(Vec::new()), None), "pith");
        // rewrite_request_body never builds this (#715); if it ever did, the
        // failure would still be named a failure, never a Pith success.
        assert_eq!(class(Some(Vec::new()), failure()), "failure");
        assert_eq!(class(None, None), "compaction");
        assert_eq!(class(None, failure()), "unparsable");
    }

    #[tokio::test]
    async fn daemon_provider_context_reports_why_when_socket_absent() {
        // Isolates the socket layer itself: connect() failure must surface as
        // an Err naming the cause within the function's own bounded timeout,
        // not hang or panic.
        let (out, conversation) = daemon_provider_context(
            "some current instruction".to_string(),
            Vec::new(),
            missing_sock(),
        )
        .await;
        assert_eq!(conversation, None);
        let why = out.expect_err("an absent socket is an error");
        assert!(why.starts_with("daemon socket unavailable: "), "{why}");
    }

    #[tokio::test]
    async fn warmup_forwards_original_bytes_when_daemon_absent() {
        // Warmup (FullPass) is a cadence decision, not a passthrough exception:
        // when the daemon is absent the original request bytes are forwarded
        // unchanged under Exec P309(1) pass-through.
        let request_body = body("warmup-session", history_then_live_turn(2));
        let sessions = test_sessions();
        let inbound = serde_json::to_vec(&request_body).unwrap();

        let rewrite = rewrite_request_body(
            &inbound,
            &headers(None),
            &sessions,
            missing_sock(),
        )
        .await;
        assert!(rewrite.failure.is_some());
        assert_eq!(rewrite.body, None);
        assert_eq!(forwarded_bytes(rewrite, &inbound), inbound);
        assert_eq!(
            gate_decision_for_body(&request_body, &headers(None), &sessions),
            Some(GateDecision::FullPass)
        );
    }

    #[tokio::test]
    async fn gate_precondition_failures_forward_original_bytes_not_history() {
        // No request identity: metadata absent.  Shared state stays untouched.
        let sessions = test_sessions();
        let no_identity = json!({"messages": history_then_live_turn(2)});
        let inbound = serde_json::to_vec(&no_identity).unwrap();
        let rewrite = rewrite_request_body(
            &inbound,
            &headers(None),
            &sessions,
            missing_sock(),
        )
        .await;
        let failure = rewrite.failure.clone().expect("missing identity is reported");
        assert_eq!(failure.what, "session identity");
        assert_eq!(rewrite.body, None);
        assert_eq!(forwarded_bytes(rewrite, &inbound), inbound);
        assert!(sessions.lock().unwrap().entries.is_empty());

        // Poisoned cadence lock.
        let poisoned = test_sessions();
        let _ = std::panic::catch_unwind(|| {
            let _guard = poisoned.lock().unwrap();
            panic!("poison cadence state for regression coverage");
        });
        let inbound =
            serde_json::to_vec(&body("poisoned-session", history_then_live_turn(2))).unwrap();
        let rewrite = rewrite_request_body(
            &inbound,
            &headers(None),
            &poisoned,
            missing_sock(),
        )
        .await;
        let failure = rewrite.failure.clone().expect("poisoned lock is reported");
        assert_eq!(
            failure,
            PithFailure::new("gate decision", "session cadence lock poisoned")
        );
        assert_eq!(rewrite.body, None);
        assert_eq!(forwarded_bytes(rewrite, &inbound), inbound);

        // No genuine human turn at all: the original bytes still go upstream.
        let harness_only = body(
            "harness-only-session",
            vec![json!({"role": "user", "content": "<system-reminder>\nharness only\n</system-reminder>"})],
        );
        let inbound = serde_json::to_vec(&harness_only).unwrap();
        let rewrite = rewrite_request_body(
            &inbound,
            &headers(None),
            &test_sessions(),
            missing_sock(),
        )
        .await;
        let failure = rewrite.failure.clone().expect("no human turn is reported");
        assert_eq!(
            failure,
            PithFailure::new("gate decision", "request carries no genuine human turn")
        );
        assert_eq!(rewrite.body, None);
        assert_eq!(forwarded_bytes(rewrite, &inbound), inbound);
    }

    #[tokio::test]
    async fn unparsable_bodies_forward_bytes_and_report_failure() {
        // Nothing here can be rewritten (no message array): the bytes go
        // upstream unchanged, never a 4xx, and the failure is reported for a
        // raw deposit.
        let sessions = test_sessions();
        let rewrite =
            rewrite_request_body(b"not json", &headers(None), &sessions, missing_sock()).await;
        assert_eq!(rewrite.body, None);
        let failure = rewrite.failure.expect("parse failure is reported");
        assert_eq!(failure.what, "request body");
        assert!(failure.why.starts_with("not valid JSON: "), "{}", failure.why);

        let no_messages = json!({"model": "m", "metadata": {"user_id": "{}"}});
        let rewrite = rewrite_request_body(
            &serde_json::to_vec(&no_messages).unwrap(),
            &headers(None),
            &sessions,
            missing_sock(),
        )
        .await;
        assert_eq!(
            rewrite,
            PithRewrite {
                body: None,
                failure: Some(PithFailure::new("request body", "no messages array")),
                stripped: 0,
                window: None,
            }
        );
        assert!(sessions.lock().unwrap().entries.is_empty());
    }

    #[tokio::test]
    async fn compaction_request_is_exempt_forwarded_unchanged_without_deposit() {
        // Claude's native summarization call carries full history by design.
        // It is not a Pith failure: forward unchanged, deposit nothing.
        let sessions = test_sessions();
        let request_body = body("compaction-session", history_then_live_turn(2));
        let mut compaction_headers = headers(None);
        compaction_headers.insert("x-cc-compaction-request", "1".parse().unwrap());
        let rewrite = rewrite_request_body(
            &serde_json::to_vec(&request_body).unwrap(),
            &compaction_headers,
            &sessions,
            missing_sock(),
        )
        .await;
        assert_eq!(
            rewrite,
            PithRewrite {
                body: None,
                failure: None,
                stripped: 0,
                window: None,
            }
        );

        let mut messages = history_then_live_turn(2);
        messages.push(json!({"role": "assistant", "content": "working"}));
        messages.push(json!({
            "role": "user",
            "content": format!("{CLAUDE_COMPACTION_PROMPT_PREFIX} summarize the conversation")
        }));
        let rewrite = rewrite_request_body(
            &serde_json::to_vec(&body("compaction-session", messages)).unwrap(),
            &headers(None),
            &sessions,
            missing_sock(),
        )
        .await;
        assert_eq!(
            rewrite,
            PithRewrite {
                body: None,
                failure: None,
                stripped: 0,
                window: None,
            }
        );
        assert!(sessions.lock().unwrap().entries.is_empty());
    }

    #[test]
    fn failure_deposit_text_is_raw_and_unbounded() {
        // The notice renderer is gone with the envelope; the raw deposit text
        // keeps the full why, newlines and all (LAW 7).
        let why = format!("line one\nline two {}", "x".repeat(500));
        let failure = PithFailure::new("daemon provider_context", why.clone());
        assert_eq!(
            failure.deposit_text(),
            format!("miniTID Pith peninsula failed: daemon provider_context: {why}")
        );
    }

    #[test]
    fn unwritable_pith_failure_deposit_is_counted_and_named() {
        // #714 (Card 7 Test 3): neither discard site may lose a deposit
        // silently.  The directory cannot be created when its parent is a
        // file; the tract cannot be written when its path is a directory.
        // Each loss is counted on its own path-class counter, which the
        // counts line names; no abort, no reroute.
        let dir = std::env::temp_dir().join(format!("minitid_lost_deposit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let blocker = dir.join("not_a_dir");
        std::fs::write(&blocker, b"file").unwrap();
        let no_dir = blocker.join("cc_gateway").join("turns.tract");
        let tract_is_dir = dir.join("turns.tract");
        std::fs::create_dir_all(&tract_is_dir).unwrap();
        let failure = PithFailure::new("daemon provider_context", "daemon socket unavailable: gone");

        let lost = AtomicU64::new(0);
        for path in [&no_dir, &tract_is_dir] {
            let result = deposit_pith_failure(path.to_str().unwrap(), &failure);
            assert!(result.is_err(), "{}", path.display());
            count_lost_deposit(result, &lost);
        }
        assert_eq!(lost.load(Ordering::Relaxed), 2);
        let line = request_counts_line("failure", 0, b"not json", b"not json", (2, 0));
        assert!(line.ends_with(" failure_deposits_lost=2 turn_deposits_lost=0"), "{line}");

        // A written deposit is not counted.
        count_lost_deposit(Ok(()), &lost);
        assert_eq!(lost.load(Ordering::Relaxed), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unwritable_turn_frames_are_named_and_the_assistant_loss_counted() {
        // Card 9 merge (#714 + #1173): a user frame that cannot be written is
        // returned to the caller (settle_user_deposit releases its claim, so the
        // prompt is re-deposited -- not a loss); an assistant frame that cannot
        // be written is a definite loss and counts on TURN_DEPOSITS_LOST.  The
        // counter is injected so the count is exact.
        let dir = std::env::temp_dir().join(format!("minitid_lost_turn_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let blocker = dir.join("not_a_dir");
        std::fs::write(&blocker, b"file").unwrap();
        let no_dir = blocker.join("cc_gateway").join("turns.tract");
        let tract_is_dir = dir.join("turns.tract");
        std::fs::create_dir_all(&tract_is_dir).unwrap();

        let lost = AtomicU64::new(0);
        for path in [&no_dir, &tract_is_dir] {
            let user = deposit_turn_at(
                path.to_str().unwrap(),
                Some("a human turn".to_string()),
                "an assistant reply".to_string(),
                &lost,
            );
            assert!(matches!(user, Some(Err(_))), "{}", path.display());
        }
        assert_eq!(lost.load(Ordering::Relaxed), 2, "one lost answer per turn");

        // Nothing to write is neither a user result nor a loss.
        assert!(deposit_turn_at(tract_is_dir.to_str().unwrap(), None, "  ".to_string(), &lost).is_none());
        assert_eq!(lost.load(Ordering::Relaxed), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_released_claim_is_counted_and_a_written_one_is_not() {
        // Card 9 merge: #1173 releases the claim of a user frame that failed to
        // write (the prompt is re-deposited by the next request of the turn);
        // the release is named on the counts line via USER_CLAIMS_RELEASED.
        let tracker = Mutex::new(UserDepositTracker::new(DEFAULT_SESSION_CAPACITY));
        let decision = tracker.lock().unwrap().claim_session("k".into(), [7u8; 32], 1);
        assert!(matches!(decision, UserDeposit::Deposit(_)));
        let (released, lost) = (AtomicU64::new(0), AtomicU64::new(0));
        let c = LossCounters { released: &released, lost: &lost };
        let failed: std::io::Result<()> = Err(std::io::Error::other("disk full"));
        assert!(settle_user_deposit_counted(&tracker, Some(&decision), Some(&failed), &c));
        assert_eq!((released.load(Ordering::Relaxed), lost.load(Ordering::Relaxed)), (1, 0));
        // The released key deposits again on its next request.
        let again = tracker.lock().unwrap().claim_session("k".into(), [7u8; 32], 1);
        assert!(matches!(again, UserDeposit::Deposit(_)), "released, so the prompt is not lost");
        // A written frame releases nothing.
        assert!(!settle_user_deposit_counted(&tracker, Some(&again), Some(&Ok(())), &c));
        assert_eq!((released.load(Ordering::Relaxed), lost.load(Ordering::Relaxed)), (1, 0));
        // Grok finding 1: a release that cannot undo its claim (a newer claim holds
        // the key) is a lost prompt, not a deferred one.
        let newer = tracker.lock().unwrap().claim_session("k".into(), [8u8; 32], 2);
        assert!(matches!(newer, UserDeposit::Deposit(_)));
        assert!(!settle_user_deposit_counted(&tracker, Some(&again), Some(&failed), &c));
        assert_eq!((released.load(Ordering::Relaxed), lost.load(Ordering::Relaxed)), (1, 1));
        // A poisoned tracker lock cannot undo the claim, but the prompt is not lost.
        let poisoned = Mutex::new(UserDepositTracker::new(1));
        let d = poisoned.lock().unwrap().claim_session("p".into(), [1u8; 32], 1);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = poisoned.lock().unwrap();
            panic!("poison");
        }));
        // LE re-check N1: a poisoned lock makes requests deposit untracked, so deferred.
        assert!(!settle_user_deposit_counted(&poisoned, Some(&d), Some(&failed), &c));
        assert_eq!((released.load(Ordering::Relaxed), lost.load(Ordering::Relaxed)), (2, 1));
    }

    #[tokio::test]
    async fn a_dead_accumulator_on_a_turn_is_one_lost_answer() {
        // #717 path 1 through the helper proxy() uses, with real JoinErrors.
        let lost = AtomicU64::new(0);
        let panicked = tokio::spawn(async { panic!("accumulator panicked") });
        assert!(await_accumulator(panicked, true, &lost).await.is_none());
        assert_eq!(lost.load(Ordering::Relaxed), 1, "panic");
        let cancelled = tokio::spawn(async {
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
            Vec::new()
        });
        cancelled.abort();
        assert!(await_accumulator(cancelled, true, &lost).await.is_none());
        assert_eq!(lost.load(Ordering::Relaxed), 2, "cancellation");
        let not_a_turn = tokio::spawn(async { panic!("accumulator panicked") });
        assert!(await_accumulator(not_a_turn, false, &lost).await.is_none());
        assert_eq!(lost.load(Ordering::Relaxed), 2, "a non-/v1/messages request carries no turn");
        let finished = tokio::spawn(async { b"ok".to_vec() });
        assert_eq!(await_accumulator(finished, true, &lost).await.as_deref(), Some(&b"ok"[..]));
        assert_eq!(lost.load(Ordering::Relaxed), 2, "a finished accumulator is not a loss");
    }

    #[test]
    fn a_released_prompt_is_settled_lost_only_when_its_turn_moves_on() {
        // LE finding 1 / re-check N2-N3: a released claim is re-deposited by the
        // next request of the SAME turn; if the session's next claim is a new
        // turn, the released prompt was never written and is one named loss.
        let mut t = UserDepositTracker::new(DEFAULT_SESSION_CAPACITY);
        let turn1 = [1u8; 32];
        let turn2 = [2u8; 32];
        let first = t.claim_session("a".into(), turn1, 1);
        if let UserDeposit::Deposit(c) = &first { assert!(t.release(c)) } else { panic!("{first:?}") }
        assert!(matches!(t.claim_session("a".into(), turn1, 1), UserDeposit::Deposit(_)));
        assert!(t.take_settled().is_empty(), "re-deposited by the same turn");
        let next = t.claim_session("b".into(), turn1, 1);
        if let UserDeposit::Deposit(c) = &next { assert!(t.release(c)) } else { panic!("{next:?}") }
        assert!(matches!(t.claim_session("b".into(), turn2, 2), UserDeposit::Deposit(_)));
        let settled = t.take_settled();
        assert_eq!(settled.len(), 1, "the turn moved on");
        assert_eq!(settled[0].0, "b");
        assert!(t.take_settled().is_empty(), "taken once");
        let lost = AtomicU64::new(0);
        publish_settled(settled, &lost);
        assert_eq!(lost.load(Ordering::Relaxed), 1, "published = counted");

        // N3: eviction settles nothing (the evicted key's retry still deposits).  Grok final F2: the key
        // must still be in `sessions` when evicted, so its released claim needs a prior mark (prev Some).
        let mut small = UserDepositTracker::new(1);
        assert!(matches!(small.claim_session("c".into(), turn1, 1), UserDeposit::Deposit(_)));
        let c2 = small.claim_session("c".into(), turn2, 2);
        if let UserDeposit::Deposit(c) = &c2 { assert!(small.release(c)) } else { panic!("{c2:?}") }
        assert!(small.sessions.contains_key("c") && small.deferred.contains_key("c"), "released, still tracked");
        assert!(matches!(small.claim_session("d".into(), turn1, 1), UserDeposit::Deposit(_)));
        assert!(!small.sessions.contains_key("c"), "c was evicted");
        assert!(small.take_settled().is_empty(), "eviction is not a presumed loss");
        assert!(matches!(small.claim_session("c".into(), turn2, 2), UserDeposit::Deposit(_)), "c re-deposits");
        assert!(small.take_settled().is_empty(), "the same turn re-deposited: no loss");
        // ... only a full deferred list presumes its OLDEST pending prompt lost.
        let mut tiny = UserDepositTracker::new(1);
        let e = tiny.claim_session("e".into(), turn1, 1);
        if let UserDeposit::Deposit(c) = &e { assert!(tiny.release(c)) } else { panic!("{e:?}") }
        let f = tiny.claim_session("f".into(), turn1, 1);
        if let UserDeposit::Deposit(c) = &f { assert!(tiny.release(c)) } else { panic!("{f:?}") }
        let over = tiny.take_settled();
        assert_eq!(over.len(), 1);
        assert_eq!(over[0].0, "e", "the oldest goes first");
        assert!(over[0].1.starts_with("presumed lost"));
    }

    #[test]
    fn a_failed_user_frame_with_the_tracker_off_is_deferred() {
        // LE re-check N1: tracker off (Untracked) deposits on every request, so the
        // turn's next request writes the prompt: deferred (released=), not lost.
        let tracker = Mutex::new(UserDepositTracker::new(DEFAULT_SESSION_CAPACITY));
        let (released, lost) = (AtomicU64::new(0), AtomicU64::new(0));
        let c = LossCounters { released: &released, lost: &lost };
        let failed: std::io::Result<()> = Err(std::io::Error::other("disk full"));
        assert!(!settle_user_deposit_counted(&tracker, Some(&UserDeposit::Untracked), Some(&failed), &c));
        assert_eq!((released.load(Ordering::Relaxed), lost.load(Ordering::Relaxed)), (1, 0));
    }

    #[test]
    fn a_not_fresh_answer_names_the_daemons_state_and_warnings() {
        let busy = br#"{"ok":false,"state":"unavailable","warnings":["graph_busy"],"assemblies":0}"#;
        assert_eq!(
            not_fresh_reason(busy),
            "daemon response was not a fresh provider_context envelope: state=unavailable warnings=graph_busy"
        );
        assert!(not_fresh_reason(b"nope").ends_with("(unparsable)"));
        assert!(not_fresh_reason(br#"{"ok":false}"#).ends_with("state=? warnings="));
    }

    #[test]
    fn live_limits_are_unchanged_and_shadow_uses_its_own() {
        let live = PithDaemon::from("/x.sock".to_string());
        assert_eq!((live.read.as_millis(), live.total.as_millis()), (1500, 2000));
        let shadow = PithDaemon::shadow("/x.sock".to_string(), 15_000);
        assert_eq!((shadow.read.as_millis(), shadow.total.as_millis()), (15_000, 15_000));
        assert_eq!(configured_pith_shadow_timeout_ms(None), 15_000);
        assert_eq!(configured_pith_shadow_timeout_ms(Some("x")), 15_000);
        assert_eq!(configured_pith_shadow_timeout_ms(Some("10")), 6_000, "never below the daemon's 5 s wait");
        assert!(!live.hold_worker && shadow.hold_worker);
        assert_eq!(configured_pith_shadow_min_interval_ms(None), 30_000);
        assert_eq!(configured_pith_shadow_min_interval_ms(Some("0")), 0);
        assert_eq!(configured_pith_shadow_min_interval_ms(Some("99999999")), 3_600_000);
        assert_eq!(configured_pith_shadow_timeout_ms(Some("999999")), 120_000, "clamped down");
        assert_eq!(configured_pith_shadow_timeout_ms(Some(" 30000 ")), 30_000);
    }

    #[tokio::test]
    async fn a_daemon_that_never_answers_is_cut_off_at_the_given_limit() {
        // The 2026-10-29 canary: the daemon held the request past miniTID's limit.
        // The limit must be the one passed in, live or shadow.
        use std::os::unix::net::UnixListener;
        let sock = format!("/tmp/minitid-test-silent-{}.sock", std::process::id());
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();
        let hold = std::thread::spawn(move || {
            let held = listener.accept().map(|(s, _)| s);
            std::thread::sleep(std::time::Duration::from_millis(1500));
            drop(held);
        });
        let daemon = PithDaemon {
            sock: sock.clone(),
            read: std::time::Duration::from_millis(5_000),
            total: std::time::Duration::from_millis(300),
            hold_worker: false,
        };
        let t = std::time::Instant::now();
        let err = daemon_provider_context("hi".into(), Vec::new(), daemon).await.0.unwrap_err();
        assert!(t.elapsed() < std::time::Duration::from_millis(1_000), "{:?}", t.elapsed());
        assert_eq!(err, "daemon did not answer within 300 ms");
        hold.join().unwrap();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn one_shadow_pass_at_a_time_and_spaced() {
        let gate: &'static ShadowGate = Box::leak(Box::new(ShadowGate::new()));
        let slot = gate.try_start(1_000, 0).expect("free");
        assert!(gate.try_start(1_001, 0).err().unwrap().starts_with("in flight"));
        drop(slot);
        assert!(gate.try_start(1_002, 0).is_ok(), "dropping the slot frees it (spacing 0)");
        let gate2: &'static ShadowGate = Box::leak(Box::new(ShadowGate::new()));
        drop(gate2.try_start(10_000, 30_000).expect("first start"));
        assert!(gate2.try_start(39_999, 30_000).err().unwrap().starts_with("spacing"));
        assert!(gate2.try_start(40_000, 30_000).is_ok(), "the interval has passed");
        // Grok final F1: a reading before the last start never sticks the gate.
        let gate3: &'static ShadowGate = Box::leak(Box::new(ShadowGate::new()));
        drop(gate3.try_start(50_000, 30_000).expect("first"));
        assert!(gate3.try_start(49_999, 30_000).is_ok(), "an earlier reading counts as elapsed");
    }

    #[tokio::test]
    async fn shadow_returns_at_once_and_holds_the_slot_until_the_worker_ends() {
        // LE re-check N4/N7: with a daemon that accepts and never answers, shadow
        // returns immediately; the slot stays held past miniTID's own timeout
        // until the socket worker ends; a request meanwhile is skipped.
        use std::os::unix::net::UnixListener;
        let dir = std::env::temp_dir().join(format!("minitid_shadow_hold_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("d.sock").to_str().unwrap().to_string();
        let listener = UnixListener::bind(&sock).unwrap();
        let hold = std::thread::spawn(move || {
            let held = listener.accept().map(|(s, _)| s);
            std::thread::sleep(std::time::Duration::from_millis(900));
            drop(held);
        });
        let state = Arc::new(AppState {
            client: Client::builder().build().unwrap(),
            sessions: Mutex::new(SessionStore::new(DEFAULT_SESSION_CAPACITY)),
            user_deposits: Mutex::new(UserDepositTracker::new(DEFAULT_SESSION_CAPACITY)),
            upstream_fallback: "http://127.0.0.1:9".to_string(),
        });
        let gate: &'static ShadowGate = Box::leak(Box::new(ShadowGate::new()));
        let daemon = PithDaemon {
            sock,
            read: std::time::Duration::from_millis(5_000),
            total: std::time::Duration::from_millis(200),
            hold_worker: true,
        };
        let tract = dir.join("t.tract").to_str().unwrap().to_string();
        let inbound = axum::body::Bytes::from(serde_json::to_vec(&body("hold", history_then_live_turn(1))).unwrap());
        let t = std::time::Instant::now();
        shadow_pith_with(Arc::clone(&state), inbound.clone(), headers(None), daemon.clone(), tract.clone(), gate, 0, 1);
        assert!(t.elapsed() < std::time::Duration::from_millis(50), "shadow never waits: {:?}", t.elapsed());
        tokio::time::sleep(std::time::Duration::from_millis(500)).await; // past the 200 ms timeout
        assert!(gate.in_flight.load(Ordering::Acquire), "held while the worker still waits on the daemon");
        shadow_pith_with(Arc::clone(&state), inbound, headers(None), daemon, tract.clone(), gate, 0, 2);
        assert_eq!(gate.skipped.load(Ordering::Relaxed), 1, "a request meanwhile is skipped");
        hold.join().unwrap();
        for _ in 0..200 {
            if !gate.in_flight.load(Ordering::Acquire) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(!gate.in_flight.load(Ordering::Acquire), "freed once the worker ended");
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(!std::path::Path::new(&tract).exists(), "shadow writes nothing to the tract (Josh 2026-10-29)");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn live_mode_still_deposits_a_pith_failure_raw_and_shadow_does_not() {
        let dir = std::env::temp_dir().join(format!("minitid_live_fail_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = Arc::new(AppState {
            client: Client::builder().build().unwrap(),
            sessions: Mutex::new(SessionStore::new(DEFAULT_SESSION_CAPACITY)),
            user_deposits: Mutex::new(UserDepositTracker::new(DEFAULT_SESSION_CAPACITY)),
            upstream_fallback: "http://127.0.0.1:9".to_string(),
        });
        let inbound = axum::body::Bytes::from(serde_json::to_vec(&body("live-fail", history_then_live_turn(1))).unwrap());
        for (zero_replay, name) in [(true, "live.tract"), (false, "shadow.tract")] {
            let tract = dir.join(name).to_str().unwrap().to_string();
            let fwd = pith_pass(Arc::clone(&state), inbound.clone(), headers(None), zero_replay,
                                PithDaemon::from(missing_sock()), tract.clone()).await;
            assert_eq!(fwd, inbound, "a failure forwards the original in both modes");
            let mut exists = false;
            for _ in 0..100 {
                exists = std::path::Path::new(&tract).exists();
                if exists { break; }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            assert_eq!(exists, zero_replay, "{name}: only live mode deposits the failure");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn zero_replay_switch_is_off_unless_exactly_one() {
        assert!(!configured_pith_zero_replay(None));
        for off in ["", "0", "true", "yes", "on", " 2 "] {
            assert!(!configured_pith_zero_replay(Some(off)), "{off:?}");
        }
        assert!(configured_pith_zero_replay(Some("1")));
        assert!(configured_pith_zero_replay(Some(" 1 ")));
    }

    #[test]
    fn shadow_forwards_the_original_and_live_forwards_the_composition() {
        let original = axum::body::Bytes::from_static(b"{\"messages\":[1,2,3]}");
        let composed = axum::body::Bytes::from_static(b"{\"messages\":[9]}");
        assert_eq!(select_forwarded(Some(&composed), original.clone(), false), original);
        assert_eq!(select_forwarded(Some(&composed), original.clone(), true), composed);
        // A Pith failure has no composition: both modes forward the original.
        assert_eq!(select_forwarded(None, original.clone(), true), original);
        assert_eq!(select_forwarded(None, original.clone(), false), original);
    }

    #[tokio::test]
    async fn shadow_mode_forwards_original_bytes_while_pith_composes() {
        // End to end over a real rewrite: the fake daemon answers, Pith composes
        // a request that drops the history, and shadow mode still forwards the
        // inbound bytes unchanged; live mode forwards the composition.
        let sock = format!("/tmp/minitid-test-shadow-{}.sock", std::process::id());
        let daemon = spawn_fake_daemon(sock.clone(), daemon_response("fresh context", 2));
        let request_body = body("shadow-session", history_then_live_turn(3));
        let inbound = serde_json::to_vec(&request_body).unwrap();
        let rewrite = rewrite_request_body(&inbound, &headers(None), &test_sessions(), sock).await;
        daemon.join().unwrap();
        let composed: Option<axum::body::Bytes> = rewrite.body.map(Into::into);
        let composed_ref = composed.as_ref().expect("Pith composed a request");
        assert_ne!(composed_ref.as_ref(), inbound.as_slice(), "the composition differs");
        let original = axum::body::Bytes::from(inbound.clone());
        assert_eq!(select_forwarded(composed.as_ref(), original.clone(), false).as_ref(), inbound.as_slice());
        assert_eq!(select_forwarded(composed.as_ref(), original, true), composed_ref.clone());
    }

    #[test]
    fn review_dir_is_off_when_unset_or_blank() {
        assert_eq!(configured_pith_review_dir(None), None);
        assert_eq!(configured_pith_review_dir(Some("   ")), None);
        assert_eq!(configured_pith_review_dir(Some(" /x/y ")).as_deref(), Some("/x/y"));
    }

    #[test]
    fn utc_day_matches_known_dates() {
        assert_eq!(utc_yyyymmdd(0), "19700101");
        assert_eq!(utc_yyyymmdd(951_782_400), "20000229"); // leap day
        assert_eq!(utc_yyyymmdd(1_793_318_399), "20261029"); // 2026-10-29 23:59:59Z
        assert_eq!(utc_yyyymmdd(1_793_318_400), "20261030"); // 2026-10-30 00:00:00Z
    }

    #[test]
    fn review_record_keeps_the_composition_or_the_failure_raw() {
        let composed = serde_json::to_vec(&json!({"model": "m", "messages": [{"role": "user", "content": "x"}]})).unwrap();
        let window = json!({"turns": [["h", 3, "aabbccdd"]], "bytes": 40, "daemon_ms": 12, "conversation": null});
        let ok = review_record(1.5, false, "pith", 2, Some("sess"), 7, Some(&composed), None, Some(&window));
        assert_eq!(ok["window"], window);
        assert_eq!(ok["mode"], "shadow");
        assert_eq!(ok["path"], "pith");
        assert_eq!(ok["stripped"], 2);
        assert_eq!(ok["msgs_in"], 7);
        assert_eq!(ok["composed_messages"], json!([{"role": "user", "content": "x"}]));
        assert!(ok["failure"].is_null());
        let digest = ok["session_sha256"].as_str().unwrap();
        assert_eq!(digest.len(), 64);
        assert!(!digest.contains("sess"), "the session id is digested, never stored");

        let why = PithFailure::new("daemon", "socket absent");
        let bad = review_record(2.0, true, "failure", 0, None, 3, None, Some(&why), None);
        assert!(bad["window"].is_null());
        assert_eq!(bad["mode"], "live");
        assert_eq!(bad["failure"], json!({"what": "daemon", "why": "socket absent"}));
        assert!(bad["composed_messages"].is_null());
        assert!(bad["session_sha256"].is_null());
    }

    #[test]
    fn review_records_append_one_line_each_private_to_the_user() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("minitid_review_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let d = dir.join("pith-review");
        let d = d.to_str().unwrap();
        write_review_record(d, 1_793_289_000, &json!({"n": 1})).unwrap();
        write_review_record(d, 1_793_289_000, &json!({"n": 2, "text": "a\nb"})).unwrap();
        let file = format!("{d}/pith-review-20261029.jsonl");
        let lines: Vec<Value> = std::fs::read_to_string(&file)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines, vec![json!({"n": 1}), json!({"n": 2, "text": "a\nb"})]);
        let mode = |p: &str| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&file), 0o600);
        assert_eq!(mode(d), 0o700);
        // Pre-existing with looser modes: tightened on the next write (LE finding 6).
        std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_review_record(d, 1_793_289_000, &json!({"n": 3})).unwrap();
        assert_eq!(mode(&file), 0o600);
        assert_eq!(mode(d), 0o700);
        // A record that cannot be written is an Err (proxy() counts it).
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, b"file").unwrap();
        assert!(write_review_record(blocker.join("sub").to_str().unwrap(), 0, &json!({})).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn pith_failure_deposit_writes_one_raw_cc_gateway_experience() {
        use ng_tract::read::{ReadResult, TractReader};
        use ng_tract::TractEntry;

        // The path is injected: no CC_GATEWAY_TRACT_PATH env mutation.
        let dir = std::env::temp_dir().join(format!("minitid_pith_failure_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let tract = dir.join("cc_gateway").join("turns.tract");
        let failure = PithFailure::new("daemon provider_context", "daemon socket unavailable: gone");

        deposit_pith_failure(tract.to_str().unwrap(), &failure).expect("the deposit is written");

        let data = std::fs::read(&tract).expect("tract file should exist");
        let mut reader = TractReader::new(&data);
        let mut experiences = Vec::new();
        while let Some(result) = reader.next_entry() {
            if let Ok(ReadResult::Entry(TractEntry::Experience(exp))) = result {
                experiences.push(exp);
            }
        }
        assert_eq!(experiences.len(), 1);
        assert_eq!(experiences[0].source, "cc_gateway");
        assert_eq!(experiences[0].content_type, "text");
        assert_eq!(
            String::from_utf8_lossy(&experiences[0].content),
            failure.deposit_text()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn test_reconstruct_assistant_text_from_sse() {
        let sse = b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n\
                    event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\", world\"}}\n\n\
                    event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        let text = reconstruct_assistant_text(sse);
        assert_eq!(text, "Hello, world");
    }

    #[tokio::test]
    async fn test_reconstruct_assistant_text_ignores_non_text_delta() {
        let sse = b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}\n\n";
        let text = reconstruct_assistant_text(sse);
        assert_eq!(text, "");
    }

    #[tokio::test]
    async fn test_reconstruct_assistant_text_handles_malformed_lines_gracefully() {
        let sse = b"garbage\nnot json at all\ndata: {not even valid json\n\n";
        let text = reconstruct_assistant_text(sse);
        assert_eq!(text, "");
    }

    #[test]
    fn test_extract_last_user_message_returns_most_recent_user_text() {
        let body = br#"{"messages":[
            {"role":"user","content":"first"},
            {"role":"assistant","content":"reply"},
            {"role":"user","content":"second, the real last message"}
        ]}"#;
        let result = extract_last_user_message(body);
        assert_eq!(result, Some("second, the real last message".to_string()));
    }

    #[test]
    fn test_extract_last_user_message_handles_array_content_blocks() {
        let body = br#"{"messages":[
            {"role":"user","content":[{"type":"text","text":"array-form message"}]}
        ]}"#;
        let result = extract_last_user_message(body);
        assert_eq!(result, Some("array-form message".to_string()));
    }

    #[test]
    fn test_extract_mixed_array_keeps_human_blocks_only() {
        let body = br#"{"messages":[{
            "role":"user",
            "content":[
                {"type":"text","text":"first human block"},
                {"type":"text","text":"[NeuroGraph Surfaced Knowledge]\nchanging surface"},
                {"type":"text","text":"<system-reminder>changing reminder</system-reminder>"},
                {"type":"text","text":"second human block"}
            ]
        }]}"#;
        assert_eq!(
            extract_last_user_message(body),
            Some("first human block\nsecond human block".to_string())
        );
    }

    #[test]
    fn test_extract_last_user_message_returns_none_on_malformed_body() {
        let body = b"not json";
        assert_eq!(extract_last_user_message(body), None);
    }

    #[test]
    fn test_extract_last_user_message_skips_task_notification_array_block() {
        let body = br#"{"messages":[
            {"role":"user","content":"the real question"},
            {"role":"assistant","content":"working on it"},
            {"role":"user","content":[{"type":"text","text":"<task-notification>\n<task-id>a123</task-id>\n<result>some subagent report</result>\n</task-notification>"}]}
        ]}"#;
        let result = extract_last_user_message(body);
        assert_eq!(result, Some("the real question".to_string()));
    }

    #[test]
    fn test_extract_last_user_message_skips_system_reminder_string_content() {
        let body = br#"{"messages":[
            {"role":"user","content":"the real question"},
            {"role":"assistant","content":"working on it"},
            {"role":"user","content":"<system-reminder>some injected reminder text</system-reminder>"}
        ]}"#;
        let result = extract_last_user_message(body);
        assert_eq!(result, Some("the real question".to_string()));
    }

    #[test]
    fn test_extract_last_user_message_returns_none_when_only_synthetic_present() {
        let body = br#"{"messages":[
            {"role":"user","content":[{"type":"text","text":"<local-command-stdout>ls output</local-command-stdout>"}]}
        ]}"#;
        assert_eq!(extract_last_user_message(body), None);
    }

    #[test]
    fn test_extract_skips_ismeta_true_message() {
        let body = br#"{"messages":[
            {"role":"user","content":"the real question"},
            {"role":"assistant","content":"..."},
            {"role":"user","isMeta":true,"content":"injected meta text"}
        ]}"#;
        let result = extract_last_user_message(body);
        assert_eq!(result, Some("the real question".to_string()));
    }

    #[test]
    fn test_extract_skips_iscompactsummary_true_message() {
        let body = br#"{"messages":[
            {"role":"user","content":"the real question"},
            {"role":"assistant","content":"..."},
            {"role":"user","isCompactSummary":true,"content":[{"type":"text","text":"prior conversation summary..."}]}
        ]}"#;
        let result = extract_last_user_message(body);
        assert_eq!(result, Some("the real question".to_string()));
    }

    #[test]
    fn test_extract_skips_tool_result_array_block() {
        let body = br#"{"messages":[
            {"role":"user","content":"the real question"},
            {"role":"assistant","content":"..."},
            {"role":"user","content":[{"type":"tool_result","content":"..."}]}
        ]}"#;
        let result = extract_last_user_message(body);
        assert_eq!(result, Some("the real question".to_string()));
    }

    #[test]
    fn test_extract_skips_tool_result_turn_with_neighboring_text() {
        let body = br#"{"messages":[
            {"role":"user","content":"the real question"},
            {"role":"assistant","content":"..."},
            {"role":"user","content":[
                {"type":"tool_result","tool_use_id":"tool-1","content":"result"},
                {"type":"text","text":"neighboring harness text that is not a human turn"}
            ]}
        ]}"#;
        let result = extract_last_user_message(body);
        assert_eq!(result, Some("the real question".to_string()));
    }

    #[test]
    fn test_extract_ismeta_false_not_skipped() {
        let body = br#"{"messages":[
            {"role":"user","isMeta":false,"content":"still a real question"}
        ]}"#;
        let result = extract_last_user_message(body);
        assert_eq!(result, Some("still a real question".to_string()));
    }

    // ── #1173: the user prompt once per human turn ──────────────────────────

    fn tracker() -> Mutex<UserDepositTracker> {
        Mutex::new(UserDepositTracker::new(DEFAULT_SESSION_CAPACITY))
    }

    /// One agentic turn: the human prompt, then `rounds` tool round trips.
    fn agentic(prompts: &[&str], rounds: usize) -> Vec<Value> {
        let mut m = conversation(prompts);
        for i in 0..rounds {
            m.push(json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": format!("tu_{i}"), "name": "Bash", "input": {}}]}));
            m.push(json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": format!("tu_{i}"), "content": "out"}]}));
        }
        m
    }

    fn decide(t: &Mutex<UserDepositTracker>, b: &Value, h: &HeaderMap, now: u64) -> UserDeposit {
        let text = last_user_message_of(b).expect("a genuine user text");
        user_deposit_for_request(Some(b), h, &text, t, true, now, DEFAULT_USER_DEPOSIT_RECENT_WINDOW_S)
    }

    #[test]
    fn test_user_deposit_once_per_agentic_turn() {
        let t = tracker();
        let h = headers(None);
        assert!(matches!(decide(&t, &body("s1", agentic(&["fix it"], 0)), &h, 0), UserDeposit::Deposit(_)));
        for r in 1..=12 {
            assert_eq!(decide(&t, &body("s1", agentic(&["fix it"], r)), &h, r as u64), UserDeposit::SkipSameTurn);
        }
        // the next human turn deposits once, then its tool rounds skip
        assert!(matches!(decide(&t, &body("s1", agentic(&["fix it", "now test"], 0)), &h, 20), UserDeposit::Deposit(_)));
        assert_eq!(decide(&t, &body("s1", agentic(&["fix it", "now test"], 3)), &h, 21), UserDeposit::SkipSameTurn);
    }

    #[test]
    fn test_user_deposit_subagent_and_session_are_separate_keys() {
        let t = tracker();
        let b = body("s1", agentic(&["same words"], 0));
        assert!(matches!(decide(&t, &b, &headers(None), 0), UserDeposit::Deposit(_)));
        assert!(matches!(decide(&t, &b, &headers(Some("agent-a")), 0), UserDeposit::Deposit(_)));
        assert!(matches!(decide(&t, &body("s2", agentic(&["same words"], 0)), &headers(None), 0), UserDeposit::Deposit(_)));
        assert_eq!(decide(&t, &b, &headers(Some("agent-a")), 1), UserDeposit::SkipSameTurn);
    }

    #[test]
    fn test_user_deposit_genuine_resend_deposits_compaction_shrink_does_not() {
        let t = tracker();
        let h = headers(None);
        assert!(matches!(decide(&t, &body("s1", conversation(&["a", "go"])), &h, 0), UserDeposit::Deposit(_)));
        // the human types the same prompt again: one more genuine user message is visible
        assert!(matches!(decide(&t, &body("s1", conversation(&["a", "go", "go"])), &h, 1), UserDeposit::Deposit(_)));
        // history compacted: fewer messages, same latest text -> same turn
        assert_eq!(decide(&t, &body("s1", conversation(&["go"])), &h, 2), UserDeposit::SkipSameTurn);
    }

    #[test]
    fn test_user_deposit_without_session_uses_recent_window_sliding() {
        let t = tracker();
        let h = headers(None);
        let b = json!({"messages": [{"role": "user", "content": "no identity here"}]});
        assert!(matches!(decide(&t, &b, &h, 1_000), UserDeposit::Deposit(DepositClaim::Recent { .. })));
        assert_eq!(decide(&t, &b, &h, 1_000 + 1_799), UserDeposit::SkipRecent);
        // sliding: the sighting at +1799 restarts the window
        assert_eq!(decide(&t, &b, &h, 1_000 + 1_799 + 1_799), UserDeposit::SkipRecent);
        assert!(matches!(decide(&t, &b, &h, 1_000 + 1_799 + 1_799 + 1_800), UserDeposit::Deposit(_)));
        let other = json!({"messages": [{"role": "user", "content": "a different text"}]});
        assert!(matches!(decide(&t, &other, &h, 5_000), UserDeposit::Deposit(_)));
    }

    #[test]
    fn test_user_deposit_compaction_request_uses_recent_path() {
        let t = tracker();
        let mut h = headers(None);
        let b = body("s1", conversation(&["keep going"]));
        assert!(matches!(decide(&t, &b, &h, 0), UserDeposit::Deposit(DepositClaim::Session { .. })));
        h.insert("x-cc-compaction-request", "1".parse().unwrap());
        // not the session path: the compaction request never consumes or advances the session mark
        assert!(matches!(decide(&t, &b, &h, 0), UserDeposit::Deposit(DepositClaim::Recent { .. })));
        assert_eq!(decide(&t, &b, &h, 10), UserDeposit::SkipRecent);
        assert_eq!(decide(&t, &b, &headers(None), 11), UserDeposit::SkipSameTurn);
    }

    #[test]
    fn test_user_deposit_release_lets_the_retry_deposit() {
        let t = tracker();
        let h = headers(None);
        let b = body("s1", agentic(&["do the thing"], 0));
        let first = decide(&t, &b, &h, 0);
        assert!(matches!(first, UserDeposit::Deposit(_)));
        release_user_deposit(&t, &first); // the upstream send failed: nothing written
        let retry = decide(&t, &b, &h, 1);
        assert!(matches!(retry, UserDeposit::Deposit(_)), "the retry must deposit the prompt");
        assert_eq!(decide(&t, &b, &h, 2), UserDeposit::SkipSameTurn);
        // a stale release (an older claim) never undoes a newer one
        release_user_deposit(&t, &first);
        assert_eq!(decide(&t, &b, &h, 3), UserDeposit::SkipSameTurn);
        // the recent path releases too
        let nb = json!({"messages": [{"role": "user", "content": "x"}]});
        let c = decide(&t, &nb, &h, 100);
        release_user_deposit(&t, &c);
        assert!(matches!(decide(&t, &nb, &h, 101), UserDeposit::Deposit(_)));
    }

    /// #1173 law review 2026-10-24 (LAW 7): a user frame that fails to land releases the claim,
    /// so the next tool round trip of the same turn deposits the prompt; a frame that lands keeps it.
    #[test]
    fn test_user_deposit_failed_append_releases_the_claim() {
        let t = tracker();
        let h = headers(None);
        let b = body("s1", agentic(&["write this down"], 0));
        let first = decide(&t, &b, &h, 0);
        assert!(matches!(first, UserDeposit::Deposit(DepositClaim::Session { .. })));
        // an unwritable tract path: its parent is a regular FILE, so open() fails (ENOTDIR)
        let dir = std::env::temp_dir().join(format!("minitid_failappend_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let blocker = dir.join("not_a_dir");
        std::fs::write(&blocker, b"x").unwrap();
        let bad = blocker.join("turns.tract");
        let result = deposit_turn_at(bad.to_str().unwrap(), Some("write this down".into()), "answer".into(), &AtomicU64::new(0));
        assert!(matches!(result, Some(Err(_))), "the user frame write must report its failure");
        assert!(settle_user_deposit(&t, Some(&first), result.as_ref()), "the claim must be released");
        // the next round trip of the SAME turn deposits the prompt (before: lost for the whole turn)
        let retry = decide(&t, &body("s1", agentic(&["write this down"], 1)), &h, 1);
        assert!(matches!(retry, UserDeposit::Deposit(_)), "the prompt must be retried, not lost");
        // and it lands at a good path: the claim is kept, the following rounds skip
        let good = dir.join("ok").join("turns.tract");
        let ok = deposit_turn_at(good.to_str().unwrap(), Some("write this down".into()), "answer".into(), &AtomicU64::new(0));
        assert!(matches!(ok, Some(Ok(()))));
        assert!(!settle_user_deposit(&t, Some(&retry), ok.as_ref()));
        assert_eq!(decide(&t, &body("s1", agentic(&["write this down"], 2)), &h, 2), UserDeposit::SkipSameTurn);
        assert!(std::fs::metadata(&good).unwrap().len() > 0, "both frames written");
        // the recent path releases too; no user text -> nothing to settle
        let nb = json!({"messages": [{"role": "user", "content": "no id"}]});
        let c = decide(&t, &nb, &h, 100);
        let r = deposit_turn_at(bad.to_str().unwrap(), Some("no id".into()), String::new(), &AtomicU64::new(0));
        assert!(settle_user_deposit(&t, Some(&c), r.as_ref()));
        assert!(matches!(decide(&t, &nb, &h, 101), UserDeposit::Deposit(_)));
        assert!(deposit_turn_at(bad.to_str().unwrap(), None, String::new(), &AtomicU64::new(0)).is_none());
        assert!(!settle_user_deposit(&t, None, None));
        // untracked (switch off): nothing to release, still reported
        let e: std::io::Result<()> = Err(std::io::Error::new(std::io::ErrorKind::Other, "boom"));
        assert!(!settle_user_deposit(&t, Some(&UserDeposit::Untracked), Some(&e)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_user_deposit_disabled_is_untracked_and_writes() {
        let t = tracker();
        let b = body("s1", agentic(&["p"], 0));
        let d = user_deposit_for_request(Some(&b), &headers(None), "p", &t, false, 0, 1_800);
        assert_eq!(d, UserDeposit::Untracked);
        assert!(user_deposit_writes(&d));
        assert!(!user_deposit_writes(&UserDeposit::SkipSameTurn));
        assert!(!user_deposit_writes(&UserDeposit::SkipRecent));
    }

    #[test]
    fn test_user_deposit_env_parsing() {
        assert!(configured_user_deposit_once(None));
        assert!(configured_user_deposit_once(Some("1")));
        assert!(!configured_user_deposit_once(Some("0")));
        assert!(!configured_user_deposit_once(Some(" 0 ")));
        assert_eq!(configured_user_deposit_recent_window_s(None), 1_800);
        assert_eq!(configured_user_deposit_recent_window_s(Some("junk")), 1_800);
        assert_eq!(configured_user_deposit_recent_window_s(Some("0")), 1);
        assert_eq!(configured_user_deposit_recent_window_s(Some("999999")), 86_400);
        assert_eq!(configured_user_deposit_recent_window_s(Some("600")), 600);
    }

    #[test]
    fn test_user_deposit_tracker_is_bounded() {
        let t = Mutex::new(UserDepositTracker::new(16));
        let h = headers(None);
        for i in 0..100 {
            let _ = decide(&t, &body(&format!("s{i}"), conversation(&["hi"])), &h, i);
            let _ = decide(&t, &json!({"messages": [{"role": "user", "content": format!("t{i}")}]}), &h, i);
        }
        let g = t.lock().unwrap();
        assert!(g.sessions.len() <= 16 && g.recent.len() <= 16);
    }

    #[test]
    fn test_marker_advances_is_the_gate_rule() {
        let a = [1u8; 32];
        let b = [2u8; 32];
        assert!(marker_advances(&a, 3, &b, 3));
        assert!(marker_advances(&a, 3, &a, 4));
        assert!(!marker_advances(&a, 3, &a, 3));
        assert!(!marker_advances(&a, 3, &a, 2));
    }

    #[test]
    fn test_user_deposit_release_survives_a_same_turn_request_in_between() {
        // review finding 4: a same-key request that lands between the claim and the failed send only updates the
        // count / last access; the release must still undo the claim.
        let t = tracker();
        let h = headers(None);
        let first = decide(&t, &body("s1", agentic(&["p"], 0)), &h, 0);
        assert!(matches!(first, UserDeposit::Deposit(_)));
        assert_eq!(decide(&t, &body("s1", agentic(&["p"], 1)), &h, 1), UserDeposit::SkipSameTurn);
        release_user_deposit(&t, &first);
        assert!(matches!(decide(&t, &body("s1", agentic(&["p"], 2)), &h, 2), UserDeposit::Deposit(_)));
        // the recent path: a sighting in between slides `seen` but keeps the claim id
        let nb = json!({"messages": [{"role": "user", "content": "x"}]});
        let c = decide(&t, &nb, &h, 100);
        assert_eq!(decide(&t, &nb, &h, 101), UserDeposit::SkipRecent);
        release_user_deposit(&t, &c);
        assert!(matches!(decide(&t, &nb, &h, 102), UserDeposit::Deposit(_)));
    }

    #[test]
    fn test_append_frame_locked_follows_a_rename_under_the_lock() {
        // #1176: the drain holds LOCK_EX on the tract inode, renames the trimmed remainder over the tract, then
        // unlocks. A writer that opened the OLD inode and waited on the lock must land in the NEW tract.
        use std::os::unix::io::AsRawFd;
        let dir = std::env::temp_dir().join(format!("minitid_rename_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("turns.tract");
        std::fs::write(&path, b"consumedREMAINDER").unwrap();
        let held = std::fs::OpenOptions::new().read(true).open(&path).unwrap();
        assert_eq!(unsafe { libc::flock(held.as_raw_fd(), libc::LOCK_EX) }, 0);
        let p2 = path.to_str().unwrap().to_string();
        let writer = std::thread::spawn(move || append_frame_locked(&p2, b"LATE").unwrap());
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!writer.is_finished(), "the append must wait for the lock");
        let tmp = dir.join("turns.tract.trim-tmp");
        std::fs::write(&tmp, b"REMAINDER").unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        unsafe { libc::flock(held.as_raw_fd(), libc::LOCK_UN) };
        writer.join().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"REMAINDERLATE");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn btf_test_frame(i: u8, body: usize) -> Vec<u8> {
        let payload: Vec<u8> = (0..body).map(|k| (k as u8) ^ i).collect();
        let mut v = vec![0x42, 0x54, 1, 3];
        v.extend_from_slice(&((24 + body) as u32).to_le_bytes());
        v.extend_from_slice(&(i as f64).to_le_bytes());
        v.extend_from_slice(&crc32fast::hash(&payload).to_le_bytes());
        v.extend_from_slice(&[1, 0, 0, 0]);
        v.extend_from_slice(&payload);
        v
    }

    #[test]
    fn test_append_frame_locked_repairs_a_torn_tail_once_and_keeps_its_bytes() {
        // #1189: a crash left half a frame at the end; the restarted writer's first append cuts ONLY that tail, after
        // copying it byte-exact to <tract>.damaged, and then appends whole frames.
        let dir = std::env::temp_dir().join(format!("minitid_torn_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("turns.tract");
        let p = path.to_str().unwrap();
        let good: Vec<u8> = (0..10u8).flat_map(|i| btf_test_frame(i, 200)).collect();
        let torn = btf_test_frame(77, 200)[..90].to_vec();
        let mut data = good.clone();
        data.extend_from_slice(&torn);
        std::fs::write(&path, &data).unwrap();
        append_frame_locked(p, &btf_test_frame(11, 200)).unwrap();
        append_frame_locked(p, &btf_test_frame(12, 200)).unwrap();
        let mut want = good.clone();
        want.extend(btf_test_frame(11, 200));
        want.extend(btf_test_frame(12, 200));
        assert_eq!(std::fs::read(&path).unwrap(), want);
        let dmg = std::fs::read(dir.join("turns.tract.damaged")).unwrap();
        let nl = dmg.iter().position(|&b| b == b'\n').unwrap();
        let head = String::from_utf8_lossy(&dmg[..nl]).to_string();
        assert!(head.starts_with(&format!("#ng-tract-damaged v1 offset={} length=90 reason=torn-tail", good.len())));
        assert_eq!(&dmg[nl + 1..nl + 91], &torn[..]);
        assert_eq!(dmg.len(), nl + 92);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_append_frame_locked_never_cuts_without_a_valid_anchor() {
        let path = std::env::temp_dir().join(format!("minitid_noanchor_{}.tract", std::process::id()));
        std::fs::write(&path, vec![0u8; 5000]).unwrap();
        append_frame_locked(path.to_str().unwrap(), b"x").unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 5001);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_append_frame_locked_plain_append_creates_and_appends() {
        let path = std::env::temp_dir().join(format!("minitid_append_{}.tract", std::process::id()));
        let _ = std::fs::remove_file(&path);
        append_frame_locked(path.to_str().unwrap(), b"a").unwrap();
        append_frame_locked(path.to_str().unwrap(), b"b").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"ab");
        let _ = std::fs::remove_file(&path);
    }

    /// End to end through proxy(): a mock upstream on 127.0.0.1, HOME pointed at
    /// a temp dir (read_upstream then falls back to the mock; never the real API),
    /// the tract at a temp path. 1 human prompt x 6 tool round trips + a second
    /// prompt: the tract holds each prompt ONCE and every non-empty assistant text.
    /// A failed send releases the claim, so its retry deposits the prompt.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_user_deposit_end_to_end_through_proxy() {
        use ng_tract::read::{ReadResult, TractReader};
        use ng_tract::TractEntry;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static HITS: AtomicUsize = AtomicUsize::new(0);
        static SLOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        async fn upstream() -> Response<Body> {
            if SLOW.load(Ordering::SeqCst) {
                tokio::time::sleep(std::time::Duration::from_secs(5)).await; // the client gives up first
            }
            let n = HITS.fetch_add(1, Ordering::SeqCst);
            let sse = format!(
                "event: content_block_delta\ndata: {}\n\n",
                json!({"type": "content_block_delta", "index": 0,
                       "delta": {"type": "text_delta", "text": format!("answer {n}")}})
            );
            let mut r = Response::new(Body::from(sse));
            r.headers_mut().insert("content-type", "text/event-stream".parse().unwrap());
            r
        }
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, Router::new().fallback(upstream)).await.unwrap();
        });

        let dir = std::env::temp_dir().join(format!("minitid_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".config/minitid")).unwrap();
        let tract = dir.join("turns.tract");
        std::env::set_var("HOME", &dir);
        std::env::set_var("CC_GATEWAY_TRACT_PATH", &tract);
        std::env::remove_var("MINITID_PITH_ZERO_REPLAY"); // Card 9 switches: a developer shell must not change this test
        std::env::remove_var("MINITID_PITH_REVIEW_DIR");
        std::env::remove_var("MINITID_PENINSULA_SOCK"); // HOME is the temp dir: no daemon socket there
        std::env::remove_var("MINITID_USER_DEPOSIT_ONCE");
        let upstream_file = dir.join(".config/minitid/upstream");

        let state = Arc::new(AppState {
            client: Client::builder().build().unwrap(),
            sessions: Mutex::new(SessionStore::new(DEFAULT_SESSION_CAPACITY)),
            user_deposits: Mutex::new(UserDepositTracker::new(DEFAULT_SESSION_CAPACITY)),
            upstream_fallback: mock.clone(),
        });
        async fn send(state: &Arc<AppState>, b: &Value) -> axum::http::StatusCode {
            let req = axum::http::Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(b).unwrap()))
                .unwrap();
            match proxy(State(Arc::clone(state)), req).await {
                Ok(resp) => {
                    let st = resp.status();
                    let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await;
                    st
                }
                Err((st, _)) => st,
            }
        }
        // Card 9: in LIVE mode the card stack deposits every Pith failure raw on this tract (#714); this test
        // runs in shadow mode (the default), which deposits none. The filter keeps it about turn frames.
        fn all_frames(path: &std::path::Path) -> Vec<String> {
            let data = std::fs::read(path).unwrap_or_default();
            let mut r = TractReader::new(&data);
            let mut out = Vec::new();
            while let Some(x) = r.next_entry() {
                if let Ok(ReadResult::Entry(TractEntry::Experience(e))) = x {
                    out.push(String::from_utf8_lossy(&e.content).to_string());
                }
            }
            out
        }
        fn frames(path: &std::path::Path) -> Vec<String> {
            all_frames(path)
                .into_iter()
                .filter(|c| !c.starts_with("miniTID Pith peninsula failed: "))
                .collect()
        }
        async fn settle(path: &std::path::Path, want: usize) -> Vec<String> {
            for _ in 0..200 {
                let f = frames(path);
                if f.len() >= want {
                    return f;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            frames(path)
        }

        // 1) a failed send (closed port) first: nothing written, the claim released
        std::fs::write(&upstream_file, "http://127.0.0.1:9").unwrap();
        assert_eq!(send(&state, &body("e2e", agentic(&["first prompt"], 0))).await,
                   axum::http::StatusCode::BAD_GATEWAY);
        std::fs::remove_file(&upstream_file).unwrap(); // back to the mock (fallback)
        // 1b) the client goes away while the upstream is still thinking: axum drops proxy()'s future (here: the
        //     timeout drops it). The claim must be released by the guard (review finding 1).
        SLOW.store(true, Ordering::SeqCst);
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body("e2e", agentic(&["first prompt"], 0))).unwrap()))
            .unwrap();
        let dropped = tokio::time::timeout(
            std::time::Duration::from_millis(300),
            proxy(State(Arc::clone(&state)), req),
        )
        .await;
        assert!(dropped.is_err(), "the request must still be pending when the client gives up");
        SLOW.store(false, Ordering::SeqCst);
        assert!(frames(&tract).is_empty());
        // 2) the retry and 6 tool round trips of the same human turn
        let mut want = 0;
        for r in 0..=6 {
            assert!(send(&state, &body("e2e", agentic(&["first prompt"], r))).await.is_success());
            want += if r == 0 { 2 } else { 1 };
            settle(&tract, want).await;
        }
        // 3) the next human turn and 2 round trips
        for r in 0..=2 {
            assert!(send(&state, &body("e2e", agentic(&["first prompt", "second prompt"], r))).await.is_success());
            want += if r == 0 { 2 } else { 1 };
            settle(&tract, want).await;
        }
        let f = settle(&tract, want).await;
        assert_eq!(f.iter().filter(|c| *c == "first prompt").count(), 1, "{f:?}");
        assert_eq!(f.iter().filter(|c| *c == "second prompt").count(), 1, "{f:?}");
        assert_eq!(f.iter().filter(|c| c.starts_with("answer ")).count(), 10, "{f:?}");
        assert_eq!(f.len(), 12, "{f:?}");
        assert!(
            !all_frames(&tract).iter().any(|c| c.starts_with("miniTID Pith peninsula failed: ")),
            "shadow mode (the default) deposits no Pith failure frames (Josh 2026-10-29)"
        );
        // the prompt precedes its turn's first answer
        let p1 = f.iter().position(|c| c == "first prompt").unwrap();
        assert_eq!(p1, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_deposit_turn_writes_two_experience_entries() {
        use ng_tract::read::{ReadResult, TractReader};
        use ng_tract::TractEntry;

        let tmp =
            std::env::temp_dir().join(format!("minitid_test_tract_{}.tract", std::process::id()));
        let _ = std::fs::remove_file(&tmp);

        deposit_turn_at(
            tmp.to_str().unwrap(),
            Some("what is the numpy issue".to_string()),
            "it's a stray .pth file".to_string(),
            &AtomicU64::new(0),
        )
        .expect("a user frame was attempted")
        .expect("both entries are written");

        let data = std::fs::read(&tmp).expect("tract file should exist");
        let mut reader = TractReader::new(&data);
        let mut count = 0;
        let mut contents = Vec::new();
        while let Some(result) = reader.next_entry() {
            if let Ok(ReadResult::Entry(TractEntry::Experience(exp))) = result {
                count += 1;
                contents.push(String::from_utf8_lossy(&exp.content).to_string());
            }
        }
        assert_eq!(count, 2);
        assert!(contents.iter().any(|c| c.contains("numpy issue")));
        assert!(contents.iter().any(|c| c.contains("stray .pth file")));
        std::fs::remove_file(&tmp).ok();
    }
}
