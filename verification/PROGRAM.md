# Wedeo formalization program

The objective is complete behavioral formalization of Wedeo as a Rust rewrite of pinned FFmpeg. Start from FFmpeg `74e4393595cf2b5857f0da925c4e0dd74ea306e5`. Make the observable behavior and configurations explicit, including CLI errors and partial output, probes, I/O, state transitions, CPU and hardware paths. Keep unsupported or underspecified behavior visible. A deliberately different behavior requires a recorded decision and stays open for exact-equivalence accounting.

## Baseline

The Aster inventory in `../coverage.json` describes 38 families, 2,344 registrations and 4,919 files. The file SHA-256 is `8cb5e21f25d27111d86a9a7ac015e7dd6ddc671c4be23e9d885690ca22e3076a`. Its estimated workflow percentages are historical prioritization data. Enumerate user workflows and cross-family composition obligations in addition to registrations. The proved starting point is a bounded numbered-image seek kernel at Wedeo `5f1b81c`; the FFmpeg C-to-model correspondence is manually reviewed. See `../evidence/verus-seek/pin-5f1b81c/release.json`.

## Three calibration milestones

| Milestone | First comparison | Acceptance |
|---|---|---|
| Pinned C correspondence | Select one integer helper on the actual seek or packed-pixel path. Inspect its original C source and callers. | Establish a mechanically checked link from the pinned C semantics to the independent model, prove the Wedeo Rust result against that model, and show one native CLI path exercises it. If the translation boundary remains trusted, retain that precise gap. |
| Packed pixels and SIMD | Pick a real packed transform from the prior geometry receipts and a scalar lane specification. Test odd width, a short row, one vector plus a tail, and relevant strides. | Prove scalar completeness and lane/tail equivalence on the actual optimized dispatch. Record intrinsic assumptions individually and benchmark the caller with fixed inputs. |
| Decoder drain and reorder | Choose a stateful decoder used by the CLI with an independent B-picture or delayed-output fixture. Include flush and repeated EOS. | Specify emitted sequence, timing and termination for admissible traces. Prove state transitions compose, including no dropped or duplicate pictures. Replay through the CLI with independent reconstruction and clocks. |

Estimate later work using elapsed proof authoring, human review, build-lock wait, compile, solver and replay times from these pilots. Report trusted dependencies alongside each estimate. Continue across the full inventory and their compositions; these three milestones are calibration points.

## Running the loop

`python3 verification/run.py proof` checks the shared Rust obligations without Cargo or FFmpeg. `fast` adds a real build and targeted CLI comparisons. `release` forces fresh oracle outputs, validation cases, clock readback, and proof and runtime mutation controls. The default component is numbered-seek. New component descriptors live in `verification/<name>/component.json`; the runner accepts `--component <name>`. Give each target a kernel path, domain, C-to-spec status, trust boundary, proof and, before claiming CLI qualification, cases and a meaningful mutation. Library targets can use the proof lane immediately and need the appropriate crate-specific mutation wiring for release.

Use a per-component evidence directory and one Code Mode invocation per attempt. The runner writes atomic receipts and emits stage times. A release receipt should let a new session reconstruct the command, inputs, exact reference and first divergence. To complete the overall goal, account for all inventory families and supported configurations, establish both refinement links, compose the proofs across the actual runtime, and audit every remaining assumption or exception. Keep the goal active while work remains.
