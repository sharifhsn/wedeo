# Context for Wedeo proof sessions

Start with the [local Verus reference shelf](../../verification-tools/context/README.md) on Aster. It contains Sharif’s pasted guidance, the complete source of both books, the matching vstd library, and examples. Other checkouts can use the [pinned book](https://github.com/verus-lang/verus/blob/f823b28ad5034dfc7cd88674241558cf543682e0/source/docs/guide/src/SUMMARY.md) and [LLM proof chapter](https://github.com/verus-lang/verus/blob/f823b28ad5034dfc7cd88674241558cf543682e0/source/docs/guide/src/llmforverusproof.md).

For proof-only iterations keep the reviewed contracts and executable Rust fixed. Read the actual failing obligation, search the pinned vstd for the needed lemma, and rerun the verifier. Review any change to the theorem separately. Run the verifier's no-cheating check and the differential CLI replay before claiming a component satisfies its contract.
