The vendored source is the published oxideav-h265 0.0.15 crate, SHA-256 `1b3361cbebe79d6b5fbcc8c36dede89acf3ce8b5d1b28f673f43f98760d5dc46`, upstream commit `84b0233aa514ff60c2d94cee3f70c8aecf5f0607`. The upstream license is included.

Wedeo changes the internal neighbor availability calculation in src/inter_recon.rs and src/pu_mv.rs. During prediction-unit derivation it borrows the motion field for the coordinates actually queried. This replaces copying every 4×4-cell intra flag in the picture for every inter coding unit. Later partitions still see the completed writes from earlier partitions. Public function signatures, same-coding-block handling and the actual reconstruction math are preserved.

The published source includes eight unit-test references to small encoder outputs under tests/fixture_bytes but omits the files. This checkout includes those original fixtures from the same upstream commit so its unmodified library tests can run.
