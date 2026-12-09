pub const MAGIC_BYTES: &[u8] = b"\xDC\xDFOZkp\x01\x00";

/// Header layout: MAGIC(8) + FORMAT(8) + MAJOR(2) + MINOR(2) + HASH_CONFIG(1) =
/// 21 bytes
pub const HEADER_SIZE: usize = 21;

/// Zstd magic number: `28 B5 2F FD`.
pub const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

/// XZ magic number: `FD 37 7A 58 5A 00`.
pub const XZ_MAGIC: [u8; 6] = [0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00];

// ---------------------------------------------------------------------------
// Per-format identifiers and versions
//
// Major must match exactly on read (an incompatible layout is rejected); a
// reader accepts any file whose minor is >= its own.
//
// 4.0: the Mavros prover and scheme records carry the column map and a
// witness layout with `logup_repetitions`, and the Mavros prover, scheme and
// verifier records carry `mavros_digest`. A 3.x reader would misread the
// changed records, so this is a major bump: keys prepared before 4.0 are
// rejected and must be regenerated.
//
// 5.0: a zero-knowledge key carries three randomizer witnesses and their
// gates, so its R1CS differs for the same circuit, and a Noir prover or
// scheme record may hold `WitnessBuilder::Randomizer`, which a 4.x reader
// cannot decode. A 4.x zero-knowledge key has no randomizers and would send
// unmasked alpha evaluations, so this is a major bump: keys prepared before
// 5.0 are rejected and must be regenerated.
// ---------------------------------------------------------------------------

pub const PROVER_FORMAT: [u8; 8] = *b"PrvKitPr";
pub const PROVER_VERSION: (u16, u16) = (5, 0);

pub const VERIFIER_FORMAT: [u8; 8] = *b"PrvKitVr";
pub const VERIFIER_VERSION: (u16, u16) = (5, 0);

pub const NOIR_PROOF_SCHEME_FORMAT: [u8; 8] = *b"NrProScm";
pub const NOIR_PROOF_SCHEME_VERSION: (u16, u16) = (5, 0);

pub const NOIR_PROOF_FORMAT: [u8; 8] = *b"NPSProof";
pub const NOIR_PROOF_VERSION: (u16, u16) = (3, 0);

pub const SPARK_PROOF_FORMAT: [u8; 8] = *b"SparkPrf";
pub const SPARK_PROOF_VERSION: (u16, u16) = (1, 0);

pub const SPARK_CONTEXT_FORMAT: [u8; 8] = *b"SparkCtx";
pub const SPARK_CONTEXT_VERSION: (u16, u16) = (1, 0);
