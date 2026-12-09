//! The sumcheck blinding polynomial `g` must stay hidden.
//!
//! An observer reads the opening of the `whir_blinding` commitment and tries
//! to recover `g` from it. With `g` it unmasks the sumcheck round polynomials.
//! Short of recovering `g`, the opening must not determine any linear function
//! of `g` beyond the claimed evaluation.

mod zk_shared;

use {
    ark_ff::{One, UniformRand, Zero},
    provekit_backend_bn254::{Bn254Field, FieldElement, TranscriptSponge},
    provekit_common::{
        prefix_covector::{build_prefix_covectors, expand_powers, linear_form_refs},
        utils::sumcheck::{
            calculate_eq, calculate_evaluations_over_boolean_hypercube_for_eq, eval_cubic_poly,
        },
        whir_protocol_params, FieldHash, HashConfig, WitnessCommitmentMode,
    },
    provekit_prover::{compute_blinding_coefficients_for_round, sum_over_hypercube},
    std::num::NonZeroUsize,
    whir::{
        algebra::{
            embedding::Identity,
            linear_form::{Covector, LinearForm},
        },
        buffer::Buffer,
        protocols::{
            basecase::{self, BasecaseMode},
            geometric_challenge::geometric_challenge,
            irs_commit::{self, IrsMode, IrsParams},
            params::DecodingRegime,
            proof_of_work,
            sumcheck::{self, SumcheckMode},
            whir::Config as PlainWhirConfig,
        },
        transcript::{DomainSeparator, ProverState, VerifierMessage, VerifierState},
    },
    zk_shared::{alpha_covectors, rank, solve_linear_system, Setup},
};

type Code = irs_commit::Config<Identity<FieldElement>>;
type Basecase = basecase::Config<FieldElement>;
type Arthur<'a> = VerifierState<'a, TranscriptSponge>;

/// Single-commitment circuit without public inputs.
const BASIC: &str = "../../noir-examples/basic";

/// Two-commitment circuit (LogUp challenges).
const RANGECHECKS: &str = "../../noir-examples/rangechecks";

/// What the observer derives from one proof.
struct Observed {
    /// Number of sumcheck rounds.
    rounds:    usize,
    /// The unmasked sumcheck round polynomials, if `g` was recovered.
    unmasked:  Option<Vec<[FieldElement; 4]>>,
    /// Whether the first unmasked round confirms a candidate witness.
    confirmed: Option<bool>,
    /// The code `g` is committed in.
    code:      Code,
    /// The opening of the blinding commitment.
    opening:   BasecaseOpening,
    /// The covector of the claimed evaluation `g(alpha)`.
    covector:  Vec<FieldElement>,
}

/// What zook's basecase opening shows of a committed vector.
struct BasecaseOpening {
    /// The combination challenge; `None` in standard mode.
    gamma:       Option<FieldElement>,
    /// The vector in standard mode, `mask + gamma * vector` otherwise.
    sent_vector: Vec<FieldElement>,
    /// The distinct opened points.
    points:      Vec<FieldElement>,
    /// The codeword of the committed vector at `points`.
    values:      Vec<FieldElement>,
}

#[test]
fn proof_does_not_reveal_the_sumcheck_blinding_polynomial() {
    let Observed {
        rounds,
        unmasked,
        confirmed,
        ..
    } = observe(&Setup::new(BASIC));

    assert!(
        unmasked.is_none(),
        "the opening of the blinding commitment reveals g: the observer holds all {} unmasked \
         sumcheck round polynomials; the first one confirms a candidate witness: {:?}",
        rounds,
        confirmed
    );
}

/// Control: in standard mode nothing hides `g`, and the same observer
/// recovers it.
#[test]
fn observer_recovers_the_blinding_polynomial_in_standard_mode() {
    let observed = observe(&Setup::with_mode(BASIC, WitnessCommitmentMode::Standard));
    assert!(observed.unmasked.is_some());
    assert_eq!(observed.confirmed, Some(true));
}

/// Recovering `g` is not needed to break zero-knowledge: any linear function
/// of `g` that the opening determines is a leak.
#[test]
fn blinding_opening_determines_only_the_claimed_evaluation() {
    let observed = observe(&Setup::new(BASIC));
    assert_opening_hides(&observed.code, &observed.opening, &observed.covector);
}

/// Control for the check above: a code with fewer mask coefficients than
/// opened rows is reported.
#[test]
fn under_masked_opening_is_detected() {
    Bn254Field::register();
    let vector_size = 32;
    let code = Code::new(IrsParams {
        security_target: 118.,
        decoding_regime: DecodingRegime::Johnson,
        hash_id: HashConfig::default().engine_id(),
        num_vectors: 1,
        vector_size,
        interleaving_depth: 1,
        rate: 1. / 16.,
        mode: IrsMode::ZeroKnowledge {
            mask_length: NonZeroUsize::new(8).unwrap(),
        },
    });
    assert!(code.mask_length() < code.in_domain_samples());
    let basecase = Basecase::new(
        code.clone(),
        sumcheck::Config::new(
            vector_size,
            proof_of_work::Config::none(),
            vector_size.trailing_zeros() as usize,
            SumcheckMode::Standard,
        ),
        BasecaseMode::ZeroKnowledge,
        proof_of_work::Config::none(),
    );

    let mut rng = ark_std::rand::thread_rng();
    let random = |rng: &mut _| -> Vec<FieldElement> {
        (0..vector_size).map(|_| FieldElement::rand(rng)).collect()
    };
    let (vector, covector) = (random(&mut rng), random(&mut rng));
    let sum = vector.iter().zip(&covector).map(|(v, c)| *v * c).sum();

    let instance = [0u8; 32];
    let ds = DomainSeparator::protocol(&"zk_blinding_commitment").instance(&instance);
    let mut merlin = ProverState::new(&ds, TranscriptSponge::from_config(HashConfig::default()));
    let vector = Buffer::from(vector);
    let witness = code.commit(&mut merlin, &[&vector]);
    let _ = basecase.prove(
        &mut merlin,
        vector,
        &witness,
        Buffer::from(covector.clone()),
        sum,
    );
    let proof = merlin.proof();
    let mut arthur = VerifierState::new(
        &ds,
        &proof,
        Bn254Field::transcript_sponge(HashConfig::default()),
    );
    let commitment = code.receive_commitment(&mut arthur).expect("commitment");
    let opening = read_basecase_opening(&basecase, &mut arthur, &commitment);

    assert!(mask_rank(&code, &opening.points) < opening.points.len());
    assert!(determined_dimension(&code, &opening, &covector) > 1);
}

/// The mechanism this file was written for: a plain WHIR opening of a vector
/// of the shape of `g`, with the blinding parameters used before zook, shows
/// enough codeword rows to interpolate it.
#[test]
fn observer_interpolates_the_mask_from_a_plain_whir_opening() {
    Bn254Field::register();
    let m_0: usize = 8;
    let num_variables = (4 * m_0).next_power_of_two().trailing_zeros().max(6);
    let size = 1usize << num_variables;
    let whir = PlainWhirConfig::<Identity<FieldElement>>::new(
        size,
        &whir_protocol_params(HashConfig::default().engine_id(), 1),
    );

    let mut rng = ark_std::rand::thread_rng();
    let mut g: Vec<FieldElement> = (0..4 * m_0).map(|_| FieldElement::rand(&mut rng)).collect();
    g.resize(size, FieldElement::zero());
    let weights: Vec<FieldElement> = (0..size).map(|_| FieldElement::rand(&mut rng)).collect();
    let evaluation: FieldElement = g.iter().zip(&weights).map(|(g, w)| *g * w).sum();

    let instance = [0u8; 32];
    let ds = DomainSeparator::protocol(&"zk_blinding_commitment").instance(&instance);
    let mut merlin = ProverState::new(&ds, TranscriptSponge::from_config(HashConfig::default()));
    let vector = Buffer::from(g.clone());
    let witness = whir.commit(&mut merlin, &[&vector]);
    let _ = whir.prove(
        &mut merlin,
        &[&vector],
        vec![&witness],
        vec![Box::new(Covector::new(weights)) as Box<dyn LinearForm<FieldElement>>],
        Buffer::from(vec![evaluation]),
    );
    let proof = merlin.proof();
    let mut arthur = VerifierState::new(
        &ds,
        &proof,
        Bn254Field::transcript_sponge(HashConfig::default()),
    );

    // The opening, as in `whir::Config::verify`, up to the in-domain rows of
    // the initial commitment.
    let commitment = whir
        .receive_commitment(&mut arthur)
        .expect("blinding commitment");
    assert_eq!(whir.initial_committer.num_vectors(), 1);
    let out_of_domain: Vec<FieldElement> =
        commitment.out_of_domain.rows().map(|row| row[0]).collect();
    let _vector_rlc: Vec<FieldElement> = geometric_challenge(&mut arthur, 1);
    let constraint_rlc: Vec<FieldElement> =
        geometric_challenge(&mut arthur, out_of_domain.len() + 1);
    let mut the_sum = constraint_rlc[0] * evaluation
        + constraint_rlc[1..]
            .iter()
            .zip(&out_of_domain)
            .map(|(coeff, value)| *coeff * value)
            .sum::<FieldElement>();
    let _ = whir
        .initial_sumcheck
        .verify(&mut arthur, &mut the_sum)
        .expect("initial sumcheck");
    if let Some(round) = whir.round_configs.first() {
        let _ = round
            .irs_committer
            .receive_commitment_with_ood(&mut arthur, round.out_domain_samples)
            .expect("round commitment");
        round.pow.verify(&mut arthur).expect("round proof of work");
    } else {
        let _final_vector: Vec<FieldElement> = arthur
            .prover_messages_vec(whir.final_sumcheck.initial_size())
            .expect("final vector");
        whir.final_pow
            .verify(&mut arthur)
            .expect("final proof of work");
    }
    let in_domain = whir
        .initial_committer
        .verify(&mut arthur, &[&commitment.irs])
        .expect("in-domain opening");

    // Each opened row holds one evaluation per interleaved column. The
    // committed vector interleaves the columns in one of two ways.
    let depth = in_domain.num_columns();
    let message_length = size / depth;
    let rows: Vec<&[FieldElement]> = in_domain.rows().collect();
    let columns = interpolate_columns(&in_domain.points, &rows, message_length)
        .expect("enough distinct opened rows to interpolate");
    let layouts: [Vec<FieldElement>; 2] = [
        (0..size)
            .map(|i| columns[i / message_length][i % message_length])
            .collect(),
        (0..size).map(|i| columns[i % depth][i / depth]).collect(),
    ];
    assert!(layouts.contains(&g));
}

/// Interpolate each column of `rows` as a polynomial with `length`
/// coefficients. `None` if fewer than `length` distinct points were opened.
fn interpolate_columns(
    points: &[FieldElement],
    rows: &[&[FieldElement]],
    length: usize,
) -> Option<Vec<Vec<FieldElement>>> {
    let mut distinct: Vec<usize> = Vec::new();
    for (i, point) in points.iter().enumerate() {
        if distinct.len() < length && distinct.iter().all(|&j| points[j] != *point) {
            distinct.push(i);
        }
    }
    (distinct.len() == length).then(|| {
        let vandermonde: Vec<Vec<FieldElement>> = distinct
            .iter()
            .map(|&i| powers(points[i], length))
            .collect();
        (0..rows[0].len())
            .map(|col| {
                let values = distinct.iter().map(|&i| rows[i][col]).collect();
                solve_linear_system(vandermonde.clone(), values).expect("distinct points")
            })
            .collect()
    })
}

/// `1, x, .., x^(count - 1)`.
fn powers(x: FieldElement, count: usize) -> Vec<FieldElement> {
    std::iter::successors(Some(FieldElement::one()), |power| Some(*power * x))
        .take(count)
        .collect()
}

/// Read a basecase opening as zook's basecase `verify` does, up to the
/// in-domain rows, checking nothing.
fn read_basecase_opening(
    basecase: &Basecase,
    arthur: &mut Arthur<'_>,
    commitment: &irs_commit::Commitment,
) -> BasecaseOpening {
    let code = basecase.commit();
    let mask = basecase.is_zk().then(|| {
        let commitment = code.receive_commitment(arthur).expect("mask commitment");
        let _mask_inner_product: FieldElement = arthur.prover_message().expect("inner product");
        basecase.pow().verify(arthur).expect("proof of work");
        let gamma: FieldElement = arthur.verifier_message();
        (commitment, gamma)
    });
    let sent_vector: Vec<FieldElement> = arthur
        .prover_messages_vec(code.vector_size())
        .expect("sent vector");
    let _sent_randomness: Vec<FieldElement> = arthur
        .prover_messages_vec(code.mask_length() * code.num_messages())
        .expect("sent randomness");
    let commitments: Vec<_> = mask
        .iter()
        .map(|(commitment, _)| commitment)
        .chain([commitment])
        .collect();
    let in_domain = code
        .verify(arthur, &commitments)
        .expect("in-domain opening");
    assert_eq!(in_domain.num_columns(), commitments.len());

    let column = commitments.len() - 1;
    let mut points: Vec<FieldElement> = Vec::new();
    let mut values: Vec<FieldElement> = Vec::new();
    for (point, row) in in_domain.points.iter().zip(in_domain.rows()) {
        if !points.contains(point) {
            points.push(*point);
            values.push(row[column]);
        }
    }
    BasecaseOpening {
        gamma: mask.map(|(_, gamma)| gamma),
        sent_vector,
        points,
        values,
    }
}

/// Rank of the mask part of the opened codeword rows: one row per opened
/// point, one column per mask coefficient. At full row rank no combination
/// of the opened values is free of mask terms.
fn mask_rank(code: &Code, points: &[FieldElement]) -> usize {
    let (n, m) = (code.vector_size(), code.mask_length());
    rank(
        points
            .iter()
            .map(|point| powers(*point, n + m).split_off(n))
            .collect(),
    )
}

/// Dimension of the linear functions of the committed vector alone that a
/// zero-knowledge basecase opening determines. Everything the opening shows
/// is linear in the unknowns `[vector | its mask | blinding vector | its
/// mask]`: the sent vector and randomness, the two inner products, and both
/// codewords at the opened points.
fn determined_dimension(
    code: &Code,
    opening: &BasecaseOpening,
    covector: &[FieldElement],
) -> usize {
    let gamma = opening.gamma.expect("zero-knowledge opening");
    let (n, m) = (code.vector_size(), code.mask_length());
    let half = n + m;
    let row = || vec![FieldElement::zero(); 2 * half];
    let mut shown: Vec<Vec<FieldElement>> = Vec::new();
    for k in 0..half {
        let mut sent = row();
        sent[k] = gamma;
        sent[half + k] = FieldElement::one();
        shown.push(sent);
    }
    for offset in [0, half] {
        let mut inner_product = row();
        inner_product[offset..offset + n].copy_from_slice(covector);
        shown.push(inner_product);
        for point in &opening.points {
            let mut codeword = row();
            codeword[offset..offset + half].copy_from_slice(&powers(*point, half));
            shown.push(codeword);
        }
    }
    let beyond_the_vector = shown.iter().map(|row| row[n..].to_vec()).collect();
    rank(shown) - rank(beyond_the_vector)
}

/// The masking budget covers every opened row, and the opening determines
/// nothing of the committed vector but the claimed evaluation.
fn assert_opening_hides(code: &Code, opening: &BasecaseOpening, covector: &[FieldElement]) {
    // The codeword is opened at the in-domain samples only: a basecase
    // commitment has no out-of-domain samples.
    assert!(code.mask_length() >= code.in_domain_samples());
    assert_eq!(mask_rank(code, &opening.points), opening.points.len());
    assert_eq!(determined_dimension(code, opening, covector), 1);
}

#[test]
fn proves_and_verifies_in_both_witness_modes() {
    for mode in [
        WitnessCommitmentMode::Standard,
        WitnessCommitmentMode::ZeroKnowledge,
    ] {
        for (path, two_commitments) in [(BASIC, false), (RANGECHECKS, true)] {
            let setup = Setup::with_mode(path, mode);
            let scheme = setup.prover().whir_for_witness;
            assert_eq!(scheme.num_challenges > 0, two_commitments);
            assert_eq!(
                scheme.whir_blinding.basecase().is_zk(),
                mode == WitnessCommitmentMode::ZeroKnowledge
            );
            // Proves, and checks that the verifier accepts.
            let _ = setup.prove();
        }
    }
}

/// Prove once and try to unmask the sumcheck rounds from the proof.
fn observe(setup: &Setup) -> Observed {
    let proof = setup.prove();
    let prover = setup.prover();
    let scheme = &prover.whir_for_witness;
    assert_eq!(scheme.num_challenges, 0);
    assert!(proof.public_inputs.0.is_empty());

    // Replay the verifier's transcript.
    let public_inputs_hash =
        Bn254Field::hash_public_inputs(scheme.hash_config, &proof.public_inputs.0);
    let instance = Bn254Field::ext_to_bytes_le(&public_inputs_hash);
    let ds = scheme.create_domain_separator().instance(&instance);
    let whir_proof = whir::transcript::Proof {
        narg_string: proof.whir_r1cs_proof.narg_string.clone(),
        hints: proof.whir_r1cs_proof.hints.clone(),
        #[cfg(debug_assertions)]
        pattern: proof.whir_r1cs_proof.pattern.clone(),
    };
    let mut arthur = VerifierState::new(
        &ds,
        &whir_proof,
        Bn254Field::transcript_sponge(scheme.hash_config),
    );
    let message = |arthur: &mut VerifierState<'_, _>| -> FieldElement {
        arthur.prover_message().expect("prover message")
    };

    let witness_commitment = scheme
        .whir_witness
        .receive_commitment(&mut arthur)
        .expect("witness commitment");
    // The blinding commitment is the codeword commitment of zook's basecase.
    assert_eq!(scheme.whir_blinding.num_rounds(), 0);
    let basecase = scheme.whir_blinding.basecase();
    let code = basecase.commit();
    let blinding_commitment = code
        .receive_commitment(&mut arthur)
        .expect("blinding commitment");

    let r: Vec<FieldElement> = arthur.verifier_message_vec(scheme.m_0);
    let sum_g = message(&mut arthur);
    let rho: FieldElement = arthur.verifier_message();
    let mut masked_rounds = Vec::with_capacity(scheme.m_0);
    let mut alpha = Vec::with_capacity(scheme.m_0);
    for _ in 0..scheme.m_0 {
        let round: [FieldElement; 4] = std::array::from_fn(|_| message(&mut arthur));
        masked_rounds.push(round);
        alpha.push(arthur.verifier_message());
    }
    let blinding_eval = message(&mut arthur);
    assert_eq!(message(&mut arthur), public_inputs_hash);
    let _x: FieldElement = arthur.verifier_message();
    let matrix_evals: [FieldElement; 3] = std::array::from_fn(|_| message(&mut arthur));

    let weights = build_prefix_covectors(scheme.m, alpha_covectors(&prover.r1cs, &alpha));
    let _final_claim = scheme
        .whir_witness
        .verify(
            &mut arthur,
            witness_commitment,
            &linear_form_refs(&weights),
            &matrix_evals,
        )
        .expect("witness opening");

    // The opening of the blinding commitment, as in zook's `verify`: one
    // claim, so the batching challenge is unused.
    let _batching: FieldElement = arthur.verifier_message();
    let opening = read_basecase_opening(basecase, &mut arthur, &blinding_commitment);
    let mut covector = expand_powers::<4, _>(&alpha);
    covector.resize(code.vector_size(), FieldElement::zero());

    // The codeword of `g` is a polynomial whose leading coefficients are the
    // committed vector. The observer interpolates it when the opening shows
    // enough distinct rows.
    let rows: Vec<&[FieldElement]> = opening.values.chunks(1).collect();
    let interpolated = interpolate_columns(&opening.points, &rows, code.masked_message_length())
        .map(|mut columns| {
            let mut coefficients = columns.swap_remove(0);
            coefficients.truncate(code.vector_size());
            coefficients
        });

    // Candidates for the committed vector.
    let layouts: Vec<Vec<FieldElement>> = std::iter::once(opening.sent_vector.clone())
        .chain(interpolated)
        .collect();
    let as_univariates = |vector: &[FieldElement]| -> Vec<[FieldElement; 4]> {
        vector[..4 * scheme.m_0]
            .chunks_exact(4)
            .map(|chunk| [chunk[0], chunk[1], chunk[2], chunk[3]])
            .collect()
    };
    let evaluate = |g: &[[FieldElement; 4]]| -> FieldElement {
        g.iter()
            .zip(&alpha)
            .map(|(g_i, alpha_i)| eval_cubic_poly(*g_i, *alpha_i))
            .sum()
    };
    let recovered = layouts.iter().find_map(|vector| {
        let g = as_univariates(vector);
        let padding_is_zero = vector[4 * scheme.m_0..].iter().all(Zero::is_zero);
        (padding_is_zero && evaluate(&g) == blinding_eval && sum_over_hypercube(&g) == sum_g)
            .then_some(g)
    });

    // Without the mask the rounds sum to zero and end in
    // `(Az * Bz - Cz)(alpha) * eq(r, alpha)`.
    let unmasked = recovered.map(|g| {
        let rounds: Vec<[FieldElement; 4]> = masked_rounds
            .iter()
            .enumerate()
            .map(|(i, masked)| {
                let mask = compute_blinding_coefficients_for_round(&g, i, &alpha[..i]);
                std::array::from_fn(|d| masked[d] - rho * mask[d])
            })
            .collect();
        let mut claim = FieldElement::zero();
        for (round, alpha_i) in rounds.iter().zip(&alpha) {
            assert_eq!(
                eval_cubic_poly(*round, FieldElement::zero())
                    + eval_cubic_poly(*round, FieldElement::one()),
                claim
            );
            claim = eval_cubic_poly(*round, *alpha_i);
        }
        let [az, bz, cz] = matrix_evals;
        assert_eq!(claim, (az * bz - cz) * calculate_eq(&r, &alpha));
        rounds
    });

    // The first unmasked round confirms a candidate witness.
    let confirmed = unmasked.as_ref().map(|rounds| {
        let candidate = setup.rebuild_witness(&[]);

        let size = 1 << scheme.m_0;
        let pad = |mut values: Vec<FieldElement>| {
            values.resize(size, FieldElement::zero());
            values
        };
        let a = pad(prover.r1cs.a() * candidate.as_slice());
        let b = pad(prover.r1cs.b() * candidate.as_slice());
        let c = pad(prover.r1cs.c() * candidate.as_slice());
        let eq = calculate_evaluations_over_boolean_hypercube_for_eq(&r, size);
        // h_1(2), with the first variable as the high or the low index bit.
        let two = FieldElement::from(2u64);
        let at_two = |pair: &dyn Fn(usize) -> (usize, usize)| -> FieldElement {
            (0..size / 2)
                .map(|i| {
                    let (lo, hi) = pair(i);
                    let line = |values: &[FieldElement]| two * values[hi] - values[lo];
                    line(&eq) * (line(&a) * line(&b) - line(&c))
                })
                .sum()
        };
        let sent = eval_cubic_poly(rounds[0], two);
        at_two(&|i| (i, i + size / 2)) == sent || at_two(&|i| (2 * i, 2 * i + 1)) == sent
    });

    Observed {
        rounds: scheme.m_0,
        unmasked,
        confirmed,
        code: code.clone(),
        opening,
        covector,
    }
}
