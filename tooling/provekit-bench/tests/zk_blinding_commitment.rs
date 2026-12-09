//! The sumcheck blinding polynomial `g` must stay hidden.
//!
//! An observer reads the opening of the `whir_blinding` commitment and tries
//! to recover `g` from it. With `g` it unmasks the sumcheck round polynomials.

mod zk_shared;

use {
    ark_ff::{One, Zero},
    provekit_backend_bn254::{Bn254Field, FieldElement},
    provekit_common::{
        prefix_covector::{build_prefix_covectors, linear_form_refs},
        utils::sumcheck::{
            calculate_eq, calculate_evaluations_over_boolean_hypercube_for_eq, eval_cubic_poly,
        },
        FieldHash, WitnessCommitmentMode,
    },
    provekit_prover::{compute_blinding_coefficients_for_round, sum_over_hypercube},
    whir::transcript::{Proof, VerifierMessage, VerifierState},
    zk_shared::{alpha_covectors, solve_linear_system, Setup},
};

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
}

#[test]
fn proof_does_not_reveal_the_sumcheck_blinding_polynomial() {
    let Observed {
        rounds,
        unmasked,
        confirmed,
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
    let whir_proof = Proof {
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

    // The opening of the blinding commitment, as in zook's basecase `verify`.
    let _batching: FieldElement = arthur.verifier_message();
    let mask_commitment = basecase.is_zk().then(|| {
        let commitment = code
            .receive_commitment(&mut arthur)
            .expect("mask commitment");
        let _mask_inner_product = message(&mut arthur);
        basecase.pow().verify(&mut arthur).expect("proof of work");
        let _gamma: FieldElement = arthur.verifier_message();
        commitment
    });
    // `g` itself in standard mode, `mask + gamma * g` in zero-knowledge mode.
    let sent_vector: Vec<FieldElement> = arthur
        .prover_messages_vec(code.vector_size())
        .expect("sent vector");
    let _sent_randomness: Vec<FieldElement> = arthur
        .prover_messages_vec(code.mask_length() * code.num_messages())
        .expect("sent randomness");
    let commitments: Vec<_> = mask_commitment
        .iter()
        .chain([&blinding_commitment])
        .collect();
    let in_domain = code
        .verify(&mut arthur, &commitments)
        .expect("in-domain opening");

    // The codeword of `g` is a polynomial whose leading coefficients are the
    // committed vector. The observer interpolates it when the opening shows
    // enough distinct rows.
    assert_eq!(in_domain.num_columns(), commitments.len());
    let column = commitments.len() - 1;
    let masked_length = code.masked_message_length();
    let mut points: Vec<FieldElement> = Vec::new();
    let mut values: Vec<FieldElement> = Vec::new();
    for (point, row) in in_domain.points.iter().zip(in_domain.rows()) {
        if !points.contains(point) && points.len() < masked_length {
            points.push(*point);
            values.push(row[column]);
        }
    }
    let interpolated = (points.len() == masked_length).then(|| {
        let vandermonde: Vec<Vec<FieldElement>> = points
            .iter()
            .map(|point| {
                std::iter::successors(Some(FieldElement::one()), |power| Some(*power * point))
                    .take(masked_length)
                    .collect()
            })
            .collect();
        let mut coefficients = solve_linear_system(vandermonde, values).expect("distinct points");
        coefficients.truncate(code.vector_size());
        coefficients
    });

    // Candidates for the committed vector.
    let layouts: Vec<Vec<FieldElement>> =
        std::iter::once(sent_vector).chain(interpolated).collect();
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
    }
}
