//! The sumcheck blinding polynomial `g` must stay hidden.
//!
//! `g` is committed with the non-hiding `whir_blinding` configuration. The
//! observer interpolates it from the opened codeword rows and unmasks the
//! sumcheck round polynomials.

mod zk_shared;

use {
    ark_ff::{One, Zero},
    provekit_backend_bn254::{Bn254Field, FieldElement},
    provekit_common::{
        prefix_covector::{build_prefix_covectors, linear_form_refs},
        utils::sumcheck::{
            calculate_eq, calculate_evaluations_over_boolean_hypercube_for_eq, eval_cubic_poly,
        },
        FieldHash,
    },
    provekit_prover::{compute_blinding_coefficients_for_round, sum_over_hypercube},
    whir::{
        protocols::geometric_challenge::geometric_challenge,
        transcript::{Proof, VerifierMessage, VerifierState},
    },
    zk_shared::{alpha_covectors, solve_linear_system, Setup},
};

/// Single-commitment circuit without public inputs.
const BASIC: &str = "../../noir-examples/basic";

#[test]
fn proof_does_not_reveal_the_sumcheck_blinding_polynomial() {
    let setup = Setup::new(BASIC);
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
    let blinding_commitment = scheme
        .whir_blinding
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
    scheme
        .whir_witness
        .verify(
            &mut arthur,
            witness_commitment,
            &linear_form_refs(&weights),
            &matrix_evals,
        )
        .expect("witness opening");

    // The opening of the blinding commitment, as in `whir::Config::verify`,
    // up to the in-domain rows of the initial commitment.
    let whir = &scheme.whir_blinding;
    assert_eq!(whir.initial_committer.num_vectors(), 1);
    let out_of_domain: Vec<FieldElement> = blinding_commitment
        .out_of_domain
        .rows()
        .map(|row| row[0])
        .collect();
    let _vector_rlc: Vec<FieldElement> = geometric_challenge(&mut arthur, 1);
    let constraint_rlc: Vec<FieldElement> =
        geometric_challenge(&mut arthur, out_of_domain.len() + 1);
    let mut the_sum = constraint_rlc[0] * blinding_eval
        + constraint_rlc[1..]
            .iter()
            .zip(&out_of_domain)
            .map(|(coeff, value)| *coeff * value)
            .sum::<FieldElement>();
    whir.initial_sumcheck
        .verify(&mut arthur, &mut the_sum)
        .expect("initial sumcheck");
    if let Some(round) = whir.round_configs.first() {
        round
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
        .verify(&mut arthur, &[&blinding_commitment.irs])
        .expect("in-domain opening");

    // Each opened row holds one evaluation per interleaved column;
    // interpolate the columns.
    let depth = in_domain.num_columns();
    let message_length = scheme.blinding_domain_size() / depth;
    let mut points: Vec<FieldElement> = Vec::new();
    let mut rows: Vec<&[FieldElement]> = Vec::new();
    for (point, row) in in_domain.points.iter().zip(in_domain.rows()) {
        if !points.contains(point) && points.len() < message_length {
            points.push(*point);
            rows.push(row);
        }
    }
    assert_eq!(
        points.len(),
        message_length,
        "too few distinct opened rows to interpolate"
    );
    let vandermonde: Vec<Vec<FieldElement>> = points
        .iter()
        .map(|point| {
            std::iter::successors(Some(FieldElement::one()), |power| Some(*power * point))
                .take(message_length)
                .collect()
        })
        .collect();
    let columns: Vec<Vec<FieldElement>> = (0..depth)
        .map(|col| {
            let values = rows.iter().map(|row| row[col]).collect();
            solve_linear_system(vandermonde.clone(), values).expect("distinct points")
        })
        .collect();

    // The committed vector interleaves the columns in one of two ways; the
    // observer tells them apart by `g(alpha)`, which the proof states.
    let layouts: [Vec<FieldElement>; 2] = [
        (0..depth * message_length)
            .map(|i| columns[i / message_length][i % message_length])
            .collect(),
        (0..depth * message_length)
            .map(|i| columns[i % depth][i / depth])
            .collect(),
    ];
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

    assert!(
        unmasked.is_none(),
        "the opening of the blinding commitment reveals g: the observer holds all {} unmasked \
         sumcheck round polynomials; the first one confirms a candidate witness: {:?}",
        scheme.m_0,
        confirmed
    );
}
