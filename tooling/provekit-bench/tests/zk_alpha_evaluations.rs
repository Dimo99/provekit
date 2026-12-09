//! The evaluations `Az(alpha)`, `Bz(alpha)`, `Cz(alpha)` a proof sends in the
//! clear must differ from the sums `<eq(alpha, .)^T M, z>` over the witness
//! `z` that an observer rebuilds from the inputs.

use {
    acir::native_types::{Witness, WitnessMap},
    bn254_blackbox_solver::Bn254BlackBoxSolver,
    nargo::foreign_calls::DefaultForeignCallBuilder,
    nargo_cli::cli::compile_cmd::compile_workspace_full,
    nargo_toml::{resolve_workspace_from_toml, PackageSelection},
    noirc_driver::CompileOptions,
    provekit_backend_bn254::{
        solve_witness_vec, Bn254Field, FieldElement, NoirElement, NoirProofScheme, NoirProver,
        Prove, ProvekitProof, Prover, TranscriptSponge, Verifier, Verify,
    },
    provekit_common::{
        utils::sumcheck::{multiply_transposed_by_eq_alpha, transpose_r1cs_matrices},
        FieldHash, HashConfig, WhirR1CSScheme, WitnessCommitmentMode, R1CS,
    },
    provekit_r1cs_compiler::{MavrosCompiler, NoirCompiler},
    std::path::Path,
    whir::{
        algebra::embedding::Identity,
        transcript::{Proof, ProverState, VerifierMessage, VerifierState},
    },
};

/// `fn main(x: Field, y: pub Field) -> pub Field`, asserting `x^10 == y`.
const POWER: &str = "../../noir-examples/power";

/// The LogUp challenges, `alpha` and the three evaluations of `proof`, read
/// as the verifier reads them.
fn read_alpha_evaluations(
    scheme: &WhirR1CSScheme<Bn254Field>,
    proof: &ProvekitProof<Bn254Field>,
    session_id: Option<[u8; 32]>,
) -> (Vec<FieldElement>, Vec<FieldElement>, [FieldElement; 3]) {
    let public_inputs_hash =
        Bn254Field::hash_public_inputs(scheme.hash_config, &proof.public_inputs.0);
    let mut ds = scheme.create_domain_separator();
    if let Some(session_id) = session_id {
        ds.session_id = session_id;
    }
    let instance = Bn254Field::ext_to_bytes_le(&public_inputs_hash);
    let ds = ds.instance(&instance);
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

    let _ = scheme.whir_witness.receive_commitment(&mut arthur).unwrap();
    let _ = scheme
        .whir_blinding
        .receive_commitment(&mut arthur)
        .unwrap();
    let challenges: Vec<FieldElement> = if scheme.num_challenges > 0 {
        let challenges = arthur.verifier_message_vec(scheme.num_challenges);
        let _ = scheme.whir_witness.receive_commitment(&mut arthur).unwrap();
        challenges
    } else {
        Vec::new()
    };

    let _r: Vec<FieldElement> = arthur.verifier_message_vec(scheme.m_0);
    let _sum_g = message(&mut arthur);
    let _rho: FieldElement = arthur.verifier_message();
    let mut alpha = Vec::with_capacity(scheme.m_0);
    for _ in 0..scheme.m_0 {
        let _round: [FieldElement; 4] = std::array::from_fn(|_| message(&mut arthur));
        alpha.push(arthur.verifier_message());
    }
    let _blinding_eval = message(&mut arthur);
    assert_eq!(message(&mut arthur), public_inputs_hash);
    let _x: FieldElement = arthur.verifier_message();
    let evaluations = std::array::from_fn(|_| message(&mut arthur));
    (challenges, alpha, evaluations)
}

/// `<eq(alpha, .)^T M, z>` for `M = A, B, C`.
fn plain_sums(
    r1cs: &R1CS<FieldElement>,
    alpha: &[FieldElement],
    z: &[FieldElement],
) -> [FieldElement; 3] {
    assert_eq!(z.len(), r1cs.num_witnesses());
    let (at, bt, ct) = transpose_r1cs_matrices(r1cs);
    multiply_transposed_by_eq_alpha(&Identity::default(), &at, &bt, &ct, alpha, r1cs)
        .map(|covector| covector.iter().zip(z).map(|(a, z)| *a * z).sum())
}

fn noir_power_prover() -> (NoirProver, Verifier) {
    let path = Path::new(POWER);
    let nargo_toml = path.join("Nargo.toml").canonicalize().unwrap();
    let workspace =
        resolve_workspace_from_toml(&nargo_toml, PackageSelection::DefaultOrAll, None).unwrap();
    compile_workspace_full(&workspace, &CompileOptions::default(), None).unwrap();
    let scheme = NoirCompiler::from_file(
        path.join("target/basic.json"),
        HashConfig::default(),
        WitnessCommitmentMode::ZeroKnowledge,
    )
    .unwrap();
    let verifier = Verifier::from_noir_proof_scheme(scheme.clone());
    match Prover::from_noir_proof_scheme(scheme) {
        Prover::Noir(prover) => (prover, verifier),
        Prover::Mavros(_) => panic!("expected a Noir prover"),
    }
}

#[test]
fn noir_alpha_evaluations_are_randomized() {
    let (prover, mut verifier) = noir_power_prover();
    let inputs = WitnessMap::from(std::collections::BTreeMap::from([
        (Witness(0), NoirElement::from(2u128)),
        (Witness(1), NoirElement::from(1024u128)),
    ]));
    let mut output = Vec::new();
    let mut foreign_calls = DefaultForeignCallBuilder {
        output:       &mut output,
        enable_mocks: false,
        resolver_url: None,
        root_path:    None,
        package_name: None,
    }
    .build();
    let acir_witness = nargo::ops::execute_program(
        &prover.program,
        inputs,
        &Bn254BlackBoxSolver,
        &mut foreign_calls,
    )
    .unwrap()
    .pop()
    .unwrap()
    .witness;

    let scheme = prover.whir_for_witness.clone();
    let r1cs = prover.r1cs.clone();
    let layers = prover.split_witness_builders.clone();
    let hash_config = prover.hash_config;
    let proof = prover.prove_with_witness(acir_witness.clone()).unwrap();
    verifier.verify(&proof).unwrap();
    let (challenges, alpha, sent) = read_alpha_evaluations(&scheme, &proof, None);
    assert!(challenges.is_empty());

    // The observer's witness. No builder draws a challenge, so the transcript
    // is unused.
    let ds = scheme.create_domain_separator().instance(&[0u8; 32]);
    let mut merlin = ProverState::new(&ds, TranscriptSponge::from_config(hash_config));
    let mut witness = vec![None; r1cs.num_witnesses_for_solving()];
    for layers in [layers.w1_layers, layers.w2_layers] {
        solve_witness_vec(&mut witness, layers, &acir_witness, &mut merlin).unwrap();
    }
    let z: Vec<FieldElement> = witness[..r1cs.num_witnesses()]
        .iter()
        .map(|value| value.unwrap())
        .collect();

    for (sent, plain) in sent.into_iter().zip(plain_sums(&r1cs, &alpha, &z)) {
        assert_ne!(sent, plain);
    }
}

#[test]
fn mavros_alpha_evaluations_are_randomized() {
    let path = Path::new(POWER);
    let scheme = MavrosCompiler::compile(
        path.join("program.mavros"),
        HashConfig::default(),
        WitnessCommitmentMode::ZeroKnowledge,
    )
    .unwrap();
    let NoirProofScheme::Mavros(data) = &scheme else {
        panic!("expected a Mavros scheme");
    };
    let whir = &data.whir_for_witness;

    let proof = Prover::from_noir_proof_scheme(scheme.clone())
        .prove_with_toml(path.join("Prover.toml"))
        .unwrap();
    Verifier::from_noir_proof_scheme(scheme.clone())
        .verify(&proof)
        .unwrap();
    let (challenges, alpha, sent) = read_alpha_evaluations(whir, &proof, Some(data.mavros_digest));

    // The observer's witness: the VM's columns, with zeros in any column the
    // key adds to the first commitment.
    let inputs = [FieldElement::from(1u64), FieldElement::from(1u64)];
    let phase1 = mavros_vm::interpreter::run_phase1(
        &data.binary,
        data.witness_layout,
        data.constraints_layout,
        &inputs,
        None,
    )
    .unwrap();
    let mut z = data.column_map.permute(phase1.out_wit_pre_comm.clone());
    z.resize(whir.w1_size, FieldElement::from(0u64));
    z.extend(
        mavros_vm::interpreter::run_phase2(
            phase1,
            &challenges,
            data.witness_layout,
            data.constraints_layout,
        )
        .out_wit_post_comm,
    );

    for (sent, plain) in sent.into_iter().zip(plain_sums(&data.r1cs, &alpha, &z)) {
        assert_ne!(sent, plain);
    }
}
