//! An observer of proofs, shared by the zero-knowledge tests. Uses public
//! APIs and public data only.

use {
    acir::native_types::WitnessMap,
    ark_ff::{Field, Zero},
    bn254_blackbox_solver::Bn254BlackBoxSolver,
    nargo::foreign_calls::DefaultForeignCallBuilder,
    nargo_cli::cli::compile_cmd::compile_workspace_full,
    nargo_toml::{resolve_workspace_from_toml, PackageSelection},
    noir_artifact_cli::fs::inputs::read_inputs_from_file,
    noirc_driver::CompileOptions,
    provekit_backend_bn254::{
        solve_witness_vec,
        witness::{ConstantTerm, LayeredWitnessBuilders, WitnessBuilder},
        Bn254Field, FieldElement, NoirElement, NoirProofScheme, NoirProver, Prove, ProvekitProof,
        Prover, TranscriptSponge, Verifier, Verify,
    },
    provekit_common::{
        utils::sumcheck::{multiply_transposed_by_eq_alpha, transpose_r1cs_matrices},
        HashConfig, WitnessCommitmentMode, R1CS,
    },
    provekit_r1cs_compiler::NoirCompiler,
    serde::Deserialize,
    std::{
        path::{Path, PathBuf},
        sync::Mutex,
    },
    whir::{algebra::embedding::Identity, transcript::ProverState},
};

#[derive(Debug, Deserialize)]
struct NargoToml {
    package: NargoTomlPackage,
}

#[derive(Debug, Deserialize)]
struct NargoTomlPackage {
    name: String,
}

/// Compile the Noir workspace at `path` and return its artifact path.
/// Serialized because test cases share workspaces.
fn compile(path: &Path) -> PathBuf {
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

    let nargo_toml_path = path.join("Nargo.toml").canonicalize().expect("Nargo.toml");
    let workspace =
        resolve_workspace_from_toml(&nargo_toml_path, PackageSelection::DefaultOrAll, None)
            .expect("Resolving workspace");
    compile_workspace_full(&workspace, &CompileOptions::default(), None)
        .expect("Compiling workspace");

    let nargo_toml: NargoToml =
        toml::from_str(&std::fs::read_to_string(nargo_toml_path).expect("Reading Nargo.toml"))
            .expect("Deserializing Nargo.toml");
    path.join(format!("target/{}.json", nargo_toml.package.name))
}

/// The public covectors `a_M = eq(alpha, .)^T M` for `M = A, B, C`, so that
/// `Mz(alpha) = <a_M, z>`.
pub fn alpha_covectors(
    r1cs: &R1CS<FieldElement>,
    alpha: &[FieldElement],
) -> [Vec<FieldElement>; 3] {
    let (at, bt, ct) = transpose_r1cs_matrices(r1cs);
    multiply_transposed_by_eq_alpha(
        &Identity::<FieldElement>::default(),
        &at,
        &bt,
        &ct,
        alpha,
        r1cs,
    )
}

/// Solve the square system `matrix * u = rhs` by Gaussian elimination.
/// `None` if the matrix is singular.
pub fn solve_linear_system(
    mut matrix: Vec<Vec<FieldElement>>,
    mut rhs: Vec<FieldElement>,
) -> Option<Vec<FieldElement>> {
    let n = rhs.len();
    for col in 0..n {
        let pivot = (col..n).find(|&row| !matrix[row][col].is_zero())?;
        matrix.swap(col, pivot);
        rhs.swap(col, pivot);
        let inverse = matrix[col][col].inverse()?;
        for entry in &mut matrix[col][col..] {
            *entry *= inverse;
        }
        rhs[col] *= inverse;
        for row in 0..n {
            if row != col && !matrix[row][col].is_zero() {
                let factor = matrix[row][col];
                let pivot_row = matrix[col].clone();
                for (entry, pivot_entry) in matrix[row].iter_mut().zip(pivot_row).skip(col) {
                    *entry -= factor * pivot_entry;
                }
                let pivot_rhs = rhs[col];
                rhs[row] -= factor * pivot_rhs;
            }
        }
    }
    Some(rhs)
}

/// Rank of `matrix` (rows of equal length) by Gaussian elimination.
pub fn rank(mut matrix: Vec<Vec<FieldElement>>) -> usize {
    let cols = matrix.first().map_or(0, Vec::len);
    let mut rank = 0;
    for col in 0..cols {
        let Some(pivot) = (rank..matrix.len()).find(|&row| !matrix[row][col].is_zero()) else {
            continue;
        };
        matrix.swap(rank, pivot);
        let inverse = matrix[rank][col].inverse().expect("non-zero pivot");
        for row in rank + 1..matrix.len() {
            let factor = matrix[row][col] * inverse;
            let pivot_row = matrix[rank].clone();
            for (entry, pivot_entry) in matrix[row].iter_mut().zip(pivot_row).skip(col) {
                *entry -= factor * pivot_entry;
            }
        }
        rank += 1;
    }
    rank
}

/// A compiled circuit with its keys and one satisfying input.
pub struct Setup {
    scheme:       NoirProofScheme,
    acir_witness: WitnessMap<NoirElement>,
}

impl Setup {
    /// Compile the example at `path` in zero-knowledge witness mode and
    /// execute it on its `Prover.toml`.
    pub fn new(path: &str) -> Self {
        Self::with_mode(path, WitnessCommitmentMode::ZeroKnowledge)
    }

    /// Like [`Self::new`] with an explicit witness mode.
    pub fn with_mode(path: &str, mode: WitnessCommitmentMode) -> Self {
        let path = Path::new(path);
        let circuit_path = compile(path);
        let scheme = NoirCompiler::from_file(&circuit_path, HashConfig::default(), mode)
            .expect("Reading proof scheme");
        let prover = Self::noir_prover(&scheme);

        let (input_map, _) =
            read_inputs_from_file(&path.join("Prover.toml"), prover.witness_generator.abi())
                .expect("Reading inputs");
        let initial_witness = prover
            .witness_generator
            .abi()
            .encode(&input_map, None)
            .expect("Encoding inputs");
        let mut output = Vec::new();
        let mut foreign_call_executor = DefaultForeignCallBuilder {
            output:       &mut output,
            enable_mocks: false,
            resolver_url: None,
            root_path:    None,
            package_name: None,
        }
        .build();
        let acir_witness = nargo::ops::execute_program(
            &prover.program,
            initial_witness,
            &Bn254BlackBoxSolver,
            &mut foreign_call_executor,
        )
        .expect("Executing program")
        .pop()
        .expect("Missing witness results")
        .witness;

        Self {
            scheme,
            acir_witness,
        }
    }

    fn noir_prover(scheme: &NoirProofScheme) -> NoirProver {
        match Prover::from_noir_proof_scheme(scheme.clone()) {
            Prover::Noir(prover) => prover,
            Prover::Mavros(_) => panic!("Expected a Noir prover"),
        }
    }

    /// The prover key.
    pub fn prover(&self) -> NoirProver {
        Self::noir_prover(&self.scheme)
    }

    /// Prove the statement and check that the verifier accepts.
    pub fn prove(&self) -> ProvekitProof<Bn254Field> {
        let proof = self
            .prover()
            .prove_with_witness(self.acir_witness.clone())
            .expect("While proving Noir program statement");
        Verifier::from_noir_proof_scheme(self.scheme.clone())
            .verify(&proof)
            .expect("Verifying proof");
        proof
    }

    /// Rebuild the witness `[w1 | w2]` with the given proof's challenges.
    pub fn rebuild_witness(&self, logup_challenges: &[FieldElement]) -> Vec<FieldElement> {
        let prover = self.prover();
        let mut witness = vec![None; prover.r1cs.num_witnesses_for_solving()];
        // Unused: the challenges are substituted.
        let ds = prover
            .whir_for_witness
            .create_domain_separator()
            .instance(&[0u8; 32]);
        let mut merlin = ProverState::new(&ds, TranscriptSponge::from_config(prover.hash_config));

        let mut next_challenge = logup_challenges.iter();
        let mut substitute = |mut layers: LayeredWitnessBuilders| {
            for layer in &mut layers.layers {
                for builder in &mut layer.witness_builders {
                    if let WitnessBuilder::Challenge(idx) = *builder {
                        let challenge = *next_challenge.next().expect("a challenge per builder");
                        *builder = WitnessBuilder::Constant(ConstantTerm(idx, challenge));
                    }
                }
            }
            layers
        };
        for layers in [
            substitute(prover.split_witness_builders.w1_layers),
            substitute(prover.split_witness_builders.w2_layers),
        ] {
            solve_witness_vec(&mut witness, layers, &self.acir_witness, &mut merlin)
                .expect("Solving witness");
        }
        assert!(next_challenge.next().is_none(), "unused LogUp challenge");

        witness[..prover.r1cs.num_witnesses()]
            .iter()
            .map(|value| value.expect("Unsolved witness"))
            .collect()
    }
}
