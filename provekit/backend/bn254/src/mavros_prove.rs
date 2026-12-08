//! Mavros WHIR proving for bn254. It composes the generic proving primitives
//! from `provekit-prover` (`run_zk_sumcheck_prover`, `prove_from_alphas`).
//!
//! TODO: make field-generic and fold into `WhirR1CSProver<P>`; the Mavros VM
//! is generic over its field.

use {
    crate::{Bn254Field, FieldElement, MavrosColumnMap, TranscriptSponge},
    anyhow::{ensure, Result},
    ark_ff::{One, Zero},
    mavros_artifacts::{ConstraintsLayout, WitnessLayout},
    mavros_vm::interpreter::{run_ad, WitgenResult},
    provekit_common::{
        prefix_covector::expand_powers,
        utils::sumcheck::calculate_evaluations_over_boolean_hypercube_for_eq, PublicInputs,
        WhirR1CSProof, WhirR1CSScheme,
    },
    provekit_prover::{
        is_exceptional_sumcheck_point, prove_from_alphas_ctx, run_zk_sumcheck_prover,
        ProveFromAlphasCtx, SparkQueryData, WhirR1CSCommitment,
    },
    tracing::instrument,
    whir::{algebra::embedding::Identity, transcript::ProverState},
};

pub trait MavrosR1CSProver {
    #[allow(clippy::too_many_arguments)]
    fn prove_mavros(
        &self,
        merlin: ProverState<TranscriptSponge>,
        witgen: WitgenResult<FieldElement>,
        commitments: Vec<WhirR1CSCommitment<Bn254Field>>,
        public_inputs: &PublicInputs<FieldElement>,
        witness_layout: WitnessLayout,
        constraints_layout: ConstraintsLayout,
        binary: &[u64],
        column_map: &MavrosColumnMap,
        randomizers: &[FieldElement],
    ) -> Result<WhirR1CSProof>;

    /// Like [`Self::prove_mavros`], but also produces the SPARK query data as
    /// a side output (the transcript is identical either way).
    #[allow(clippy::too_many_arguments)]
    fn prove_mavros_with_spark(
        &self,
        merlin: ProverState<TranscriptSponge>,
        witgen: WitgenResult<FieldElement>,
        commitments: Vec<WhirR1CSCommitment<Bn254Field>>,
        public_inputs: &PublicInputs<FieldElement>,
        witness_layout: WitnessLayout,
        constraints_layout: ConstraintsLayout,
        binary: &[u64],
        column_map: &MavrosColumnMap,
        randomizers: &[FieldElement],
    ) -> Result<(WhirR1CSProof, SparkQueryData<Bn254Field>)>;
}

impl MavrosR1CSProver for WhirR1CSScheme<Bn254Field> {
    #[instrument(skip_all)]
    fn prove_mavros(
        &self,
        merlin: ProverState<TranscriptSponge>,
        witgen: WitgenResult<FieldElement>,
        commitments: Vec<WhirR1CSCommitment<Bn254Field>>,
        public_inputs: &PublicInputs<FieldElement>,
        witness_layout: WitnessLayout,
        constraints_layout: ConstraintsLayout,
        binary: &[u64],
        column_map: &MavrosColumnMap,
        randomizers: &[FieldElement],
    ) -> Result<WhirR1CSProof> {
        let (proof, _) = prove_mavros_inner(
            self,
            merlin,
            witgen,
            commitments,
            public_inputs,
            witness_layout,
            constraints_layout,
            binary,
            column_map,
            randomizers,
            false,
        )?;
        Ok(proof)
    }

    #[instrument(skip_all)]
    fn prove_mavros_with_spark(
        &self,
        merlin: ProverState<TranscriptSponge>,
        witgen: WitgenResult<FieldElement>,
        commitments: Vec<WhirR1CSCommitment<Bn254Field>>,
        public_inputs: &PublicInputs<FieldElement>,
        witness_layout: WitnessLayout,
        constraints_layout: ConstraintsLayout,
        binary: &[u64],
        column_map: &MavrosColumnMap,
        randomizers: &[FieldElement],
    ) -> Result<(WhirR1CSProof, SparkQueryData<Bn254Field>)> {
        let (proof, queries) = prove_mavros_inner(
            self,
            merlin,
            witgen,
            commitments,
            public_inputs,
            witness_layout,
            constraints_layout,
            binary,
            column_map,
            randomizers,
            true,
        )?;
        let queries = queries
            .ok_or_else(|| anyhow::anyhow!("SPARK query data must be produced when requested"))?;
        Ok((proof, queries))
    }
}

#[instrument(skip_all)]
#[allow(clippy::too_many_arguments)]
fn prove_mavros_inner(
    scheme: &WhirR1CSScheme<Bn254Field>,
    mut merlin: ProverState<TranscriptSponge>,
    witgen: WitgenResult<FieldElement>,
    commitments: Vec<WhirR1CSCommitment<Bn254Field>>,
    public_inputs: &PublicInputs<FieldElement>,
    witness_layout: WitnessLayout,
    constraints_layout: ConstraintsLayout,
    binary: &[u64],
    column_map: &MavrosColumnMap,
    randomizers: &[FieldElement],
    produce_spark_query: bool,
) -> Result<(WhirR1CSProof, Option<SparkQueryData<Bn254Field>>)> {
    ensure!(!commitments.is_empty(), "Need at least one commitment");

    let blinding = commitments[0]
        .blinding
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("c1 must carry blinding state"))?;

    // The randomizer gates `r_1 * 1 = r_1`, `1 * r_2 = r_2`, `r_3 * 0 = 0`
    // follow the VM's constraints.
    let num_constraints = constraints_layout.size();
    let WitgenResult {
        mut out_a,
        mut out_b,
        mut out_c,
        ..
    } = witgen;
    if let &[r_1, r_2, r_3] = randomizers {
        ensure!(
            out_a.len() == num_constraints,
            "Mavros wrote {} constraint rows, expected {num_constraints}",
            out_a.len()
        );
        let (zero, one) = (FieldElement::zero(), FieldElement::one());
        out_a.extend([r_1, one, r_3]);
        out_b.extend([one, r_2, zero]);
        out_c.extend([r_1, r_2, zero]);
    } else {
        ensure!(randomizers.is_empty(), "expected no or three randomizers");
    }

    // `g` is committed separately in the extension field; open `blinding_eval`
    // against the blinding vector (g flattened at offset 0).
    let (alpha, blinding_eval) = run_zk_sumcheck_prover(
        &Identity::new(),
        [out_a, out_b, out_c],
        &mut merlin,
        scheme.m_0,
        &blinding.polynomial,
        &blinding.vector,
    );

    let eq_alpha = calculate_evaluations_over_boolean_hypercube_for_eq(&alpha, 1 << alpha.len());
    let (ad_a, ad_b, ad_c, _) = run_ad(
        binary,
        &eq_alpha[..constraints_layout.size()],
        witness_layout,
        constraints_layout,
        None,
    )?;
    let mut alphas = [ad_a, ad_b, ad_c].map(|d| column_map.permute(d));
    if !randomizers.is_empty() {
        ensure!(
            !is_exceptional_sumcheck_point(&alpha),
            "sumcheck point has a coordinate in {{0, 1}}: the alpha evaluations would not be \
             randomized; prove again"
        );
        // The gates' weights: the randomizer columns follow the VM's w1, the
        // constant is column 0.
        let [e_1, e_2, e_3] = std::array::from_fn(|i| eq_alpha[num_constraints + i]);
        let zero = FieldElement::zero();
        let [a, b, c] = &mut alphas;
        let w1_size = witness_layout.pre_commitment_size();
        a.splice(w1_size..w1_size, [e_1, zero, e_3]);
        b.splice(w1_size..w1_size, [zero, e_2, zero]);
        c.splice(w1_size..w1_size, [e_1, e_2, zero]);
        a[0] += e_2;
        b[0] += e_1;
    }

    let blinding_weights = expand_powers::<4, _>(&alpha);

    prove_from_alphas_ctx(
        scheme,
        merlin,
        ProveFromAlphasCtx {
            alphas,
            blinding_eval,
            blinding_weights,
            commitments,
            spark_row: produce_spark_query.then_some(alpha),
        },
        public_inputs,
    )
}
