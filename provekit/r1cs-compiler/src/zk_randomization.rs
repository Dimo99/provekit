//! Witness randomizers for zero-knowledge mode.
//!
//! The prover sends `Az(alpha)`, `Bz(alpha)` and `Cz(alpha)` in the clear, and
//! each is linear in the witness. Three random witnesses, each in one
//! trivially satisfied gate, make them uniform:
//!
//! - `r_1 * 1 = r_1` masks `Az` and `Cz`,
//! - `1 * r_2 = r_2` masks `Bz` and `Cz`,
//! - `r_3 * 0 = 0` masks `Az`.
//!
//! The first two cancel in `Cz - Az - Bz`, so they alone would leave that
//! combination unmasked.

use {
    ark_ff::One,
    provekit_backend_bn254::{
        witness::{WitnessBuilder, WitnessIndexRemapper, NUM_ALPHA_RANDOMIZERS, WITNESS_ONE_IDX},
        FieldElement,
    },
    provekit_common::R1CS,
    std::{collections::HashMap, num::NonZeroU32},
};

/// Append the randomizer witnesses and their gates.
///
/// Run after the optimization passes, which would eliminate the gates.
/// Virtual witnesses are shifted up to make room.
pub fn add_alpha_randomizers(
    r1cs: &mut R1CS<FieldElement>,
    witness_builders: &mut Vec<WitnessBuilder>,
    witness_map: &mut [Option<NonZeroU32>],
) {
    let first = r1cs.num_witnesses();

    if r1cs.num_virtual > 0 {
        let old_to_new: HashMap<usize, usize> = (0..first)
            .map(|idx| (idx, idx))
            .chain((first..first + r1cs.num_virtual).map(|idx| (idx, idx + NUM_ALPHA_RANDOMIZERS)))
            .collect();
        let remapper = WitnessIndexRemapper::from_map(old_to_new);
        for builder in witness_builders.iter_mut() {
            *builder = remapper.remap_builder(builder);
        }
        for entry in witness_map.iter_mut().flatten() {
            let idx = entry.get() as usize;
            if idx >= first {
                *entry = entry.saturating_add(NUM_ALPHA_RANDOMIZERS as u32);
            }
        }
    }

    r1cs.add_witnesses(NUM_ALPHA_RANDOMIZERS);
    witness_builders.extend((first..first + NUM_ALPHA_RANDOMIZERS).map(WitnessBuilder::Randomizer));
    add_alpha_randomizer_gates(r1cs, first);
}

/// Append the gates for randomizers in columns `first..first + 3`.
pub(crate) fn add_alpha_randomizer_gates(r1cs: &mut R1CS<FieldElement>, first: usize) {
    let [r_1, r_2, r_3] = std::array::from_fn(|i| first + i);
    let one = FieldElement::one();
    r1cs.add_constraint(&[(one, r_1)], &[(one, WITNESS_ONE_IDX)], &[(one, r_1)]);
    r1cs.add_constraint(&[(one, WITNESS_ONE_IDX)], &[(one, r_2)], &[(one, r_2)]);
    r1cs.add_constraint(&[(one, r_3)], &[], &[]);
}

#[cfg(test)]
mod tests {
    use {
        super::*,
        ark_ff::{UniformRand, Zero},
        provekit_backend_bn254::witness::SumTerm,
        provekit_common::utils::sumcheck::{
            multiply_transposed_by_eq_alpha, transpose_r1cs_matrices,
        },
        whir::algebra::embedding::Identity,
    };

    /// `w_1 * w_2 = w_3` with the randomizers added.
    fn randomized_product_gate() -> (R1CS<FieldElement>, Vec<WitnessBuilder>) {
        let one = FieldElement::one();
        let mut r1cs = R1CS::new();
        r1cs.add_witnesses(4);
        r1cs.add_constraint(&[(one, 1)], &[(one, 2)], &[(one, 3)]);
        let mut builders = vec![WitnessBuilder::Product(3, 1, 2)];
        add_alpha_randomizers(&mut r1cs, &mut builders, &mut []);
        (r1cs, builders)
    }

    /// Weights of the `randomizers` columns in `Az`, `Bz`, `Cz` at a random
    /// point.
    fn mask_at_random_point(
        r1cs: &R1CS<FieldElement>,
        randomizers: &[usize],
    ) -> [Vec<FieldElement>; 3] {
        let mut rng = ark_std::rand::thread_rng();
        let alpha: Vec<FieldElement> = (0..r1cs.num_constraints().next_power_of_two().ilog2())
            .map(|_| FieldElement::rand(&mut rng))
            .collect();
        let (at, bt, ct) = transpose_r1cs_matrices(r1cs);
        multiply_transposed_by_eq_alpha(&Identity::default(), &at, &bt, &ct, &alpha, r1cs)
            .map(|covector| randomizers.iter().map(|&col| covector[col]).collect())
    }

    fn det3(m: &[Vec<FieldElement>; 3]) -> FieldElement {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    #[test]
    fn gates_hold_for_every_randomizer_value() {
        let (r1cs, builders) = randomized_product_gate();
        assert_eq!(r1cs.num_constraints(), 1 + NUM_ALPHA_RANDOMIZERS);
        assert_eq!(r1cs.num_witnesses(), 4 + NUM_ALPHA_RANDOMIZERS);
        assert_eq!(builders[1..], [4, 5, 6].map(WitnessBuilder::Randomizer));

        let mut rng = ark_std::rand::thread_rng();
        let mut witness = vec![FieldElement::one(), 3.into(), 5.into(), 15.into()];
        witness.extend((0..NUM_ALPHA_RANDOMIZERS).map(|_| FieldElement::rand(&mut rng)));
        let a = r1cs.a() * witness.as_slice();
        let b = r1cs.b() * witness.as_slice();
        let c = r1cs.c() * witness.as_slice();
        for ((a, b), c) in a.into_iter().zip(b).zip(c) {
            assert_eq!(a * b, c);
        }
    }

    #[test]
    fn each_randomizer_appears_only_in_its_own_gate() {
        let (r1cs, _) = randomized_product_gate();
        for (gate, randomizer) in [4, 5, 6].into_iter().enumerate() {
            let row = 1 + gate;
            for matrix in [r1cs.a(), r1cs.b(), r1cs.c()] {
                assert!(matrix
                    .iter()
                    .all(|((r, col), _)| col != randomizer || r == row));
                assert!(matrix
                    .iter_row(row)
                    .all(|(col, _)| col == 0 || col == randomizer));
            }
        }
    }

    #[test]
    fn randomizers_mask_all_three_evaluations() {
        let (r1cs, _) = randomized_product_gate();
        assert!(!det3(&mask_at_random_point(&r1cs, &[4, 5, 6])).is_zero());
    }

    /// The first two gates cancel in `Cz - Az - Bz`; the third does not.
    #[test]
    fn first_two_gates_leave_a_combination_unmasked() {
        let (r1cs, _) = randomized_product_gate();
        let [a, b, c] = mask_at_random_point(&r1cs, &[4, 5]);
        for col in 0..2 {
            assert!((c[col] - a[col] - b[col]).is_zero());
        }
        let [a, b, c] = mask_at_random_point(&r1cs, &[6]);
        assert!(!(c[0] - a[0] - b[0]).is_zero());
    }

    #[test]
    fn virtual_witnesses_make_room_for_the_randomizers() {
        let one = FieldElement::one();
        let mut r1cs = R1CS::new();
        r1cs.add_witnesses(3);
        r1cs.add_constraint(&[(one, 1)], &[(one, 1)], &[(one, 2)]);
        // Witness 3 is virtual.
        r1cs.num_virtual = 1;
        let mut builders = vec![
            WitnessBuilder::Sum(3, vec![SumTerm(None, 1)]),
            WitnessBuilder::Product(2, 3, 1),
        ];
        let mut witness_map = [None, NonZeroU32::new(1), NonZeroU32::new(3)];

        add_alpha_randomizers(&mut r1cs, &mut builders, &mut witness_map);

        let virtual_idx = 3 + NUM_ALPHA_RANDOMIZERS;
        assert_eq!(r1cs.num_witnesses(), virtual_idx);
        assert_eq!(r1cs.num_virtual, 1);
        assert_eq!(builders[..2], [
            WitnessBuilder::Sum(virtual_idx, vec![SumTerm(None, 1)]),
            WitnessBuilder::Product(2, virtual_idx, 1),
        ]);
        assert_eq!(builders[2..], [3, 4, 5].map(WitnessBuilder::Randomizer));
        assert_eq!(witness_map, [
            None,
            NonZeroU32::new(1),
            NonZeroU32::new(virtual_idx as u32)
        ]);
    }
}
