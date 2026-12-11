"""Exercise the bridge against a real THRML program on CPU."""

import unittest

import jax
import jax.numpy as jnp
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init

from thrml_seismic_bridge import SeismicWrapper


class SeismicBridgeTest(unittest.TestCase):
    def setUp(self):
        self.nodes = [SpinNode() for _ in range(4)]
        self.model = IsingEBM(
            self.nodes,
            list(zip(self.nodes, self.nodes[1:])),
            jnp.array([2.0, -2.0, 2.0, -2.0]),
            jnp.full((3,), 0.25),
            jnp.array(1.0),
        )
        self.key = jax.random.key(7)

    def test_results_match_thrml_with_noncontiguous_free_blocks(self):
        nodes = self.nodes
        free_blocks = [Block([nodes[2], nodes[0]]), Block([nodes[3], nodes[1]])]
        program = IsingSamplingProgram(self.model, free_blocks, [])
        init = hinton_init(jax.random.key(8), self.model, free_blocks, ())
        state = jnp.stack([init[0][1], init[1][1], init[0][0], init[1][0]])
        readout = [Block(nodes)]
        _, anneal_key = jax.random.split(self.key)
        schedule = SamplingSchedule(n_warmup=1, n_samples=1, steps_per_sample=2)
        settled = sample_states(anneal_key, program, schedule, init, [], readout)[0][-1]
        expected_divergence = jnp.sqrt(jnp.count_nonzero(state != settled))
        expected_energy_delta = (
            self.model.energy([settled], readout) - self.model.energy([state], readout)
        )

        wrapper = SeismicWrapper(self.model, stress_factor=0)
        for result in (wrapper.run_protocol(self.key, program, state),
                       wrapper.run_protocol(self.key, program, state)):
            self.assertEqual(int(result["status"]), int(expected_divergence == 0))
            self.assertAlmostEqual(float(result["divergence"]), float(expected_divergence))
            self.assertAlmostEqual(float(result["energy_delta"]), float(expected_energy_delta))

    def test_clamp_survives_a_full_shock(self):
        nodes = self.nodes
        free_blocks = [Block([nodes[0], nodes[2]]), Block([nodes[1]])]
        clamped_blocks = [Block([nodes[3]])]
        program = IsingSamplingProgram(self.model, free_blocks, clamped_blocks)
        state = jnp.array([False, True, False, True])
        wrapper = SeismicWrapper(self.model, stress_factor=1)
        self.assertTrue(bool(jnp.all(wrapper.apply_seismic_shock(self.key, state) == ~state)))
        _, anneal_key = jax.random.split(self.key)
        readout = [Block(nodes)]
        schedule = SamplingSchedule(n_warmup=1, n_samples=1, steps_per_sample=2)
        free = [jnp.array([True, True]), jnp.array([False])]
        settled = sample_states(anneal_key, program, schedule, free, [state[3:]], readout)[0][-1]
        self.assertEqual(bool(settled[3]), True)
        result = wrapper.run_protocol(self.key, program, state)
        self.assertAlmostEqual(float(result["divergence"]), float(jnp.sqrt(jnp.count_nonzero(state != settled))))
        expected_energy_delta = self.model.energy([settled], readout) - self.model.energy([state], readout)
        self.assertAlmostEqual(float(result["energy_delta"]), float(expected_energy_delta))

    def test_rejects_a_continuous_state(self):
        blocks = [Block(self.nodes[::2]), Block(self.nodes[1::2])]
        program = IsingSamplingProgram(self.model, blocks, [])
        with self.assertRaisesRegex(ValueError, "Boolean spin vector"):
            SeismicWrapper(self.model).run_protocol(self.key, program, jnp.zeros(4))


if __name__ == "__main__":
    unittest.main()
