"""Seismic stress and re-annealing for THRML Ising models."""

import equinox as eqx
import jax
import jax.numpy as jnp
from thrml import Block, SamplingSchedule, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram


@jax.jit
def _apply_seismic_shock(key, state, stress):
    flips = jax.random.bernoulli(key, stress, state.shape)
    return jnp.logical_xor(state, flips)


@jax.jit
def _verify_crystallization(original_state, re_annealed_state, threshold):
    divergence = jnp.linalg.norm(
        original_state.astype(jnp.float32) - re_annealed_state.astype(jnp.float32)
    )
    return divergence < threshold, divergence


# THRML programs contain JAX arrays and Python graph topology. Filtered JIT
# traces the arrays and keys compilation on the topology, rather than self.
@eqx.filter_jit
def _run_protocol(key, model, program, state, stress, threshold):
    shake_key, anneal_key = jax.random.split(key)
    shaken = _apply_seismic_shock(shake_key, state, stress)
    node_indices = {node: index for index, node in enumerate(model.nodes)}
    spec = program.gibbs_spec
    program_nodes = [node for block in spec.free_blocks + spec.clamped_blocks for node in block]
    if len(program_nodes) != len(node_indices) or set(program_nodes) != set(node_indices):
        raise ValueError("sampling program must cover every model node exactly once")
    free_state = [
        shaken[jnp.array([node_indices[node] for node in block], dtype=jnp.int32)]
        for block in spec.free_blocks
    ]
    clamped_state = [
        state[jnp.array([node_indices[node] for node in block], dtype=jnp.int32)]
        for block in spec.clamped_blocks
    ]

    readout = [Block(model.nodes)]
    # With one observation THRML records the post-warmup state.
    schedule = SamplingSchedule(n_warmup=1, n_samples=1, steps_per_sample=2)
    samples = sample_states(anneal_key, program, schedule, free_state, clamped_state, readout)
    settled = samples[0][-1]

    invariant, divergence = _verify_crystallization(state, settled, threshold)
    return {
        "status": jnp.where(invariant, 1, 0),  # 1 = CRYSTALLINE, 0 = SHATTERED
        "divergence": divergence,
        "energy_delta": model.energy([settled], readout) - model.energy([state], readout),
    }


class SeismicWrapper:
    """Apply independent spin flips, then compare the re-annealed Ising state."""

    def __init__(self, model: IsingEBM, stress_factor=0.1, crystallization_threshold=1e-4):
        if not 0 <= stress_factor <= 1:
            raise ValueError("stress_factor must be a spin-flip probability between 0 and 1")
        self.model = model
        self.stress = stress_factor
        self.threshold = crystallization_threshold

    def apply_seismic_shock(self, key, state):
        """Flip each spin independently with probability stress_factor."""
        return _apply_seismic_shock(key, state, jnp.asarray(self.stress, dtype=jnp.float32))

    def verify_crystallization(self, original_state, re_annealed_state):
        """Compare states by the Euclidean distance between their spin values."""
        return _verify_crystallization(original_state, re_annealed_state, jnp.asarray(self.threshold))

    def run_protocol(self, key, sampler: IsingSamplingProgram, current_state):
        """Re-anneal a flat Boolean spin vector in model.nodes order.

        Pass a sampling program built for the same model. Clamped spins retain
        their original values during both the perturbation and re-annealing.
        """
        state = jnp.asarray(current_state)
        if state.shape != (len(self.model.nodes),) or state.dtype != jnp.bool_:
            raise ValueError("current_state must be a flat Boolean spin vector in model.nodes order")

        return _run_protocol(
            key, self.model, sampler, state,
            jnp.asarray(self.stress, dtype=jnp.float32), jnp.asarray(self.threshold),
        )
