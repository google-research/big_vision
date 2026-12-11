# Copyright 2026 Big Vision Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the dense and ring-sharded SigLIP training loss."""

import functools

from absl.testing import absltest
from absl.testing import parameterized
from big_vision.trainers.proj.image_text import siglip_loss
import jax
import jax.numpy as jnp
import numpy as np
import optax


P = jax.sharding.PartitionSpec
NamedSharding = jax.sharding.NamedSharding


def _unit_rows(array):
  return array / jnp.linalg.norm(array, axis=-1, keepdims=True)


class SiglipLossTest(parameterized.TestCase):

  def _devices(self, count):
    if jax.device_count() < count:
      self.skipTest(f"This case requires {count} JAX devices.")
    return np.array(jax.devices()[:count])

  @parameterized.named_parameters(
      ("single_device_tail", 1, 3, jnp.float32, False),
      ("two_devices_tail", 2, 3, jnp.float32, False),
      ("four_devices_tail", 4, 3, jnp.float32, False),
      ("unit_tiles", 4, 1, jnp.float32, True),
      ("oversized_tile", 4, 64, jnp.float32, True),
      ("mixed_precision", 4, 3, jnp.bfloat16, False),
  )
  def test_value_and_all_gradients(self, count, chunk, dtype, scalar_head):
    mesh = jax.sharding.Mesh(self._devices(count), ("batch",))
    rng = np.random.default_rng(42)

    def embeddings():
      array = rng.normal(size=(20, 16)).astype(np.float32)
      array /= np.linalg.norm(array, axis=-1, keepdims=True)
      sharding = NamedSharding(mesh, P("batch"))
      return jax.device_put(array, sharding).astype(dtype)

    head_shape = () if scalar_head else (1,)
    replicated = NamedSharding(mesh, P())
    temperature = jax.device_put(np.full(head_shape, 7.5, np.float32), replicated)
    bias = jax.device_put(np.full(head_shape, -2.5, np.float32), replicated)
    args = embeddings(), embeddings(), temperature, bias
    sharded = siglip_loss.make_chunked_siglip_loss(mesh, chunk)
    dense = siglip_loss.dense_siglip_loss
    values = [jax.jit(jax.value_and_grad(f, argnums=(0, 1, 2, 3)))(*args)
              for f in (dense, sharded)]
    atol, rtol = (4e-3, 2e-2) if dtype == jnp.bfloat16 else (2e-5, 2e-5)
    for reference, result in zip(*map(jax.tree.leaves, values)):
      self.assertEqual(result.dtype, reference.dtype)
      np.testing.assert_allclose(np.asarray(result, np.float32),
                                 np.asarray(reference, np.float32),
                                 atol=atol, rtol=rtol)

  def test_diagonal_positives_are_not_reused_on_remote_shards(self):
    mesh = jax.sharding.Mesh(self._devices(4), ("batch",))
    # Image i has a single aligned text, on the same device. Reusing a local
    # diagonal on remote devices would assign positives to different examples.
    image = jax.device_put(np.eye(12, dtype=np.float32),
                           NamedSharding(mesh, P("batch")))
    head = [jax.device_put(np.float32(x), NamedSharding(mesh, P()))
            for x in (12.0, -6.0)]
    loss = siglip_loss.make_chunked_siglip_loss(mesh, 2)
    result = jax.jit(loss)(image, image, *head)
    expected = 12 * np.logaddexp(0, -6.0)
    np.testing.assert_allclose(result, expected, atol=1e-6, rtol=1e-6)

  def test_jitted_optimizer_update_with_model_sharding(self):
    devices = self._devices(4)
    train_mesh = jax.sharding.Mesh(devices.reshape(2, 2), ("data", "model"))
    loss_mesh = jax.sharding.Mesh(devices, ("batch",))
    rng = np.random.default_rng(3)
    replicated = NamedSharding(train_mesh, P())
    matrix = NamedSharding(train_mesh, P(None, "model"))
    batch_layout = NamedSharding(loss_mesh, P("batch"))

    def random_array(shape, layout):
      return jax.device_put(rng.normal(size=shape).astype(np.float32), layout)

    params = dict(
        image=random_array((8, 16), matrix),
        text=random_array((8, 16), matrix),
        log_temperature=jax.device_put(np.array([2.0], np.float32), replicated),
        bias=jax.device_put(np.array([-3.0], np.float32), replicated),
    )
    batch = [random_array((20, 8), batch_layout) for _ in range(2)]
    tx = optax.sgd(0.1, momentum=0.9)
    state = params, tx.init(params)
    shardings = jax.tree.map(lambda x: x.sharding, state)

    def update(loss_impl, state, batch):
      params, opt = state

      def objective(params):
        zimg = _unit_rows(batch[0] @ params["image"])
        ztxt = _unit_rows(batch[1] @ params["text"])
        temperature = jnp.exp(params["log_temperature"])
        return loss_impl(zimg, ztxt, temperature, params["bias"])

      loss, grads = jax.value_and_grad(objective)(params)
      updates, opt = tx.update(grads, opt, params)
      return (optax.apply_updates(params, updates), opt), loss

    chunked = siglip_loss.make_chunked_siglip_loss(loss_mesh, 3)
    dense = siglip_loss.dense_siglip_loss
    with train_mesh:
      results = [jax.jit(functools.partial(update, f),
                         out_shardings=(shardings, replicated))(state, batch)
                 for f in (dense, chunked)]
    for reference, result in zip(*map(jax.tree.leaves, results)):
      np.testing.assert_allclose(reference, result, atol=2e-5, rtol=2e-5)
    self.assertFalse(np.array_equal(params["image"], results[1][0][0]["image"]))


if __name__ == "__main__":
  absltest.main()
