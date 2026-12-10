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

"""Dense and ring-sharded SigLIP loss implementations."""

import functools

import jax
from jax.experimental import shard_map
import jax.numpy as jnp


def dense_siglip_loss(zimg, ztxt, temperature, bias):
  """Computes the original all-pairs loss, normalized by positive pairs."""
  logits = jnp.dot(zimg, ztxt.T) * temperature + bias
  signs = -jnp.ones_like(logits) + 2 * jnp.eye(zimg.shape[0])
  return jnp.mean(-jnp.sum(jax.nn.log_sigmoid(signs * logits), axis=-1))


def _tile_sum(zimg, ztxt, temperature, bias, *, positive, valid):
  logits = jnp.dot(zimg, ztxt.T) * temperature + bias
  signs = -jnp.ones_like(logits) + 2 * positive.astype(jnp.zeros(()).dtype)
  per_pair = -jax.nn.log_sigmoid(signs * logits)
  return jnp.sum(jnp.where(valid, per_pair, 0))


def _tiles(zimg, ztxt, chunk_size):
  """Returns a padded text shard and the slice/mask for each tile."""
  local_size = zimg.shape[0]
  tile_size = min(chunk_size, local_size)
  tiles = (local_size + tile_size - 1) // tile_size
  ztxt = jnp.pad(ztxt, ((0, tiles * tile_size - local_size), (0, 0)))
  rows = jnp.arange(local_size)[:, None]
  cols = jnp.arange(tile_size)[None, :]

  def tile(i, text, is_local):
    offset = i * tile_size
    text_tile = jax.lax.dynamic_slice_in_dim(text, offset, tile_size)
    positions = cols + offset
    return text_tile, is_local & (rows == positions), positions < local_size

  return ztxt, tiles, tile_size, tile


def make_chunked_siglip_loss(mesh, chunk_size):
  """Builds the loss on a 1D mesh following the input pipeline's device order.

  Image and text embeddings must be globally paired and evenly sharded along
  their batch dimension. `chunk_size` bounds the number of text embeddings in
  each local dot product. Temperature and bias are replicated.
  """
  if chunk_size < 1 or len(mesh.axis_names) != 1:
    raise ValueError(
        "Chunked SigLIP requires a positive chunk size and a 1D mesh.")
  axis = mesh.axis_names[0]
  size = mesh.shape[axis]
  perm = tuple((i, (i + 1) % size) for i in range(size))
  part = jax.sharding.PartitionSpec
  specs = (part(axis), part(axis), part(), part())

  def rotate(x):
    return jax.lax.ppermute(x, axis, perm)

  def varying(x):
    # Older JAX versions do not track varying manual axes on loop carries.
    return jax.lax.pvary(x, axis) if hasattr(jax.lax, "pvary") else x

  @functools.partial(shard_map.shard_map, mesh=mesh, in_specs=specs,
                     out_specs=part())
  def forward(zimg, ztxt, temperature, bias):
    text, tiles, _, tile = _tiles(zimg, ztxt, chunk_size)
    global_size = zimg.shape[0] * size
    dtype = jnp.result_type(zimg, ztxt, temperature, bias, jnp.zeros(()).dtype)

    def accumulate(text, is_local, total):
      def add(i, subtotal):
        text_tile, positive, valid = tile(i, text, is_local)
        return subtotal + _tile_sum(zimg, text_tile, temperature, bias,
                                    positive=positive, valid=valid)
      return jax.lax.fori_loop(0, tiles, add, total)

    def next_shard(_, carry):
      shard, loss = carry
      shard = rotate(shard)
      return shard, accumulate(shard, False, loss)

    loss = accumulate(text, True, varying(jnp.zeros((), dtype)))
    _, loss = jax.lax.fori_loop(1, size, next_shard, (text, loss))
    return jax.lax.psum(loss, axis) / global_size

  @functools.partial(shard_map.shard_map, mesh=mesh,
                     in_specs=(*specs, part()), out_specs=specs)
  def backward(zimg, ztxt, temperature, bias, cotangent):
    text, tiles, tile_size, tile = _tiles(zimg, ztxt, chunk_size)
    weight = varying(cotangent / (zimg.shape[0] * size))
    # Differentiate each tile's local contribution and reduce scalar gradients
    # once, after the full ring.
    local_temperature, local_bias = varying(temperature), varying(bias)

    def zeros(value):
      return varying(jnp.zeros_like(
          value, dtype=jnp.result_type(value, jnp.float32)))

    def accumulate(text, is_local, grads):
      def add(i, carry):
        img_grad, text_grad, temp_grad, bias_grad = carry
        text_tile, positive, valid = tile(i, text, is_local)
        # Recompute the tile instead of saving its logits in the forward pass.
        f = functools.partial(_tile_sum, positive=positive, valid=valid)
        _, vjp = jax.vjp(f, zimg, text_tile, local_temperature, local_bias)
        gi, gj, gt, gb = vjp(weight)
        offset = i * tile_size
        current = jax.lax.dynamic_slice_in_dim(text_grad, offset, tile_size)
        text_grad = jax.lax.dynamic_update_slice_in_dim(
            text_grad, current + gj, offset, axis=0)
        return img_grad + gi, text_grad, temp_grad + gt, bias_grad + gb
      return jax.lax.fori_loop(0, tiles, add, grads)

    def next_shard(_, carry):
      shard, (gi, gj, gt, gb) = carry
      shard = rotate(shard)
      return shard, accumulate(shard, False, (gi, rotate(gj), gt, gb))

    grads = tuple(map(zeros, (zimg, text, temperature, bias)))
    grads = accumulate(text, True, grads)
    _, (gi, gj, gt, gb) = jax.lax.fori_loop(1, size, next_shard, (text, grads))
    # Each text shard carries a sum of gradients from every image shard.
    # The final hop returns the accumulated gradient to its original device.
    if size > 1:
      gj = rotate(gj)
    return (gi.astype(zimg.dtype), gj[:ztxt.shape[0]].astype(ztxt.dtype),
            jax.lax.psum(gt, axis).astype(temperature.dtype),
            jax.lax.psum(gb, axis).astype(bias.dtype))

  @jax.custom_vjp
  def loss(zimg, ztxt, temperature, bias):
    return forward(zimg, ztxt, temperature, bias)

  def loss_fwd(*args):
    return forward(*args), args

  def loss_bwd(args, cotangent):
    return backward(*args, cotangent)

  loss.defvjp(loss_fwd, loss_bwd)
  return loss
