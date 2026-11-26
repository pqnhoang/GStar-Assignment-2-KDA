"""Problem 1: Understand matrix memory in PyTorch (forward only).

Q/K: [B,H,T,Dk], V: [B,H,T,Dv], state: [B,H,Dk,Dv].
This is causal unnormalized linear attention: there is no softmax or denominator.
Read AFTER writing the current token, so the local causal mask is inclusive.
Replace each NotImplementedError with your code. Keep FP32 state/accumulation
(FP64 when inputs are FP64); cast only the returned output to the input dtype.
See Problem 1 in the handout for the derivation and worked example.
"""

import torch
from common import prepare, finish


@torch.no_grad()
def linear_reference_student(query, key, value, scale=None, initial_state=None,
                             output_final_state=False):
    query, key, value, scale, state, _, _ = prepare(
        query, key, value, scale, initial_state)

    out = torch.empty_like(value)

    for t in range(query.shape[2]):
        q = query[:, :, t].to(state.dtype) * scale
        k = key[:, :, t].to(state.dtype)
        v = value[:, :, t].to(state.dtype)

        # --- STUDENT IMPLEMENTATION REQUIRED: P1.RECURRENT.UPDATE ---
        # Add the current key/value outer product to state [B,H,Dk,Dv].
        # S_t = S_{t-1} + k_t v_t^T: [B,H,Dk,1] * [B,H,1,Dv] broadcasts to a
        # rank-one [B,H,Dk,Dv] write. The key picks the rows, the value fills
        # the columns. Adding onto `state` keeps any nonzero initial S_0.
        state = state + k.unsqueeze(-1) * v.unsqueeze(-2)
        # --- END OF STUDENT IMPLEMENTATION ---

        # --- STUDENT IMPLEMENTATION REQUIRED: P1.RECURRENT.READ ---
        # Set o [B,H,Dv] by reading the UPDATED state with q.
        # o_t = S_t^T q_t, i.e. o[v] = sum_k q[k] * S[k, v]. Reading after the
        # write means token t sees its own value (the inclusive diagonal).
        o = (q.unsqueeze(-1) * state).sum(dim=-2)
        # --- END OF STUDENT IMPLEMENTATION ---

        out[:, :, t] = o.to(value.dtype)

    return finish(out, state, output_final_state)


@torch.no_grad()
def linear_chunk_student(query, key, value, scale=None, initial_state=None,
                         output_final_state=False, chunk_size=64):
    query, key, value, scale, state, _, _ = prepare(
        query, key, value, scale, initial_state)
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    out = torch.empty_like(value)

    for start in range(0, query.shape[2], chunk_size):
        end = min(start + chunk_size, query.shape[2])
        q = query[:, :, start:end].to(state.dtype) * scale
        k = key[:, :, start:end].to(state.dtype)
        v = value[:, :, start:end].to(state.dtype)
        rows = torch.arange(end - start, device=query.device)

        # --- STUDENT IMPLEMENTATION REQUIRED: P1.CHUNK.OUTPUT ---
        # Set o [B,H,C,Dv] from the ENTRY state and local scores [B,H,C,C].
        # Use an inclusive causal mask with zero scores above the diagonal.
        # Do not call linear_reference_student or loop over individual tokens.
        #
        # O = Q S_in + tril(Q K^T) V  (Eq. 1.3).
        # - Q S_in reads every write from EARLIER chunks (and S_0) in one product.
        # - tril(Q K^T) V adds this chunk's writes, keeping only key j <= query i.
        # Why the diagonal is included: the recurrence writes k_t v_t^T BEFORE
        # reading, so token t must see its own value. A strict mask (j < i)
        # would drop it, e.g. the worked example's o_1 would become (3,3,3)
        # instead of (5,8,4).
        # Why we read the ENTRY state: S_in holds exactly the tokens before this
        # chunk. S_out would already contain all of this chunk's writes, so they
        # would be counted twice (once there, once in the tril term), and row i
        # would see future tokens j > i from the same chunk.
        causal = rows[:, None] >= rows[None, :]                    # [C,C], inclusive
        scores = (q @ k.transpose(-1, -2)).masked_fill(~causal, 0)  # zero, not -inf
        o = q @ state + scores @ v
        # --- END OF STUDENT IMPLEMENTATION ---

        out[:, :, start:end] = o.to(value.dtype)

        # --- STUDENT IMPLEMENTATION REQUIRED: P1.CHUNK.STATE ---
        # Advance state using this chunk's keys/values, AFTER computing o.
        # S_out = S_in + K^T V  (Eq. 1.4): the sum of the chunk's C outer
        # products k_j v_j^T, computed as one matrix product. The next chunk
        # reads this as its entry state.
        state = state + k.transpose(-1, -2) @ v
        # --- END OF STUDENT IMPLEMENTATION ---

    return finish(out, state, output_final_state)
