from typing import TypedDict


class Model(TypedDict):
    params_b: float
    weight_bytes: float
    layers: int
    kv_heads: int
    head_dim: int
    kv_bytes: int


class GPU(TypedDict):
    count: int
    memory_gb: float
    bandwidth_tbs: float
    price_per_hour: float


class Workload(TypedDict):
    context_tokens: int
    reserve_gb: float


class Capacity(TypedDict):
    weights_gb: float
    kv_bytes_token: int
    kv_gb_per_seq: float
    max_batch: int
    step_ms: float
    tokens_per_s: float
    user_tokens_per_s: float
    cost_per_m: float


def solve(model: Model, gpu: GPU, workload: Workload) -> Capacity:
    pass
