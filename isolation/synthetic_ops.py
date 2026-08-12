"""Hand-built operator statistics, shared by every measurement script.

These are not simulator output. Writing them by hand feeds byte-identical inputs to two
different power models, so any difference in the reported energy comes from the power
model alone.

The four cover the regimes ReGate discusses. A real decode trace would not: all sixteen of
its operators are memory-bound and none touches the interconnect.

  sa_bound_gemm             compute-bound MatMul, systolic array busy ~100%
  decode_gemm_memory_bound  memory-bound MatMul, HBM busy ~100%, array nearly idle
  vu_bound_elementwise      LayerNorm-like op on the vector unit
  ici_collective            collective, both compute units idle

Each is measured under all five gating policies because the defect also reaches pg_power_W,
the residual power a component draws while gated, so every component has to be seen both
busy and idle.
"""

# stats_cls picks the statistics subclass: "einsum" -> EinsumStatistics, which MXU ops
# require; "base" -> OperatorStatistics.
OP_SPECS = [
    {
        "name": "sa_bound_gemm",
        "op_type": "MXU",
        "stats_cls": "einsum",
        "stats": {
            "count": 1,
            "execution_time_ns": 100_000,
            "sa_time_ns": 100_000,
            "vu_time_ns": 12_500,
            "vmem_time_ns": 90_000,
            "memory_time_ns": 20_000,
            "ici_time_ns": 0,
            # 8 SA * 128*128 * 2 flop * 1.7 GHz * 100us  ~= peak; use 90% of it
            "flop_count": int(0.90 * 8 * 128 * 128 * 2 * 1.7e9 * 100e-6),
            "memory_traffic_bytes": 200 * 1024 * 1024,
            "max_vmem_demand_bytes": 100 * 1024 * 1024,
            "num_sa_ops": 1000,
        },
    },
    {
        "name": "decode_gemm_memory_bound",
        "op_type": "MXU",
        "stats_cls": "einsum",
        "stats": {
            "count": 1,
            "execution_time_ns": 100_000,
            "sa_time_ns": 1_000,
            "vu_time_ns": 2_000,
            "vmem_time_ns": 5_000,
            "memory_time_ns": 100_000,
            "ici_time_ns": 0,
            "flop_count": int(0.50 * 8 * 128 * 128 * 2 * 1.7e9 * 1e-6),
            "memory_traffic_bytes": 256 * 1024 * 1024,
            "max_vmem_demand_bytes": 8 * 1024 * 1024,
            "num_sa_ops": 8,
        },
    },
    {
        "name": "vu_bound_elementwise",
        "op_type": "VPU",
        "stats_cls": "base",
        "stats": {
            "count": 1,
            "execution_time_ns": 50_000,
            "sa_time_ns": 0,
            "vu_time_ns": 50_000,
            "vmem_time_ns": 50_000,
            "memory_time_ns": 30_000,
            "ici_time_ns": 0,
            "flop_count": int(0.60 * 6 * 8 * 128 * 1.7e9 * 50e-6),
            "memory_traffic_bytes": 64 * 1024 * 1024,
        },
    },
    {
        "name": "ici_collective",
        "op_type": "ICI_NO_COMPUTE",
        "stats_cls": "base",
        "stats": {
            "count": 1,
            "execution_time_ns": 40_000,
            "sa_time_ns": 0,
            "vu_time_ns": 0,
            "vmem_time_ns": 0,
            "memory_time_ns": 10_000,
            "ici_time_ns": 40_000,
            "flop_count": 0,
            "memory_traffic_bytes": 16 * 1024 * 1024,
        },
    },
]

CHIPS = ["tpuv2", "tpuv3", "tpuv4", "tpuv5e", "tpuv5p", "tpuv6e", "tpuv6p"]

PG_CONFIGS = ["NoPG", "Base", "HW", "Full", "Ideal"]

# component -> the Operator.stats field holding its energy
STATIC_FIELDS = {
    "sa": "static_energy_sa_J",
    "vu": "static_energy_vu_J",
    "sram": "static_energy_sram_J",
    "ici": "static_energy_ici_J",
    "hbm": "static_energy_hbm_J",
    "other": "static_energy_other_J",
}

DYNAMIC_FIELDS = {
    "sa": "dynamic_energy_sa_J",
    "vu": "dynamic_energy_vu_J",
    "sram": "dynamic_energy_sram_J",
    "ici": "dynamic_energy_ici_J",
    "hbm": "dynamic_energy_hbm_J",
    "other": "dynamic_energy_other_J",
}
