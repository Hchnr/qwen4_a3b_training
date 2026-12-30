# Zero-dropout TE RNG single-device diagnostic

On worker GPU 0, guarded attempt `flash-te-single-a01-1230` exited 0 and drained its process tree; locks were released. The node was idle at launch. The unrelated GPU 4/5 workload seen earlier had exited; a different GPU 6 allocation appeared during the final post-exit inventory and was not touched. GPU ownership attribution across NVML PID namespaces remains unproven.

The selected language-attention scope and geometry came from the previously scoped A/A report (SHA256 `8d57a0986271c47f60eefa972f2fcfe49759542460839e086f391826820cec13`): BF16 Q `[96,8,32]`, K/V `[96,2,32]`, THD offsets `[0,44,88,96]`, causal mask, training, dropout 0. The single-rank fixture uses synthetic zero QKV and no FP8. Two consecutive forwards each advanced the default CUDA RNG within the actual `FusedAttention` child scope; the second forward began at the first forward's ending RNG fingerprint. No RNG reset occurred between calls.

This supports a module-scope reproduction only. Hooks do not identify the individual kernel causing the transition. It is not an end-to-end real-data or gradient equivalence test, cannot resolve the previous GDN gradient mismatch, and measures no throughput or MFU. The original world-two A/B failure remains unchanged.

Archive: `/share-mixed/project/eai_pwm/home/hcr/tmp/flash-te-single-a01-evidence-1230.tar.gz`, SHA256 `fa324d0e6e44769a39f9805417e77e098f8fac1c7b6f21e3e3e30a65a62a6530`.
