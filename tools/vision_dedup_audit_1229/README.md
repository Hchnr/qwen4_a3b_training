# 单微批内视觉输入去重：离线评估

这是一项**研究候选**，未接入训练。它只讨论在同一 microbatch 内，对实证相同的视觉输入编码一次、把视觉 embedding 展开到每处原始占位；不跨 microbatch 或 optimizer step 缓存，不减少训练样本，不修改语言 loss、图像顺序、文档边界或全词表。尚无训练吞吐或完整模型数值结论。重复程度只反映现有 Action58 fixed 模式，不能外推真实加权数据。

## 20 步 trace 与算量

`count.py` 使用 8 rank `master-16128-core24-headag-attn8-validate24-1229a` 原始 trace 的 step 5–24，根据每样本 `pixels_hash` 和有序 `grid` **仅在其所属 pack 内**分组。总共 **640 pack / 12,560 样本 / 12,560 图像条目**，每包均有 3 个 hash+grid key；1,920 组中每组分别重复 6/7/9/10 次的数量为 1,440/240/160/80。每组里的 `(source,index,epoch)` 和 window key 均完全相同。12,225,088 个原 patch 中，按每包唯一 key 计为 1,868,800（15.2866%）。这是 hash/metadata 代理；后续需以真实 dtype、shape、grid 和完整 pixel 字节验证，不能仅凭来源或 hash 假定任意输入相等。

采用同版本 `qwen_sft.telemetry.dense_coefficients`，读取真实模型 safetensors 头及 vision grid，复算的最高性能对照输入指纹与该 trace 一致。视觉原口径为 35,461.698 TF / 20 步，去掉无像素输入梯度的视觉 stem 后为 35,418.434 TF；如果仅计算每包唯一完整视觉输入，stem 修正后为 **5,414.272 TF**。旧修正总算量 521,440.798 TF / 20 步，在其他项保持不变的假设下，候选算量为 **491,436.636 TF**（94.2459%）。原记录的 FLOPs 口径排除重算、elementwise 等；新增去重/展开/梯度聚合算子也不在此近似中，最终以候选实际执行路径重算。

以 8×989.4 TFLOP/s 为峰值，修正后的 50% 目标步时由 **6.587841 s** 降为 **6.208771 s**。目前最佳无 profiler 筛选为 **7.119965 s/步**，候选需要少 **0.911194 s/步**、约 **14.68% 吞吐增幅**才能达到 50%。这些是基于未来候选执行路径的**目标计算，不是实测或可达性保证**；不得沿用原 521,440.798 TF 分子报告去重后的 MFU。

Nsight 现有样本仅 rank 0/6、第 5/6 步：视觉 pre-process 提交跨度 **376.47/374.89 ms/步**，部分视觉反向跨度 **720.59/770.64 ms/步**。跨度包含空档/通信及可能夹带的异步工作，并非专属视觉 kernel 或可省时间；无法据此估计候选能否达到 6.209 秒。实际输入重建、索引、梯度聚合、allocator 和通信变化都可能影响结果。

## 静态语义与风险

- 固定 Megatron `5c5da125` 的 `get_vision_model_config` 将视觉 `hidden_dropout`、`attention_dropout` 设为 0；不能据此排除所有运行时 RNG 消耗、TE 隐藏状态或 kernel 重排序。真实路径需要对照 RNG 轨迹。
- `Qwen3VLVisionModel` 从每帧 grid 生成局部二维视觉 RoPE 和绝对位置插值，视觉 THD 注意力按帧建立 `cu_seqlens`；模型 config 的 `deepstack_visual_indexes=[]`。重复的像素/grid 可能有独立文档位置，必须先按唯一图片编码，再**按完整原始图像顺序**展开 merger 输出，语言 mRoPE 一直使用原始完整 token 与 grid。实现应对 deepstack 输出也正确展开或 fail closed。
- 数学上展开 `index_select` 的反向应把每次引用的下游梯度按源索引求和，再反传唯一视觉计算。BF16 累加次序、非确定性 kernel、FSDP2 梯度规约和 checkpoint replay 可能改变误差；不是逐位等价的保证。
- 原训练 fixed loader 的 `fetch_cache` 以 `(source,index,epoch)` 缓存窗口，多个线程同时 cache miss 仍可能构造不同对象；不得只比较 Python 对象身份、来源或 hash 就跳过必要验证。Weighted 模式可能有随机增强，必须禁用或证明变换后的完整输入及模型状态相同。

## 复现

```bash
work=/share-mixed/project/eai_pwm/home/hcr/tmp/q35-vision-dedup-worktree-1229
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
PYTHONPATH="$work/src" python "$work/tools/vision_dedup_audit_1229/count.py"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$work/src" \
  "$b/runtime-recovery-1741/venv/bin/python" "$work/tools/vision_dedup_audit_1229/real_pixels_cpu.py"
```

第一条输出共享 tmp 下的 `q35-vision-dedup-analysis-1229/summary.json`。第二条重新构造独立的 `WindowReader` 和 `QwenSFTEncoder`，对 step 5 / 执行 rank 0 / 微批 0 中的 3 个不同 key 各自独立读取两次真实窗口，比较独立存储的 dtype、shape 和 **完整字节**，校验原 trace 的样本及 pack 哈希；然后验证用真实唯一像素索引展开可逐字节重建原 pack，及 CPU FP32 上展开的 autograd 与 index_add 合约。可选 `--save-fixture <共享 tmp 路径>` 保存真实 tensor 供后续门槛读取，不应提交 fixture。合约只读本地共享数据，不初始化 distributed，不使用 GPU；和任何训练/诊断的共享 NFS 时间重叠应标记。

该 CPU 合约覆盖一包、六次独立读取与索引的数学关系，**不验证实际 mRoPE、27 层视觉网络、optimizer 或模型梯度**。2026-12-28 23:23:55–23:26:05 UTC 一次执行退出 0、结果 PASS：三个来源各读两次，独立存储的 input/label/mask/pixel/grid 字节均一致，原 pack 的上述哈希和 grid 与 trace 一致，展开后的完整像素字节一致，CPU FP32 索引 Jacobian 与 `index_add` 精确相同。该时段与另一节点两卡诊断存在共享 NFS 重叠，不作为性能结果。结果文件 `real-pixels-cpu-contract.json` SHA256 为 `8f2b57e4a76959d508001d8521ebbf0d8d355825cca821b2614834294d04ce80`；`summary.json` SHA256 为 `c75c9ba3e61f0871080d732b65d40df3a735a9fe433543cfb68d7a5154269eb0`。若下次依赖或数据不可访问，应如实记录。

为后续真实权重 GPU 门槛，第二次独立重读于 **2026-12-28 23:28:14–23:29:51 UTC** 完成，合约再次 PASS。通过上述 CPU 命令追加 `--out /share-mixed/project/eai_pwm/home/hcr/tmp/q35-vision-dedup-analysis-1229/real-pixels-cpu-fixture-reread.json --save-fixture /share-mixed/project/eai_pwm/home/hcr/tmp/q35-vision-dedup-analysis-1229/real-r0-step5-mb0.pt` 生成 fixture，文件为 120 MiB、SHA256 **`02d61ed41764b13f8f40dfa9620c8ce40bf43b07ccec9b4aa625adae82a12634`**；这份重读 JSON 的 SHA256 为 `18df8b14f7b3a986eca01d8a2371e61103cf076d7de12c7b749b1730bec68e8f`。文件位于共享 tmp，未提交 Git；fixture 含一包原/唯一 pixel、grid 和展开索引，不含语言位置编码，也不能替代完整模型门槛。

## GPU 门槛草案（尚未执行）

在独占节点的两卡上，用真实 checkpoint 视觉模型和真实独立重读的图片，FSDP2、BF16、GA4、三次 GPU AdamW 更新，分别运行原生 A/B 重复及候选 C。初始化模型、参数、输入、模型配置、RNG 和 optimizer 状态必须逐项核验；四个微批包含实际不同 grid/重复模式。对所有原始占位比较视觉输出及分帧位置、输入梯度、每个视觉参数梯度及 FP32 主权重/Adam 矩，并检查 RNG、frame 隔离、缓存生命周期、FSDP hook 次序、无跨微批复用。先独立分析 A/B 自身的误差分布，再预先确定候选比较和长程策略；不能因原生浮点波动大而事后放宽门限。随后完整多模态门槛需比较原样本 tokens、mRoPE、每 token CE、全参数梯度与多步更新。只有通过后才用 24 步原生配对训练，按候选实际视觉计算量重算有效 MFU、审计显存及所有 rank 重试。
