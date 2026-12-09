# 环境与运维记录（推理板）

## 2026-12-09 新板 bring-up：NVLS multicast 故障与修复

### 机器

| 项 | 值 |
| --- | --- |
| 实例 | AWS `p6-b300.48xlarge`（KVM 虚拟化） |
| GPU | 8 × **B300 SXM6 AC**，275 GB/卡，NVLink **NV18**（53.125 GB/s/链路，P2P 正常） |
| 驱动 / FM | 620.70.06 / fabricmanager 2.0.0.rel106 |
| CUDA | 13.5（`/usr/local/cuda`） |
| 其他 | 192 核，4 TB 内存，28 TB NVMe（`/opt/dlami/nvme`） |

### 环境安装

- `uv` + CPython 3.12.16 → `/opt/dlami/nvme/saboxu/venvs/sglang`
- `torch 2.14.1+cu130`、`sglang 0.5.6.post3.dev16817+g2118303b0`（main，editable）、
  `sglang-kernel 0.4.11`、`flashinfer-python 0.7.6.post1`、`nvidia-cutlass-dsl 4.8.0`、`cuda-python 13.5.1`
- **`sglang[all]` 需要 Rust**（`rust/sglang-mm` 扩展，cargo 1.100.1）；缺 cargo 时安装在 build 阶段失败：
  `RuntimeError: cargo is required to discover the Rust extension modules`
- `sglang/docker/mega-release-ref.txt` 里 pin 的 commit `77360f1f…` **上游已不存在**（GitHub API 422 / `not our ref`），
  故用 main；main 已带 `sglang.kernels.plugin_kernels.nvidia` 与 `srt/mem_cache/engram`

### 模型与数据

- `deepseek-ai/DeepSeek-V4.1-Flash-1017` → `models/DeepSeek-V4.1-Flash-1017`：**84 文件 / 475.3 GiB**，
  逐文件与 HF manifest 比对，0 缺失、0 大小不符
- Long Code Arena（`JetBrains-Research/lca-*`）→ `data/long-code-arena/`：codegen-small/medium/large、
  project-level-code-completion、ci-builds-repair、module-summarization（5.1 GB）
- `bench32k` 重建：`lca-codegen-medium` + 模型 tokenizer，按文件边界切到 **ISL 26413–31601**（median 29089），
  n=20、osl=512，每仓最多 2 条 → `data/long-code-arena/bench32k/bench32k.jsonl`

### 故障：NVLS multicast 在本实例上建立失败

**现象**（按出现顺序）：

1. PyTorch：`Gracefully skipping multicast initialization`
2. sglang：`the devices report multicast support but symmetric memory gets no multicast mapping; the multicast paths are off`
3. NCCL：先 `NVLS multicast support is available on dev N`，真正绑定时
   `Failed to bind NVLink SHARP (NVLS) Multicast memory ... CUDA error 401 'the operation cannot be performed in the present state'`
4. **401 是 sticky 的**：随后 sglang 的 warmup 在 L0 永久挂住，8 个 rank 全停、GPU 0%

**定位证据**：

- fabricmanager 日志：`cannot find exporter GPU in partition 57082 gpuHandle 0x0`，
  `All GPUs in the partition need to be reset to recover`，本 boot `allocated MLID` **0 次**、失败 6 次
- `nvidia-smi -q`：每卡 `Multicast Pointer: 0`
- 排除项：NVLink 拓扑正常（NV18、P2P true），FM `active`、Fabric `State: Completed / Status: Success`，
  因此**不是链路/fabric 本身不通，而是 multicast team 建不起来**

**无效的尝试**：

| 尝试 | 结果 |
| --- | --- |
| `systemctl restart nvidia-fabricmanager` | 无效，仍 401 |
| 直接 `nvidia-smi --gpu-reset` | `In use by another client`（FM / DCGM / persistenced 占着设备） |
| `NCCL_NVLS_ENABLE=0` | 只避免挂死，不恢复 NVLS（是 workaround，不是修复） |

**有效的修复**（NVIDIA 标准顺序：停 FM → reset → 启 FM）：

```bash
sudo systemctl stop nvidia-fabricmanager
sudo systemctl stop nvidia-dcgm nvidia-persistenced     # 两者都 hold /dev/nvidia*，不停则 reset 报 in use
sudo nvidia-smi --gpu-reset                             # 8/8 "was successfully reset"
sudo systemctl start nvidia-fabricmanager
sudo systemctl start nvidia-dcgm nvidia-persistenced    # 恢复监控/持久化服务
```

**验证**：

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=GRAPH torchrun --nproc_per_node=8 nccl_nvls2.py
```

- all-reduce 1 MB / 4 MB / 32 MB 全部成功，**零 NVLS/multicast 报错**
- fabricmanager 日志出现正常流程：`allocated MLID` → `multicast team ... created` → `released` → `freed MLID successfully`

### 结论与注意事项

- `Multicast Pointer: 0` 在空闲态是**正常**的（multicast team 按需创建/释放），不能作为故障判据；
  判据是 FM 日志里有没有 `allocated MLID` / `cannot find exporter GPU`，以及 NCCL 是否 401。
- 一次失败的 `cuMulticastBindMem` 会把该 rank 的 CUDA context 变成 ILLEGAL_STATE（sticky），
  **必须重启进程**；若 fabric 本身坏了，只有上面的 reset 序列能恢复。
- 这是**节点级**属性：实例 stop/start 之后 fabric 可能再次处于这种状态，重启 FM 不够，需要 reset GPU。
- 操作前确认 GPU 空闲；reset 期间 `nvidia-dcgm`/`nvidia-persistenced` 会短暂下线，完成后必须拉起。

## 2026-12-09 golden dump（bench32k 32K 代码样本）bring-up

目标：用 SGLang 自己的 prefill+decode 跑一条 32K 代码样本，把每层残差、Engram 行、KV 池 dump 成
金标准（格式与旧 `/tmp/dec_ref10` 一致：`layers/L{LL}*.f32`、`layers/step{N}/L{LL}*.f32`、`r{rank}_L{LL}_*.bin`）。

产物：`/opt/dlami/nvme/saboxu/golden/row0`，**5543 文件 / 12 GB**，run 约 8 分钟（JIT 已缓存时）。

### 四个环境坑（按遇到顺序）

| 现象 | 原因 | 修法 |
| --- | --- | --- |
| `ImportError: cannot import name 'PreTrainedConfig'` | sglang main pin `transformers==5.19.0`，实际装了 4.57.1 | `uv pip install transformers==5.19.0`（连带 hf-hub 2.6.0 / tokenizers 0.23.3） |
| `OSError: libz3.so.4.15: cannot open shared object file`（tilelang→tvm） | venv 里 z3 只带 `libz3.so.4.16` | 兼容软链 `/opt/dlami/nvme/saboxu/lib/libz3.so.4.15 -> .../z3/lib/libz3.so.4.16`，加进 `LD_LIBRARY_PATH` |
| pyo3 `Python stdout len didn't return expected number of lines: 5` | 把 cargo 放进 PATH 后，V4.1 的 **Rust 图像处理器在启动时现场编译**并失败 | **PATH 里不要放 cargo**；没有 cargo 时自动回退 PIL，正常 |
| 首次运行"卡住"十几分钟、GPU 0% | flashinfer trtllm MoE 的 JIT 编译 + CuTe-DSL autotune（一次性） | 等；产物落 `~/.cache/sglang/.cache/flashinfer`（已迁到 nvme），后续运行不再花 |

### `max_new_tokens` 与实际步数

`Engine.generate(..., temperature=0)` 在真实 EOS 处就停（bench32k 第 0 行第 1 个 token 就是 EOS），
`DSV41_DUMP_STEPS=10` 也只会录到 1 步。`dump_prefill.py` 的 sampling params 现在带 **`ignore_eos: True`**，
N 步金标准就真的跑满 N 步。

### `dump_hook.py` 的两个 gate bug（这轮修的）

1. **Engram 行从不落盘**：`_rec["layers"][f"{lid}_eg_*"]` 只在 `_gate["pref"]` 为真时写，而 chunk 1 的
   `pref` 是 False，后面的 chunk 也不会补。修法：**任何多行 prefill（`x.shape[0] > 1`）都记录**，
   后面的 chunk 覆盖前面的，最后留下的是链条复现位置的那一块；同时打印一次 gate 状态便于诊断。
2. **prefill 整层记录从不落盘**：`_layer_forward` 里记录条件是 `last == _AT`（绝对位置 28496），但
   `_last_pos` 返回的是 **chunk 内相对位置**（实测为 1），条件永不成立 → `_rec` 一直是空的，`layers/`
   下只有 decode step 目录。修法：
   - 记录条件改为 `not dec and t.shape[0] > 1`（每块覆盖，最后一块保留）；
   - 写入时机移到 ModelRunner 层检测到 `seq_lens.max() >= _AT` 的地方（那里本来就在调 `_dump`），
     写一次并置 `done`；删掉"集满 40 层就写"（它会在第一块就置 done、把记录锁死在第一块）。

### 最终目录结构（row 0）

```
golden/row0/
  embed1.f32 broadcast1.f32 embed2.f32 broadcast2.f32   # hc_broadcast 的输入/输出，每 forward 一对
  r{00..07}_L{00..39}_{window_cache,compress_cache,index_k,cmp_state}.bin   # KV 四类池，952 个
  meta_rank{00..07}.json, meta_addr_rank{00..07}.json   # buffer 形状/寻址表
  layers/                                              # prefill 最后一个位置（220 行 + meta）
    L{00..39}.f32            # x_out, [5120]
    L{..}_st.f32             # 4 条 mHC streams, [4,5120]
    L{..}_in.f32             # HC 输入, [4,5120]
    L{..}_inpost/_incomb     # post/comb 系数
    L{01,14}_eg_{emb,x,y}.f32# Engram 三层记录（6 个文件）
  layers/step{1..10}/      # 10 个 decode step，每步 435 文件 + meta.json
```

### Engram 行：decode 不走 `Engram.forward`（第三处 gate bug）

现象：prefill 根目录有 `L01/L14_eg_*.f32`，但 `layers/step{N}/` 里一个都没有；harness 按
`layers/step{t+1}/L{src}_eg_emb.f32` 取，于是 T=8 门禁在 "the dump has no Engram rows" 处停住。

根因：`DeepseekV4Model._hoist_engram_kv` 只在 **decode / target_verify** 阶段生效，它直接

```python
embs = [engram.embed_rows(hash_ids[:, ...], forward_batch, False) for i in layer_ids]
kv   = engram.project(emb)            # side stream
hidden = engram.gate(state.residual, kv, input_ids=...)   # 不是 engram(...)
```

所以 `Engram.forward`（dump_hook 挂的就是它）在 decode 里一次都没被调用；日志里 32 条 gate 全部来自
prefill 的两个 chunk（`pref=False` ×16 / `pref=True` ×16，`step` 恒 0）。

修法（两处）：

1. `embed_rows` 的包装器（本来就有，用于抓 forward 的 rows）增加"非 forward 调用"分支：hoist 路径
   调用的就是它，在那里把该行暂存。
2. **暂存而不是立即写**：hoist 在每一 forward 的第一层之前执行，此时 `_gate["step"]` 还是上一步的
   编号（第一步是 0）——直接写会丢掉 step 1 并把其余错位一格（实测：step2..step10 有、step1 没有）。
   改为在该步 layer 0、`_step[0]` 确定后再把暂存行挂进 `_step_rec`。

结果：`layers/step1..step10/` 每步 437 个文件（435 + `L01_eg_emb.f32` + `L14_eg_emb.f32`），
`eg_emb` 每个 24576 B = 6144 float（[24, 256]），与旧 fixture 一致。

### bench32k prompt 必须结束在代码中间

第一版 prompt 是"完整文件 + `### Task: Continue the file above.`"，模型 greedy 直接吐
**EOS**（token 1 = `<｜end▁of▁sentence｜>`），8 步轨迹是 `[1,1,1,1,2731,...]`——4 个 EOS 当候选 token，
门禁等于没测。构造改成**文件中间按行截断**（二分到 TARGET≈28k token）后，续写变为真实代码：

```
prompt 尾部：    # Update hitcount of all functions reached by the function
greedy 轨迹：\n    logger.info("Updating hit   ->  ids 201,361,38783,33251,1698,7709,81118,8180
```

### 当前 golden（`golden/r0v5`）

```
5563 文件 / 8.3 GB，KV 池 952 个（v41_new 布局），SGLANG_DSV4_KV_LAYOUT=v41_new 导出后 dump
layers/           221（220 行 + meta，含 L01/L14_eg_*）
layers/step1..10  每步 437（含每步的 L01/L14_eg_emb）
golden_row0_new.jsonl   8 步 greedy ids + 每步 top-32（topk[i] 是预测 ids[i] 的分布）
```
