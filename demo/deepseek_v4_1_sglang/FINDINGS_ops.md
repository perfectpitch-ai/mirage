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
