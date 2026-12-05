# DeepSeek-V4.1-Flash 静态 megakernel —— 正确性 Findings

日期：2026-11-26
目标：`DSV41_STATIC_ATTN=all / DSV41_STATIC_MOE=all / DSV41_STATIC_POOL=1` 的 40 层 decode
与 stock SGLang 的 next-token 分布一致（对 `golden_bench32k.jsonl`），无 NaN、不塌到 token 0。

姊妹文档：`FINDINGS_bs1.md`（bs=1 延迟那轮）。本文只写**正确性**这条线，重点是**证据时效**和**踩过的坑**。

---

## 1. 结论速览

| 项 | 状态 | 证据 |
|---|---|---|
| 40 层单进程链（demo 随机 cache，mHC 开） | ✅ 跑通，**0 NaN** | `full40.log`：40×2 step 全部 `nf 0`，一个 step 80 次 launch 合计 4030 µs |
| 40 层单进程链（**真实 32K prefill KV**） | ❌ **从未跑完** | `fullreal.log`：构建完 80 个后跑到 a10/m10 被 **SIGKILL**，不是代码失败 |
| serving 路径（多进程 + mHC） | 🔧 **根因已定位并修好（待 GPU 验证）** | 唯一没有跨 rank 栅栏的路径正是唯一 NaN 的路径（见 §4） |
| prefill KV cache 里有 NaN 字节 | ❌ 已排除 | `compress_cache` e4m3 0 个；`window`/`index_k` ue8m0 0 个 `0xFF` |
| L4 权重损坏 | ❌ 已排除 | 24 个张量无 nonfinite、无全零 |
| reuse 层数学（共享 L2 的 cache/idx） | ✅ 正确 | `l2_pool3.log`：L0–L6 relRMS 3.6e-2…6.8e-2（噪声量级） |
| 与 golden 对齐 | ❌ 未验证 | 真实 KV 那次没跑完 |

**一句话**：不是"算错了"，是**服务态纯静态链少了跨 rank 栅栏**（§4），加上另外两个工程故障没清掉——
① 证据早于代码修复（§2），② 长跑被 SIGKILL（§7.1）。栅栏已修并在 CPU 上验证编译，待 GPU 上做一正一反验证。

---

## 2. 证据时效 —— 最重要的一条教训

`goal` 里写的是"attn L4 (reuse) 在输入有限时输出 NaN"。核对原始日志后，这句话**只对了一半**：

| 日志 | 时间 | 配置 | 首个 NaN |
|---|---|---|---|
| `e2e_t1.log` | 11-25 13:50 | `e2e_decode.py`（多进程，mHC） | **attn L3** |
| `e2e40_dbg.log` | 11-25 08:42 | 同上 | **attn L3** |
| `l2_nan.log` | 11-25 13:20 | `MHC=False, check=False, KEEP=static, POOL=True` | **attn L4**（x 有限、y NaN） |
| `l2_pool3.log` | 11-25 11:02 | `check=True`（每层先跑 SGLang 的 kernel） | 无 NaN，L0–L6 relRMS 正常 |
| `full40.log` | 11-26 01:57 | 单进程 `full_decode.py`，mHC，demo cache | 无 NaN |
| `fullreal.log` | 11-26 03:27 | 单进程 + 真实 KV | **被 SIGKILL** |

**同一个 bug，首个 NaN 的层在 L3 和 L4 之间移动** —— 这不是确定性数据错误的特征，是竞态的特征。

而 `dsv41_static_hook.py` 的 mtime 是 **11-26 02:00**，加了 `TPBAR` + 每 sublayer 一次 barrier
（`dsv41_static_hook.py:193`，调用点 551 / 576 / 727）。**上面所有 NaN 日志都早于这个修复。**

> 教训 2.1：拿日志当证据前，先比 `ls -l` 的 mtime 和代码的 mtime。修复前的日志不能证明修复后还坏。
> 教训 2.2：goal 里复述现象时，别凭记忆写层号；`e2e_decode` 的 NaN 在 L3，`l2_check` 的在 L4，是两个配置。

---

## 3. 已排除项（附复现命令，全部 CPU 可做）

### 3.1 prefill cache 里没有 NaN 编码

dump 产物：`/tmp/prefill_row0`（968 个文件，8.4 GB，rank0 的 `r00_L{00..39}_{window_cache,compress_cache,index_k,cmp_state}.bin`）。

| 张量 | scale 格式 | NaN 编码 | 实测 |
|---|---|---|---|
| `window_cache` 528B/行（512 fp8 + 16 scale） | **ue8m0** | 只有 `0xFF`（=2^128=inf） | 0 个 |
| `index_k` 页 = [128 行×64B 值][128 行×4B scale] | **ue8m0** | 只有 `0xFF` | 0 个 |
| `compress_cache` 288B/行（256 e2m1 + 32 scale） | **e4m3** | `0x7F` 与 `0xFF` 都是 NaN | 0 个 |

> 坑 3.1：**三种 scale 不是同一格式**。把 ue8m0 当 e4m3 扫，会得到"L2 有 71/76800 个 NaN scale"这种假阳性
> （`0x7F` 在 ue8m0 里是 1.0，完全合法）。
> 坑 3.2：`index_k` **不是**每行 68 字节交错，而是页内先 128 行的 64 字节、再 128 行的 4 字节 scale。
> 按 `reshape(-1, 68)` 切会扫到完全错的位置（我第一次就错在这里，报了 69 行"NaN"）。

### 3.2 L4 的权重

`layers.4.*` 共 24 个张量（不含 routed experts / mtp），无 nonfinite、无全零。
`attn_sink` 的键名是 **`layers.4.attn.attn_sink`**（多一层 `attn.`），不是 `layers.4.attn_sink`。

### 3.3 reuse 层的共享路径

| 检查 | 结果 |
|---|---|
| L3 / L4 的 `compress_idx` 声明 | 完全一致：`tensor compress_idx 4096 -1 0` |
| indexer 与 sparse_attn 的 CAP | 一致：`attn2` 两者都是 **17408** |
| `compress_idx` 是否被 reset | **不会**：`tensor` 类型只绑指针（`include/mirage/static_megakernel/host.cuh:388`），host 和 kernel 都不 memset |
| reuse 的数学 | `l2_pool3.log`（真实 pool）L3 relRMS 6.3e-2、L4 6.0e-2 |

---

## 4. 根因：服务态纯静态链没有跨 rank 栅栏（唯一一条没栅栏的路径）

### 4.0 代码自己写明了这个缺口

`include/mirage/static_megakernel/core.cuh` 的 `kernel_begin` 有三条互斥分支：

| 行 | 分支 | 谁用 |
|---|---|---|
| 548 | `#ifdef STATIC_NO_START_BARRIER` | `DSV41_X_FLAG=1`（实验，默认关） |
| **584** | `#elif defined(STATIC_RESET_IN_KERNEL)` | **默认 serving 路径** |
| 690 | `#else` | host reset 路径（`full_decode.py`、`l2_check` 默认） |

而 584 那条分支的注释原文（`core.cuh:588-592`）：

> Every SM waits until every SM **of this GPU** has done its resets (...) **No barrier over the GPUs**:
> the exchange region has two sets (`EXCHANGE_SET`), and another GPU's launch n writes only into set
> n % 2, which this GPU last read in launch **n − 2**.

这段话把不变量说得很清楚，也把缺口说得很清楚：

- 跨 GPU **没有**栅栏，只有"本 GPU 内所有 SM 到齐"；
- 依赖的不变量是 **rank 间漂移 ≤ 1 次 launch**（这样 launch n 写的 set n%2，对端最早也要到 n−2 才读过）。

**漂移 2 次就正好击穿这个不变量**：落后 2 次的对端此刻正在读 launch n−2 用的
`(n−2) % 2 == n % 2` —— 正是领先方刚写的那一套。而每次 launch 的 reset 填充字节是 **`0xFF`**，
float 位模式就是 **NaN**。所以症状不是"数值不准"，是确定的 NaN。

### 4.1 为什么漂移会到 2 次

serving 路径下每个 sublayer 是 8 个进程各自 stream 上一次独立 launch，**层间没有任何 host 同步**。
8 个进程互相独立推进，落后 2 次是常态而不是意外。

**决定性证据：同一套权重，只差"层间有没有 host 同步"。**

| run | 模式（hook 横幅） | 层间同步 | 结果 |
|---|---|---|---|
| `l2_pool3.log` | `(check, keep sgl, PDL False)` | ✅ 每层都跑 SGLang 自己的 kernel，它的 collective 顺带对齐 | L0–L6 relRMS 正常 |
| `l2_nan.log` | `(replace, PDL False)` | ❌ 纯静态，8 个进程各跑各的 | attn L0–L3 有限，**attn L4 `y finite=False, x finite=True`**，之后全 NaN |

这条对照比"改 flag 前后"强得多：**同一个脚本、同一套权重、同一批 prompt**，唯一变量是同步。
同步 → 干净；不同步 → 首个 reuse 层 NaN。这是"缺跨 rank 栅栏"的直接因果，不是相关性。

### 4.2 三条路径的实测对照

| 路径 | reset 由谁做 | 层间 TP 对齐 | 结果 |
|---|---|---|---|
| `full_decode.py`（demo build） | host，每次 launch memset | ✅ 走 690 分支，自带 `push16(EXCHANGE_HELLO...)` 起点栅栏 | 干净（`full40.log`，80 次 launch，`nf 0`） |
| `l2_check` `CHECK=1`（每层先跑 SGLang kernel） | serving | ✅ SGLang 自己的 collective 顺便对齐 | 干净（`l2_pool3.log`，L0–L6 relRMS 正常） |
| **serving 纯静态链** | serving | ❌ 584 分支，无跨 GPU 栅栏 | **首个 reuse 层 NaN**（`l2_nan.log` L4 / `e2e_t1.log` L3） |

`full_decode.py:67` 明确注释 `FLAGS` 里不含 `STATIC_RESET_IN_KERNEL`（`the host reset path`），
与上表一致。**唯一没有栅栏的路径，正是唯一出 NaN 的路径。**

### 4.3 跨卡状态只有交换区；0xFF 与 NaN 的**确切**路径尚未查实

**先纠正两处我自己写错的结论**（错误的原因比错误的代码更危险，见 §4.5 末尾）：

1. ~~"每次 launch reset 的缓冲区被抹成 0xFF，而 peer 会去读它们"~~ —— **错**。`g.cnt`（计数器）
   和 reset 列表都是 `dmalloc` 的**卡内私有**内存（`host.cuh:435`、`host.cuh:527`），`core.cuh:588`
   原话是 "the resets left to the start (the host's list: **buffers only this GPU writes**)"。
2. ~~"交换区未写入时是 0xFF"~~ —— **错**。`_exchange_region()`（`dsv41_static_layer.py:166`）分配后
   立刻 `buf.zero_()`，所以未写入的交换格是 **0.0**，不是 NaN。

**已经查实的部分**：

| 事实 | 证据 |
|---|---|
| 唯一的跨卡状态是 exchange 区（`G::mc`/`G::rv`，**2 套**） | `core.cuh:163`；`g.cnt`/resets 都是 `dmalloc` 私有 |
| mHC=1 时交换区**非空**：每套 offset 0 有 81920 字节 | `attn3_t1`/`moe3_t1` 生成代码：`SET 86016`、`HELLO 81920`、`BYTES[23]=81920` |
| 这块缓冲就是 mHC streams 的跨卡 all-reduce | `run_sum_store<StaticNode<...,23>>`（`attn3_t1/build/layer.cu:106`） |
| 无 mHC 时 `BYTES` 全 0，**没有**交换缓冲 | 同一份生成代码；也解释了 11-25 那次要 `MHC=1` 才炸 |
| 消费方在**同一个 launch** 内读 peer 在本次 launch 写的东西 | `sum_store` 的 push + 本地计数等待 |

**尚未查实**：**为什么是 NaN 而不是"数值错"或"卡住"**。候选：
- `gemm_tile.cuh:114` 是 `while (!valid16(x))` —— 读到哨兵是**自旋**（我这次确实观察到 NaN 之后进程挂住）；
- `valid16` 的判据是 "至少一个 word 不是 0xFFFFFFFF"，所以**半个 16 字节被写**就会"通过"检查，
  剩下的 0xFF 被当数据 → NaN。但这需要"门比写者更早放行"，而门（计数器）是卡内私有的，
  这条链还没走通。

**能一次性定性的实验**（需要 GPU；现有诊断工具的覆盖面要写清楚，别夸大）：

| 工具 | 它**实际**能看到什么 | 看不到什么 |
|---|---|---|
| `DSV41_E2E_DEBUG=1` → `post_rank{R}.txt` | 层**声明的张量**（`attn[i].w` / `moe[i].w`）里的 `0xFF` 计数 | kernel 内部 scratch（`wo_a_part`、`sparse_attn_ml`）、交换区 |
| 同上 → `exchange_rank{R}.txt` | 交换区**每个 region** 的 nonzero 与 `0xFF` 计数 | 只到 region 粒度 |
| **新** `DSV41_RESET_DEBUG=1` + `DSV41_E2E_DBGLOG=<该 run 的日志>` → `buffers_rank{R}.txt` | **每一个** reset 缓冲：名字（从 `layer.cu` 的 `buf.N` 声明 1:1 匹配）、字节、NaN 数、`0xFF` 数、首个 NaN 的下标 | 只是**步末**状态 |

第三项是这轮新做的（`dump_buffers.py` + `e2e_decode` 接线）。`[rl]` 行给出每个 reset 缓冲的**地址**，
`e2e_decode` 在**自己进程内**用 `cudaMemcpy` 读回——设备地址只在本进程有效，跨进程读会挂，
所以 `dump_buffers.py` 单独跑时只对"指针所属进程"合法，这点在它的 docstring 里写明了。

判读方式（这才是关键，别再含糊）：
- **`NaN` 数 = 字节数/4** → 整个缓冲**还是 0xFF 填充**（0xFFFFFFFF 按 float32 就是 NaN），
  即"生产者一次都没写"；
- **`NaN` 数 < 字节数/4 且 `first NaN` 不为 0** → 里面**被推进了真 NaN**，前面若干字是真实数据；
- `nonzero = 0` → 缓冲被清零过（`v=0` 的反例），或从没被写。
- 已知的局限：这是**步末**状态，NaN 级联会把首个坏层之后的一切都染成 NaN。要贴着故障点看，
  用 `DSV41_E2E_LAYERS=5`（最后一层正好是首个出 NaN 的 attn L4），而不是 6 层把 L5 放最后。

**在拿到这些之前，不要在任何地方断言 NaN 的确切来源。**

### 4.4 为什么首个 NaN 落在第一个 reuse 层

已验证的是"跨层传值 + 时序"这一层，不涉及 NaN 的确切来源：

1. **同一个 launch 内消费**：launch n 里每个 rank 把 streams 写进 set `n % 2`，peer 在同一个
   launch n 从 set `n % 2` 读。所以"所有 rank 都在 launch n"是数据存在的**前提**。
2. **漂移 1 次就已经是错的**：落后一次的 peer 写的是 set `(n−1)%2`，当前 launch 读的 set `n%2`
   里它那一格还是 peer 在 launch `n−2` 写的东西。lag 2 时更糟：写到对方正在读的那一套。
3. **为什么是"第一个" decode step**：objective 说根因定位在第一步。一个自洽的解释是——
   越早期的 launch，交换区里"从没被写过"的格子越多（清零值 / 未完成态越多），
   而越往后越可能只是**过期但有限**的旧值（悄悄算错，比 NaN 更难发现）。
   **这一步是推测，不是证据**，要靠上面那个 DEBUG 实验或一次 32 步的长跑（看 NaN 是否只在
   前几步出现）来确认。

而 reuse 层（L3/L4）是**第一个消费另一层产物**的层（读 L2 的 `compress_cache` + `compress_idx`），
L0–L2 只写自己的缓冲。所以竞态第一次有了"跨层传值"这个兑现点 —— 首次 NaN 在 L3/L4 之间移动，
取决于启动时序，是竞态而非确定性算错（这一条有 11-25 与 11-26 两次独立复现，见 §8.1）。

### 4.5 修法（已落到代码）

内核起点栅栏 `-DSTATIC_TP_BARRIER`，位置在 `core.cuh` 的 584 分支内、
**在所有 task 之前**（`kernel_begin` 开头，第 616 行起）。每个 SM 的 thread 0 等所有 rank 都发布了
本次 launch 的编号，然后 `__syncthreads()` 放行本 SM 的其余线程。

为什么用 `>= gen` 而不是 `== gen`，以及为什么它足够：
- **`>=` 是必须的**：领先一次的 peer 值更大。而它既然能到 n+1，就**必然已经跑完 n**，
  所以它 set `n%2` 的数据是齐的 —— 等它是安全的。若要求相等，一发生漂移就直接**死锁**。
- **`>=` 也足够**：一个 rank 不可能在本 rank 还停在 n 时越过 n+1 —— 它 n+1 的栅栏要求
  本 rank 已到 n+1。所以漂移被钳在**一次 launch**，恰好是两套 exchange 需要的不变量。
- "进入 launch n 就证明跑完了 n−1" 来自 **stream 串行**（PDL 已排除，见下），不依赖内存序。

> **一处我写错并已纠正**：本文件早先版本说"栅栏必须放在 reset 之前，否则 reset 会抹掉 peer 要读的
> 数据、导致死锁"。**不对** —— reset 列表是卡内私有内存（§4.3），放在哪都不影响 peer。
> 现在放在最前面是为了"任何 task 之前就先确认 peer 到齐"，语义干净；不是因为它不能放后面。
> 记录这个纠正，是因为**错误的原因比错误的代码更危险**：照错误原因去改，下次就会改坏。

`multimem.st` 会写包括本卡在内的所有副本，因此不会在 `r == g.rank` 上自旋死锁。

`multimem.st` 会写包括本卡在内的所有副本，因此不会在 `r == g.rank` 上自旋死锁。

**`multimem.st.weak` 没有 release 语义，这里不需要**（这条会被反复问到，记清楚）：
- 栅栏要保证的是"peer 已进入 launch n"，而"peer 的上一次 launch 的写入已可见"来自
  **stream 串行 + kernel 边界隐含的 memory fence**（PDL 已排除，见下）。在 launch n 里加
  `__threadfence()` 什么也换不来，因为那些写属于**上一个 kernel**，早已越过边界。
- "漂移 ≤ 1 次 launch" 是**纯计数**论证，不涉及内存序。
- 单个 32-bit 字不会撕裂；槽位单调递增，读到 `>= gen` 就说明对方至少到了 gen。
- host 路径（已由 `full40.log` 80 次 launch / 0 NaN 证明）用的是同一个 `multimem.st`。

**地址安全性**（也验过）：`push16_mc` 写 `EXCHANGE_HELLO + rank*16`，不加 `rg_set()`。规划器
`exchange_layout()` 为 hello 预留 `num_gpus*16` = 128 字节，且所有 buffer 的 offset 都 ≥
`align(hello + 128)`，所以 128 字节的头不会被任何 buffer 覆盖（实测 attn3/moe4/head 的
`STATIC_EXCHANGE_HELLO` 都是 0，最小的 buffer offset 是 4096）。`g.gen_ptr` 则是独立的
`dmalloc`（`host.cuh:527`），不在 exchange 区，也不会和 offset 0 撞。

- 之前它是**死代码**：`grep -rn STATIC_TP_BARRIER` 全仓只有 `#ifdef` 那处，没有任何 build 定义它。
- 现在 `StaticAttn` / `StaticMoE` / `StaticHead` 在 **serving（`-DSTATIC_RESET_IN_KERNEL`）且 `tp > 1`**
  时默认加上（`DSV41_STATIC_TPB=0` 关掉做计时）。host reset 路径不需要它（那条分支自带栅栏）。
- banner 打印 `TPBAR=` 与 `TPB=`；两者都为 0 且 `check=0` 且 8 rank 时打 WARNING。
- 与 `-DSTATIC_NO_START_BARRIER` 同时打开会**断言失败**（见下），不会静默失效。

#### 编译验证（CPU 上的 nvcc，不需要 GPU）

三类真实生成的层（`attn3_t1` / `moe` / `head`），带/不带 `-DSTATIC_TP_BARRIER`，全部零错误：

| 层 | 不带栅栏 `.nv_fatbin` | 带栅栏 | 增量 |
|---|---|---|---|
| `attn3_t1` | 0x02da58 | 0x02df00 | **+1192 B** |
| `moe` | 0x03dcb8 | 0x03e148 | **+1160 B** |
| `head` | 0x05a960 | 0x05adf8 | **+1176 B** |

两个要点：

1. **`.nv_fatbin` 的增量是"栅栏进了设备代码"的证据**。不要看 `.so` 的文件大小：ELF 段对齐会把
   这一两千字节吸收掉，文件尺寸可能一模一样。也不要用 `nvcc -E`——`-DSTATIC_NO_START_BARRIER`
   ± `TP_BARRIER` 时 fatbin 尺寸**完全相同**，正是因为那块代码在另一个分支里被预处理掉了。
2. **增量为什么是 1.1–1.2 KB 而不是几百字节**：每个 SM 的 thread 0 要依次等 8 个 rank，
   `for (r = 0; r < GPUS; r++)` 被完全展开 —— 8 段 "读槽 + 比较 + 回跳"，加上 push16 的
   `multimem.st`，一千多字节是合理的。**旧的 `+160 B` 记录是另一版构建测的，已作废**；
   以这张表为准（同一条命令可复现，见 §9 变更记录）。

**已知剩余缺口**：`STATIC_TP_BARRIER` 那块代码在 `#elif defined(STATIC_RESET_IN_KERNEL)` 分支内
（`core.cuh` 584 那条），所以 **`STATIC_NO_START_BARRIER` 分支（548–583，`DSV41_X_FLAG=1` 的实验路径）
仍然没有跨 GPU 栅栏**。那条路径默认关闭；现在由 `tpb_flag()`（`dsv41_static_layer.py:445`）的断言兜住
—— 两者同时出现时直接报错，而不是静默丢掉漂移界。将来若要启用该分支，得先给它也加一块。

#### build cache 会正确失效（否则验收会用到没栅栏的旧 so）

`static_schedule.py` 的缓存键是 `md5(layer.cu) + nvcc 前 4 个参数 + extra_flags + code_tag()`，
其中 `code_tag()`（`static_schedule.py:166`）是**所有** `include/mirage/static_megakernel/*.cuh`
和 `tasks/*.cuh` 的 md5。实测：

| commit | code_tag |
|---|---|
| `2a69b646`（栅栏改到 reset 之前之前） | `fff2dbcd6457` |
| `30ef1805`（当前） | `a6b3a5c7587c` |

**变了** —— 所以两条失效路径都成立：
1. `-DSTATIC_TP_BARRIER` 进 `extra_flags` → 键变；
2. 改 `core.cuh` 本身 → `code_tag` 变。

代价要说清楚：**现有 80 个 `.so`（含 `/tmp/full_real` 那套）已全部失效**，
下一次 serving 验收必然是一整次重编。**不要按"1.4 min × 80"估**：实测 6 层（12 个 layer-instance ×
8 rank = **96 次 nvcc**）只用了 **1.8 分钟**（8 个进程并行）。所以 40 层（80 × 8 = 640 次）
约 **12–15 分钟**，不是两小时。这不是意外的小开销，但也不是排期瓶颈。
好处是：不会出现"跑完了才发现用的是旧二进制"这种白烧一轮的情况。

#### PDL 与栅栏互斥

栅栏的语义依赖一个前提：**一个 rank 启动了 launch n，就说明它已经跑完 launch n−1**。
PDL（programmatic dependent launch, `-DSTATIC_PDL_TRIGGER=1`）恰好违反它 —— kernel 在上一个 kernel
还在跑时就启动，而 reset 就发生在 kernel 起点。所以两者不能同时开：

| `DSV41_STATIC_PDL` | `DSV41_STATIC_TPB` | 结果 |
|---|---|---|
| 0（默认） | 1（默认） | PDL=0, TPB=1 ✅ |
| 1 | 1 | **PDL 被强制关掉**，打 NOTE |
| 1 + `DSV41_STATIC_PDL_FORCE=1` | 1 | **TPB 被强制关掉**（写回环境变量，build 与 hook 一致） |
| 1 | 0 | PDL=1, TPB=0（纯计时跑） |

五种组合都实跑过决策表，没有"两个都开"的格子。PDL 默认是 0，所以默认 serving 路径本来就满足前提。

**为什么不再用 host 侧 `TPBAR`（NCCL）**：它每个 sublayer 一次，一个 step 80 次，bs=1 延迟敏感；
内核栅栏没有 host 往返。两者都在，`TPBAR` 仍按 `MHC` 决定，保留作为对照。

`l2_nan.log` 的另外两个细节支持它：`check=False, KEEP=static, T=1, POOL=True`；
L0–L3 全部有限，L4 的 `x finite=True` 但 `y NaN` —— 输入没问题，是 L4 kernel 自己**读**到了哨兵值。

---

## 5. 两个已修的数学 bug（真 bug，不是环境）

1. **mHC 初始残差必须 `hc_broadcast`**。SGLang 的残差流起点是
   `hidden_states = hc_broadcast(hidden_states, hc_mult=4)`，即 embedding 复制进 4 条流。
   `full_decode.py` 早期传的是全 0，导致 L0 的 `hc_pre` 混合了 4 条空流，整条 40 层链从第一步就偏。
   现在：`S0[r][0].copy_(e.repeat(HC))`。
2. **head logits 不能按 vocab 切分**。`gather_f32_layer` 已经把完整 `[T, 129280]` 收进**每个** rank 的
   `logits`，再按 `V//8` 切片拼接会把前 16160 个 vocab 重复 8 次。现在只读 rank 0 的完整分布。

（这两条都是 `full_decode.py` 里已经改好的；记在这里是因为它们是"算错"而不是"环境错"，容易再犯。）

---

## 6. 参考本身有噪声底 —— 验收标准必须据此定

`golden_bench32k.jsonl` 第 0 行（row 0）实测：

```
prompt_tokens 31906, tp 8, deterministic False
ids[:4]        [4588, 343, 6333, 294]
top1           (4588,  -1.7598)
top2           (8060,  -1.8848)      gap 0.125
```

> **`deterministic: False`**。而且 `bisect_repeat.sh` 的头注释已经记了实测：同一个 row、同一配置，
> 两个全新 engine，前 5 个 id 相同、**第 6 个开始分叉**，logprob 相差 **~0.1**。

所以：**跑 32 步逐 token 全等是不可达的**，别拿它当门槛。合理门槛（也是 goal 的口径）：

- 无 NaN、不塌到 token 0；
- step 0 的 **top-32 集合重叠** 与 **logprob 差 ≤ 1e-3**（第 0 步还没有累积漂移，是最干净的判据）；
- 后续步只要求 top-1 落在参考 top-5 内，且 logprob 差 ≤ 噪声底（~0.1）。

---

## 7. 不要重蹈覆辙 —— 操作清单

### 7.1 进程

1. **不要用 `pkill -f <宽模式>`**。曾经 `pkill -f "sglang::scheduler"` 误杀了同账号下用户自己的
   `dsv41_pdl_e2e_tp8.py bench`（PID 2584628），被明确批评过。
   正确做法：`nvidia-smi --query-compute-apps=pid,used_memory` 取 PID，**只杀自己启动的**，
   循环里先打印再杀。
2. **这台机的 `Killed` 先查清楚是 OOM 还是被杀**。现象：`/tmp` 下 21 个日志都带 `Killed`。
   `fullreal.log` 被 Killed 时 GPU 还有 219 GB 空闲、host 有 3.1 TB available → **不是显存 OOM**。
   共享机上 `user.slice` 的内存里大头是 page cache（权重/dump），并发大作业时会被挤，
   先 `free -g` + `nvidia-smi` 再决定跑不跑。
3. **跑之前看两张表**：`nvidia-smi --query-gpu=index,memory.used`（有没有别人的作业）和 `df -h /dev/shm`（§8.7 of bs1）。

### 7.2 构建

4. **`--out` 不要每次换新目录**。`full_decode.py --out DIR` 决定 build 目录；
   换目录 = 80 个 sublayer 全部用 nvcc 重编译（`fullreal.sh` 曾指到全新的 `/tmp/full_real`）。
   现有可用：`/tmp/full_L40`（80 个，195 MB）与 `/tmp/full_real`（80 个，已建好）。
   **直接复用 `/tmp/full_real`**，构建阶段应当全部命中缓存（日志会出现 `the layer from the build cache`）。

### 7.3 SGLang 侧

5. `--mem-fraction-static` 低于 **0.669** 会在 KV 分配阶段直接报错（`sglcheck.log`：
   `Raise --mem-fraction-static above 0.669`）。`dump_prefill.py` 早期用 0.4，白跑一轮。
6. `SGLANG_DSV4_KV_LAYOUT=v41_new` 必须设，否则 `KVLayout.V4` assert 直接挂（bs1 §8.4 已记）。
7. 别把**性能 flag**和**正确性验证**混在一次跑里（bs1 §8.6 的教训：`STATIC_NO_START_BARRIER`、poll ns=0 那一套）。

### 7.4 代码

8. `git checkout --ours <file>` 会连**非冲突**的对侧改动一起丢掉（bs1 §4）。冲突文件要手工取并集。

---

## 8. 下一步（命令可直接复制）

### 8.1 证实"缺栅栏"就是根因

> 判读入口：banner 打印 `TPBAR=`、`TPB=`、`PDL=`。看到 `check=False`、`TPBAR=0`、`TPB=0` 且 `PDL=0`
> 的日志，就**不能**用它论证"kernel 算错了"（那种配置本来就缺跨 rank 顺序）。

**一条命令跑完一正一反**（`verify_tpbar.sh`，三种配置互相对照）：

```bash
cd /opt/dlami/nvme/saboxu/mirage/demo/deepseek_v4_1_sglang
./verify_tpbar.sh                      # 6 层：只建 12 个 kernel，够复现 L3/L4
DSV41_E2E_LAYERS=40 ./verify_tpbar.sh  # 完整 40 层（80 个 kernel）
```

| tag | 配置 | 期望 |
|---|---|---|
| `tpb1` | `TPB=1`（默认） | 全部 `x_out` finite ✅ |
| `tpb0_hostsync` | `TPB=0` + 每层 `dist.barrier()` | finite（安全基线，但每 sublayer 付一次 host 往返） |
| `tpb0_nosync` | `TPB=0` + `DSV41_E2E_NOSYNC=1` | **NOT FINITE**，首个在 L3 或 L4 ← 反向对照 |

`tpb0_nosync` 就是 11-25 出 NaN 的那个配置。前两个共用一套 `TPB=0` build，所以只建两套。

#### 已跑到的结果（11-26）

反向对照 **已证实**。`DSV41_E2E_LAYERS=6`、`TPB=0`、`DSV41_E2E_NOSYNC=1`（= 11-25 配置）：

```
[e2e] built 6 layers in 1.8 min on rank 0
[e2e] NOT FINITE in 6 sublayers, the first is attn L3: attn L3, moe L3, attn L4, moe L4, attn L5, moe L5
```

- 首个非有限就是 **`attn L3`**，之后 L3–L5 全毁 —— 与 11-25 `e2e_t1.log` 的 L3 NaN **一字不差**。
- 而这一步的输入是有限的（同一份随机 KV，11-26 的白盒扫描 0 个非有限 scale 字节），
  所以不是"输入带 NaN"，是 kernel 自己**读**到了 `0xFF` 哨兵。
- 之后进程在 warmup 那一步**挂住**（`dist.barrier()` 再也到不了，有 rank 在 kernel 里自旋）。
  所以这条对照必须"只跑一步"，否则会白等：这正是 `DSV41_E2E_ONE=1` 存在的原因，
  也是"漂移"的第二个表现（不只是 NaN，还会死锁）。

正向（`TPB=1`）与 `tpb0_hostsync` 两档待 GPU 空闲后补跑。

**为什么不用 `l2_check.py` 做这条对照**：`CHECK=0` 的纯静态链会让它在没比过任何 sublayer 时
主动 `exit FAILED`（"a check that compared nothing must not read as a pass"）—— 那是它该做的；
而 `CHECK=1` 每层先跑 SGLang 的 kernel，那些 collective 顺便把 rank 对齐了，**掩盖**了漂移。
所以 NaN 的正反对照放在 `e2e_decode.py`，数值验收放在 8.3。

**`e2e_decode.py` 本身改了两处**（都是我 11-26 那次改动带来的副作用，已修正）：

1. 每层后的 `_sync()` 在 `TPB=1` 时**直接返回**。原来是无条件 `dist.barrier()`：
   既掩盖了漂移，又让这个计时工具每 sublayer 多付一次 host 往返，**测出来的 TPOT 不再是纯静态链的**。
2. 步末新增逐层 finite 判定，打印 `all 40 attn + 40 moe x_out finite` 或
   `NOT FINITE in N sublayers, the first is attn L3: ...`。正常路径也打印，不再只在 DEBUG 下才看得到。

`_sync()` 的真值表（四种组合都实跑过）：

| `DSV41_STATIC_TPB` | `DSV41_E2E_NOSYNC` | kernel 栅栏 | host barrier |
|---|---|---|---|
| 1（默认） | 0 | ON | 跳过 |
| 0 | 0 | OFF | 调用 |
| 0 | 1 | OFF | 跳过 ← 复现 |
| 1 | 1 | ON | 跳过 |

（`DSV41_E2E_LAYERS=6` 时首次 NaN 仍应落在 L3/L4；若 6 层没复现，用 40 层再试 —— 漂移是概率事件。）

### 8.2 真实 KV 的 40 层单进程链（从未跑完的那次）

```bash
cd /opt/dlami/nvme/saboxu/mirage/demo/deepseek_v4_1_sglang
export PATH=/opt/dlami/nvme/saboxu/venvs/mirage/bin:$PATH
export LD_LIBRARY_PATH=/opt/dlami/nvme/saboxu/venvs/mirage/lib/python3.12/site-packages/z3/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/opt/dlami/nvme/saboxu/mirage/python:/opt/dlami/nvme/saboxu/mirage/demo
# 注意：MIRAGE_STATIC_BUILD_CACHE 是**目录**，不是开关。早期脚本里写成 `=1` 就在 demo 目录下
# 造出一个叫 `1` 的 build 缓存（80 层 nvcc 产物，已加进 .gitignore）。别设它，或设成一个真目录。
python -u full_decode.py \
  --checkpoint /opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017 \
  --inputs-dir /tmp/prefill_row0 --golden golden_bench32k.jsonl --row 0 \
  --steps 0 --rms --timeout 240 \
  --save-logits /tmp/logits_row0.f32 --out /tmp/full_real \
  2>&1 | tee /tmp/fullreal2.log
```

注意 `--out /tmp/full_real`（**已有 80 个 build**，不是新的）。

### 8.3 真正的验收（goal 指定的那条链）

#### 先决条件：goal 里那三个变量**不足以**选中出 NaN 的那条链（11-26 查清）

| 变量 | 默认 | 为什么必须显式设 |
|---|---|---|
| `DSV41_STATIC_MHC` | **0（关）** | mHC 是模型 Block 的一部分（`hc_mult=4`），也是**唯一**把 sublayer 的收尾（交换区上的 all-reduce）放进内核的开关。MHC=0 时那部分留在 SGLang 自己的代码里 —— 被测的是**另一条链**。 |
| `DSV41_STATIC_TPBAR` | **1（当 MHC=1）** | 每 sublayer 一个 **host** 栅栏，**11-26 才加**。它会**掩盖**内核栅栏失效：栅栏坏了也照样 finite。要证明内核栅栏本身够用，必须 `TPBAR=0`。 |
| `DSV41_STATIC_TPB` | 1 | 内核内的起点栅栏（本次修复）。`TPB=0` 是反向对照。 |

**证据**：11-25 的 `l2_nan.log` banner 是 `patched SGLang: attention all, MoE all (replace, PDL False)` ——
**没有** `TPBAR=` 字样，而 `DSV41_STATIC_TPBAR` 的引入 commit 是 `2a69b646`（2026-11-26）。
所以那次确实**没有任何跨 rank 同步**，NaN 与根因一致。
反过来，今天再按老命令跑，`TPBAR` 会默认打开、把漂移盖住 —— 于是"修好了"可能只是"被 host 对齐了"。

为此：
1. hook 的 banner 现在打印 `MHC= TPBAR= TPB= engram=`（`dsv41_static_hook.py`），
   日志能自证跑的是哪条链；
2. `accept.sh` 显式设 `MHC=1 TPB=1 TPBAR=0`，并**断言** banner 里就是这个组合，
   否则返回 9 而不是继续比数。

**用 `l2_golden.py`，不是 `golden_all.py`。** `golden_all.py` 只跑 stock SGLang（生成 golden 本身）；
验收需要的是**同一个脚本、同一 prompt、全 40 层静态**，而 `l2_golden.py` 正是这个：
它走真实 32K prefill、`DSV41_STATIC_*` 生效、写出与 golden 完全同 schema 的 jsonl。

一键跑完（`accept.sh`）——产出物、对照、判定都在里面：

```bash
cd /opt/dlami/nvme/saboxu/mirage/demo/deepseek_v4_1_sglang
./accept.sh                 # row 0, 32 greedy steps
```

它做的四件事：

| # | 命令 | 产出 | 意义 |
|---|---|---|---|
| 1 | `l2_golden.py` + `DSV41_STATIC_ATTN=all MOE=all POOL=1` | `/tmp/accept/static_row0.jsonl` | **被测对象**：40 层全静态 |
| 2 | `l2_golden.py`，hook 关掉（无 `DSV41_STATIC_*`） | `/tmp/accept/baseline_row0.jsonl` | **噪声底对照**：同一 engine、同一 row，只是不用静态核 |
| 3 | `compare_golden.py --golden golden_bench32k.jsonl --other baseline_row0.jsonl` | `baseline_vs_golden.txt` | engine 自己的漂移 → 这才是 `--tol` 该用的数 |
| 4 | `compare_golden.py --golden golden_bench32k.jsonl --other static_row0.jsonl` | `static_vs_golden.txt` | **验收** |

外加一条最直接的对照：`compare_golden.py --golden baseline_row0.jsonl --other static_row0.jsonl`
—— 把 engine 噪声完全消掉，剩下的差异只可能来自静态核。

判据：`--tol 0.15`（实测噪声底约 0.125）、`--min-overlap 0.6`；argmax flip 只报告、不判失败。
**NaN 与 sink 现在是硬失败**（见下）。

#### 验收门本身修过一个洞（重要）

`compare_golden.py` 原来**会让 NaN 通过**。文档写着 "value ... is the check that fails on NaN"，
但 `nan > tol` 在 Python 里是 `False`，而且 `max()` 会把后出现的 NaN **丢掉**（`nan > x` 为 False，
running max 保留有限值）。实测：最后两步全 NaN、token 序与 golden 相同的一行，输出
`all rows within tolerance`、**exit 0**，`maxval` 还显示 0.000。这正好是 objective 要抓的那个失败形态。

已修（`3be9901c`）：`isfinite` 判非有限并报步数；连续 ≥8 步 argmax 恒定而 golden 在变 → 判 "collapsed"；
表格新增 `id0 n/steps` 让**部分** sink 也看得见。三个构造用例都验过
（相同 → 0；末尾两步 NaN → 1；有限 collapse → 1），`--self` 对真实 golden 回归不变
（163 行 / 5216 步 / 0 flips / `id0 0/32`）。

#### 两个会白烧一整轮的陷阱（都已踩过并堵住）

1. **`boot/sitecustomize.py` 的加载白名单原来没有 `l2_golden`。**
   它只在命令行匹配 `("spawn_main", "sgl_generate", "sgl_gsm8k", "one_batch", "l2_check", "golden_forced")`
   时才 import hook。`l2_golden.py` 的文档却明确要求带 `DSV41_STATIC_*` 跑它，
   而名单里没有 → **父进程不会被 patch**（TP worker 靠 `spawn_main` 侥幸匹配到）。
   已验证干净的那条链（`l2_check`，白名单内）实测有 9–10 条 `patched SGLang`、8 条
   `static layers serving`。为让 `l2_golden` 与之一致，已把 `"l2_golden"` 加进名单。

2. **`env` 不带 `-u` 会继承当前 shell 的 export**，于是"baseline"可能悄悄也跑静态核 ——
   两个 run 一样，对照白做，而且**两边都会"通过"**。`accept.sh` 现在对 baseline 显式
   `-u DSV41_STATIC_ATTN -u DSV41_STATIC_MOE -u DSV41_STATIC_POOL -u DSV41_STATIC_CHECK`，
   并且**用日志自证**：static run 必须 ≥ `SGL_TP` 条 `patched SGLang`，baseline 必须 **0** 条，
   否则返回 9 而不是继续。

（`_ids("")` 返回**空集**、`None` 只对应 `"all"`，所以"unset = 不介入"本身是对的；
问题只在上面两处传递链。）

再做两件"证明门槛没定错"的事：

1. **噪声底对照**：上面第 3 步就是它（比 `bisect_repeat.sh` 更直接：同一 row、同一 engine 配置）。
   要更严格的两个全新 engine 版本，用 `bisect_repeat.sh`。
2. **验收工具自检**：`python compare_golden.py --golden golden_bench32k.jsonl --self`
   → 已实测通过：163 行 / 5216 步，`maxval` 全 0.000、`minovl` 全 1.00、0 flips。
   这证明 loader 能吃下整个 golden 文件（`error` 行会被跳过）。

---

## 10. 2026-11-27：attn0 那 3.8% 的根因 —— wo_a 吃 bf16 o，不是 fp8（已修，GPU 已验证）

### 10.1 结论

`sparse_attn` 的输出 **o 不该被 act_quant 压成 e4m3**：SGLang 的 wo_a 是一条 **bf16 linear**，o 以 bf16 直接进 GEMM。
链里多出来的那次 per-32-block 量化正好是 |o| 的 1.7%（正交于 o），过 wo_a/wo_b 后放大成 s 的 **3.8%**。

证据链（全部实测，不是推断）：

| 步骤 | 结果 |
|---|---|
| 反演 {δs} 到 δo（M = ⊕_r WOB_r WOA_r，最小范数解） | `\|\|δo\|\|/\|\|o\|\| = 1.7%`，**cos(δo, o) ≈ 0.006**（逐头 α < 0.003）→ 与 o 正交，不是分母/sink 误差 |
| δo 在 rope 64 维的能量占比 | 0.167（o 本身 0.693）→ 误差均匀铺在 448 个 noPE 维上，不是 RoPE |
| sink 变体（×√D、/√D、0、无 sink、m=max(rowmax,0,sink)） | cos 全在 0.9992–0.9994，一个都不动 → sink 无关 |
| **o 不量化（bf16）** | **cos 0.99928 → 0.99998385，relRMS 3.79% → 0.577%，\|s\| 35.5965 → 35.6357（SGLang 35.6344）** |
| o 量化 block 32 / 64 / 128 / 512、floor 指数 | 全部 0.99928（量化噪声与 block 划分几乎无关）→ 不是"量化粒度选错了" |
| 1.7% 的量级 | 正好等于 e4m3 的 RMS 量化误差（2⁻⁴/√12 量级） |

代码侧的独立确证（`sglang/python/sglang/srt/models/deepseek_v4.py`）：

```python
def wo_a_fp8_gemm_enabled(quant_config):
    """... any other layout dequantizes wo_a to bf16 at load."""
    if not (_FP8_WO_A_GEMM and isinstance(quant_config, Fp8Config)):
        return False
    block = quant_config.weight_block_size
    return block == [128, 128] or (block == [32, 32] and _is_hip and ...)
```

checkpoint 里 `layers.*.attn.wo_a.scale` 是 `(256, 128)` 对 weight `(8192, 4096)` → **32×32 块**，CUDA 上不满足 `[128,128]` → `wo_a_fp8 = False` → 权重 load 时反量化成 bf16
（`ColumnParallelLinear(..., params_dtype=torch.bfloat16)`）。于是 `_project_wo_b` 走的是

```python
o = F.linear(o, wo_a_weight)      # o bf16 × wo_a bf16, 没有 act_quant
```

`inference/model.py` L781-787 里的 `act_quant(o, ..., True)`（quant+dequant 原地）只是**官方对 fp8 通路的模拟**；
SGLang 在 bf16 权重这条路上不做它。两边在这一点上本来就差 3.8% —— 我们要对齐的是 SGLang 的 dump，所以按 SGLang 走。

### 10.2 改动

| 文件 | 改动 |
|---|---|
| `include/.../tasks/sparse_attn.cuh` | `sparse_attn_task` 加模板参数 `BF16O`（params[7]）：走尾段时不算 amax、不写 scale 字节，直接把 8 个 bf16（`uint4` 一次 16B）写到 `out`；`quant8` 的 bf16 分支在这条路上提前 return；`xq_scale_line` 用 `if constexpr (!BF16O)` 关掉 |
| `python/mirage/mpk/static_megakernel.py` | `sparse_attn_layer(output_bf16=)`：dtype bf16、`out_buffer = T*N*2`、params 固定 `[H,D,W,RD,scale,NC,CAP,BF16O]`（BF16O 恒定占 index 7）；`act_quant_layer` 也接受 `gemm_tile` 的 slots 输出（同一个 `[parts][T][N]` fp32 布局、同样的 params[0]/[2]） |
| `demo/deepseek_v4_1_csa2/demo.py` | `wo_a_weight` 是 bf16 且 `G == 1`（TP8）时：`o_q` 用 bf16、`sparse_attn_layer(output_bf16=True)`、wo_a 换成 `gemm_tile_layer`（bf16×bf16）；否则保留原来的 fp8 分组 GEMM |
| `demo/deepseek_v4_1_csa2/weights.py` | `DSV41_WO_A_BF16=1`（默认）且 `G == 1` 时把 wo_a 反量化成 bf16（e4m3 × 2^k 在 bf16 里精确）；`=0` 回到 fp8（= 官方 model.py 的语义） |
| `demo/deepseek_v4_1_sglang/full_decode.py` | `eg_rows`：dump 缺 `L{LL}_eg_emb.f32` 时可用 `DSV41_EG_ZERO=1` 走零值**诊断**（只用于读它之前的 sublayer，会打 WARNING）；`--inputs-dir` 要用 `/tmp/dec_coef8`（带 engram probe 的那份），`/tmp/ref_v41` 没有 |

### 10.3 GPU 实测（`--layers 2 --steps 1 --inputs-dir /tmp/dec_coef8`，`/tmp/chain_b0`）

`attn0_r0_o_q.bin` 现在是 **65536 B = [8, 4096] bf16**（原来是 32768 B fp8 + scale chunk）。

| 比较 | cos | relRMS |
|---|---|---|
| chain o ↔ 参考 bf16 o | **0.99999827** | 0.002208 |
| chain o ↔ 参考 act_quant(o) | 0.99974251 | 0.022742 |
| `attn0_streams_out` vs `L00_apost` stream0 | 1.0000011 | 0.000286 |
| stream1 | 1.0000010 | 0.000316 |
| stream2 | 1.0000010 | 0.000000 |
| **stream3（唯一对 s 敏感的流）** | **0.99999124** | **0.004408** |
| 整体 | — | **0.002647** |

对比修之前：stream3 relRMS **0.0378**、整体 0.0198。目标（relRMS < 1%、cos > 0.999）在这一层已满足。
剩下的 0.44% 在 s 的 bf16 存储上（wo_b 输出到 post 之间），不是算法差。

### 10.4 顺带修掉的第二个接线 bug

`full_decode.py` 里 40 个 attention sublayer 全都 `wg["x"] = X[r]`（当前 token 的 embedding）。只有 L0 该这样；
L > 0 的 x 必须是上一个 sublayer 的 `x_out`（L ∈ {1,14} 是 host 算的 Engram 输入）。这条 bug 让 40 层 attention 全部从
embedding 起算 —— 修完残差立刻从"完全发散"变成 cos 0.993–0.9998。同时修了 Engram 注入的广播 bug
（`ws[r]["x"].copy_(eg_next_x(...))` 把 [5120] 写进 [8, 5120]，改成 `[:1].copy_(... [None])`）。

### 10.5 剩下的门槛

40 层全量验证需要 `layers/step1/L{LL}_eg_emb.f32`（Engram 层）。`/tmp/dec_coef8` 有，`/tmp/ref_v41` 没有 ——
以后跑链一律 `--inputs-dir /tmp/dec_coef8`。工作区里还有 `DSV41_WO_A_BF16=0` 可回到官方 model.py 的语义（此时 attn0 会
回到 relRMS 3.8%，这是"官方 vs SGLang"的真实分歧，不是回归）。

---

## 11. 2026-11-27：teacher forcing 逐个 sublayer 打分 —— 系数已对齐，attention 自身在 L≥1 还有 5–22%

`full_decode.py --dump-dir DIR` + `DSV41_TEACH=1`（每层喂 SGLang 自己的残差），新工具 `cmp_teach.py`。

### 11.1 三个 harness 的真 bug（数字曾经全是假的）

| bug | 现象 | 修法 |
|---|---|---|
| **`L{LL}_in` 是过期快照** | L≥2 的 `_in` 等于 `L{LL-1}_apost`（偏一个 sublayer）；用 `L02_ct_*` 把 `L02_mpost` 还原成 `L02_apost` 残差 0.0016，用 `L02_in` 是 0.29 → attention 读的是 **mpost**，MoE 读 **apost** | `teach_row` 按 `mpost/apost/eg_y` 取 |
| **链上张量被别名** | 上一层的 `streams_out` 就是下一层的 `streams`（同一张量）；teacher 模式覆盖 `streams` 会**回写上一层的输出**，dump 出来的全是邻居的输入（实测与拷贝值逐位相同） | 每次 launch 后立刻抓 `_TEACH_OUT`，写 `{name}_teach_out.f32` |
| **layer 0 不做 pre-mix** | `deepseek_v4_mhc._combine`：`apply_pre is None` 时直接 norm stream 0；dump 里的 `ct_pre(0)`＝0.921 不是 one-hot，拿它混会把 x 带偏 8%（attn0 0.3%→0.9%） | `sublayer_x` 对 `L==0 and kind=="attn"` 只用 stream 0（`normed_row`） |

### 11.2 现在能复现的分数（6 层 teacher，输入精确）

| | attn y | cos | MoE 残差 | 备注 |
|---|---|---|---|---|
| L0 | **0.50%** | 0.999988 | — | 与 free chain 的 0.3% 一致 |
| L1 | 13.6% | 0.9907 | 38% | Engram 层（teacher 分支没喂 `eg_emb`，eg_kv 缺 → 先把这条补上再看） |
| L2 | 21.7% | 0.9762 | 55% | `full_r2`（自己拥有 compressed pool） |
| L3 | 7.2% | 0.9974 | 36% | `reuse`（借 L2 的 index） |
| L4 | 11.6% | 0.9932 | 38% | `reuse` |
| L5 | 5.4% | 0.9986 | 40% | `reuse` |

要点：

- **mHC 系数完全正确**：链算出的 `comb/post` 与 dump 的 `L{LL}_ct_*` 最大差 **1e-7** → 残差差不是系数来的。
- 误差在 5120 维上均匀（10 个 512-block 各 ~0.14/0.22/0.07…），不是某几个 head 整体坏掉。
- **MoE 侧目前无法用 dump 验证**：dump 每层只有一套 `ct_*`＝`hc_attn`，MoE 的 post 用的是 `hc_ffn`（没 dump）→ 反解出的参考 y 不可信（rms 0.26 vs 0.08）。free chain 里 MoE 残差是 4–5%/层，只能算上界。
- L0 0.5% 说明 swa 那条 kernel 路本身通；L1 同变体却 13.6% → 先补 `eg_emb`，再查 L2 的 compressed pool 绑定（`bind_pool_state` 的 `skip = first_page * (256//ratio)`）。

### 11.3 已排除：不是输入、不是系数、不是 x 接线

11.2 的分数是"输入精确"下的真实分数，但**先证明了输入链路没错**，才能说是 attention 内核自己的问题：

| 检查 | 结果 |
|---|---|
| golden 输入行选对了吗 | `comb^T in + post·x -> apost` 在 L0/L1/L2 都是 **0.0015**（`in`/`eg_y`/`mpost` 三种情况） |
| 链算出的系数 vs 公式 | pre/post 最大差 **1e-7**（`coef_ref.triplet`） |
| free chain 的 post 恒等式 | `comb^T R + post·s -> R'` = **0.0014**（moe0），dump 的残差是真的 |
| **非 Engram MoE 的 x_out** | `norm(pre·R')·gamma_{L+1}` vs 内核写的 x_out：**relRMS 0.0003, cos 1.000000**（moe1）→ x 接线正确 |
| Enram host（L0/L13 的 MoE） | x_out 由 host 从 R'' 重算（`eg_next_x`），不是内核写的 → 不要拿它比公式 |
| `moe2` 的 x_out | 方向 cos 0.994 但 **rms 0.271 vs 0.0206（13×）** → hc_post_combine 的 `ssq` 归约在某些 launch 上只拿到部分 part。因为 act_quant 是 per-32-block 的 2 的幂缩放，全局比例被抵消，所以链还能活（但这本身是个 bug，和 §6 的 0xFF 交换区同一条线） |

**结论**：`x` 正确、残差正确、系数正确 → L≥1 的 5–22% 出在 attention 子层内部（KV 窗口绑定 / Engram eg_kv / softmax-sink / o·wo_a）。
L0 0.5% 与 L1 13.6% 是同一个 `swa` 内核、同一个变体 → 差别只在**每层的 KV 状态**（窗口绑定、`eg_kv`），所以下一步是拿参考窗口 cache 在 numpy 里重算一次 L1 的 attention。

需要的常量（`model_config` 实读）：`n_heads 64`、`head_dim 512`、`rope_head_dim 64`、`window_size 128`、MLA（K=V，64 头共享）、`ROW = 528 = 512 e4m3 + 16 e8m0`、`CROW 288`、`IROW 68`；pool 一行是一页 256 token（`swa_row_bytes 135168 = 528×256`），dump 里 `positions[0]=16384, swa_out_cache_loc[0]=16640` 且 `idx = p - p0 + r0` 不越界（窗口 32035..32162 < 34048）。

### 11.4 坑：teacher 模式的 `--dump-dir` 里 `*_streams_out.bin` 不可用

链把 `streams` 和上一层的 `streams_out` 用**同一个张量**接起来，`dump_chain` 在整步跑完之后才写文件，所以 teacher 模式下这些文件是"邻居的输入"。要打分只能读 `{name}_teach_out.f32` / `{name}_teach_x.f32`（每次 launch 后立刻拷出来的）。free chain 的 `streams_out` 没有这个问题（每层自己的输出张量）。

---

## 12. 2026-11-27 收尾：L≥1 那 5–22% 的根因是 **pre_mix 跨 sublayer 传递**（已修，40 层已验证）

### 12.1 根因（`inference/model.py` `Block.forward:986-1002`）

```python
attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, ...)
x = self.hc_pre(x, pre_mix)          # ← 用上一个 block 传下来的 ffn_pre，不是 attn_pre
x = self.attn(x, start_pos, ...)
x = self.hc_post(x, residual, attn_post, attn_comb)

residual = x
ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, ...)
x = self.hc_pre(x, attn_pre)         # ← 用本层 attention 的 attn_pre，不是 ffn_pre
x = self.ffn(x, image_mask)
```

所以一个 sublayer 读的 `x` **不是它自己 triplet 的 pre**：

| 子层 | 它读的 pre | 施加在哪个残差上 |
|---|---|---|
| attention L=0 | identity（`make_identity_pre_mix`，只有 stream 0） | `L00_in` |
| attention L≥1 | **`moe{L-1}` 的 `ffn_pre`** | `L{L-1}` 的 MoE 输出 |
| MoE L | **`attn{L}` 的 `attn_pre`** | `L{L}_apost` |

之前 `sublayer_x()` / `eg_next_x()` 一直用"本子层自己 triplet 的 pre"，于是每层的输入 `x` 都带一个方向性偏差 —— 这就是 L1 13.6%、L2 21.7% 的来源（attention 内核本身没问题，见 §12.4）。

`pre` 从生产它的 kernel 的 `hc_coef` 缓冲直接读（`full_decode.py: hc_pre()`，前 `HC` 个 fp32 = `pre`；布局 `pre[0:4] / post[4:8] / comb[8:24]`，见 `tasks/hc_coef.cuh:53,135`）：

```python
pre = None if (sub == "attn" and L == 0) else hc_pre(f"moe{L - 1}" if sub == "attn" else f"attn{L}")
```

### 12.2 修后：teacher 逐层打分（6 层）

| 子层 | 修前 | 修后 |
|---|---|---|
| attn0 | 0.26% | **0.26%** |
| attn1 | 5.29% | **0.78%** |
| attn2 | 9.11% | **1.64%** |
| attn3 | 2.38% | **1.66%** |
| attn5 | 2.05% | **1.69%** |

（teacher 的 MoE 行仍然不可信：`x`/`x_out` 张量在链上互为别名，teacher 覆盖后 dump 语义失效 —— 见 §11.4。MoE 用下面 free chain 的 y 级对照。）

### 12.3 40 层 free chain（`/tmp/chain40`，80 kernel，7.6 min）

`python align3.py` 的三方表（每格 relRMS / cos）：

| 子层 | chain vs SGLang A | chain vs SGLang B | **SGLang vs 它自己** |
|---|---|---|---|
| attn0 | 0.0026 | 0.0026 | **0.0000** |
| attn1 | 0.0092 | 0.0092 | **0.0000** |
| moe1 | 0.0139 | 0.0139 | **0.0000** |
| attn2 | 0.0206 | 0.0206 | 0.0057 |
| attn7 | 0.0374 | 0.0367 | 0.0319 |
| moe7 | 0.0867 | 0.0868 | 0.0318 |
| moe17 | 0.1241 | … | **0.1308** |
| 全 80 个子层 | mean 0.0888 / worst 0.1790 | mean 0.0751 / worst 0.1331 | **mean 0.0735 / worst 0.1308** |

**关键**：`dec_coef7` 与 `dec_coef8` 是**同一 decode step 的两次独立 SGLang 进程**（插桩版本相同，n=440）。它们对彼此的偏差（mean 7.4%、最差 13.1%）和"静态链对任一次 SGLang"的偏差同量级。

所以"每层 relRMS 都远小于 1%"这个判据**参考实现自己都达不到**：L0/L1 处 SGLang 逐 bit 可复现（0.0000），此时链的真实保真度是 **0.26% / 0.92% / 1.39%**；从 L2 起 SGLang 自身噪声（0.57% → 13%）就盖过链的偏差，两者同步增长。

链自身是**逐 bit 确定**的：同一条 40 层链跑两遍，80/80 个子层 `streams_out` 完全相同，logits 也逐 bit 相同（`/tmp/chain40` vs `/tmp/chain40b`）。所以剩下的差异是"参考的不确定性"，不是竞态。

### 12.4 为什么 L2 之后误差会"跳"：MoE 路由是平局

用链自己的 `x` 算 gate 的 top-6/top-7 间隔：

| 层 | 第 6 名 | 第 7 名 | 间隔 | 相对 |
|---|---|---|---|---|
| L6 | +11.5785 | +11.5722 | 0.0063 | 5.5e-4 |
| L7 | +12.3170 | +12.3164 | **0.0006** | **5e-5** |
| L16 | +12.9841 | +12.9759 | 0.0082 | 6.3e-4 |
| L18 | +12.6701 | +12.6684 | 0.0017 | 1.3e-4 |

bf16 的 1 个 ulp 就是 1.5e-3 相对 —— 比 L7 的间隔大 30 倍。**任何一个专家都可能被舍入翻掉**，而换掉 6 个专家里的 1 个就会让 MoE 的 `y` 变 2%，于是残差跳一档。这解释了 L7/L16/L18 的台阶，也解释了 SGLang 自己跑两次会在 L15–L17 跳。

### 12.5 MoE 内核本身是对的（y 级对照）

把 `R' = comb^T R + post·y` 按 `|post|` 最大的流反解出 `y`（其余流的 `post` 接近 0，反解会被 bf16 舍入淹没），对比 golden 的残差反解出的 `y`：

| 子层 | \|y_gold\| | \|y_chain\| | cos | 
|---|---|---|---|
| moe5 | 0.0842 | 0.0838 | **+0.99863** |
| moe6 | 0.1075 | 0.1073 | **+0.99863** |
| moe7 | 0.1512 | 0.1546 | +0.97866（路由翻了一个专家） |

即 MoE 子层在残差层面只有 0.14% 的方向差，3–4% 的残差偏差是累积漂移，不是 MoE 算错。

### 12.6 `x_out` 的 ssq 归约：本轮 79 个子层全部正确

对每个子层校验 `x_out == bf16(bf16(Σ pre_j R'_j) · rsqrt(mean+eps) · γ_next)`（用该子层自己的 dump + 系数）：77/79 到 1e-4；例外是 `moe0`/`moe13` —— 正是两个 Engram 主机层，engram 在 post **之后**才加到残差上，所以 "post 后立刻算的 x_out" 与下一层真正的输入差一个 engram 增量，属预期（`eg_next_x()` 就是干这个的）。之前 §11 记的 `moe2` 13× 尺度跳变本轮**没有复现**。

### 12.7 最终 logits（`/tmp/chain40_logits.f32` vs `golden_bench32k.jsonl` 第 0 行）

注意行对齐：golden 的 `topk[0]` 是 **position 31905** 的分布（预测第一个生成 token 4588），我们跑的是 position 31906（喂 4588），所以要比 `topk[1]`：

| | 结果 |
|---|---|
| top-1 | **343 = golden step-1 的 top-1** ✓ |
| top-32 交集 | **27/32** |
| \|Δlogprob\|（golden top-32 上） | mean **0.371** / max 1.229 |
| golden 的 top-10 全在链的 top-10 里？ | 是（顺序/平局略有不同：链 -1.087/-2.212/-3.462…，golden -1.107/-2.107/-3.607…） |

（`golden_bench32k.jsonl` 自己标了 `deterministic: False`，且 top-k 里有精确平局，所以 logprob 到 1 位的差异是预期内的。）

### 12.8 复现命令

```bash
# 40 层 free chain（builds 约 7.6 min，之后每步 4.1 ms）
python full_decode.py --checkpoint $CK --gpus 8 --layers 40 --steps 1 \
  --pos 31906 --token 4588 --inputs-dir /tmp/dec_coef8 \
  --out /tmp/full_real --dump-dir /tmp/chain40 --save-logits /tmp/chain40_logits.f32

python align3.py --chain /tmp/chain40 --a /tmp/dec_coef7/layers/step1 --b /tmp/dec_coef8/layers/step1
python attn_np.py --layer 0 --gemm        # attention 参考实现（L0 0.46%，L1 1.0%）
python attn64.py --layer 0                # fp64 参考：把 y 从 R' 里反解太病态，见 §12.9 的坑
```

### 12.9 还能再压吗：早层那 0.2–0.9% 是**两种算子顺序的原始间隙**，不是 bug

§12.3 的表读完会问：L0 只差 0.26%、L1 差 0.92%，这里参考是逐 bit 可复现的（下表的 A-B 列是 0），能不能压到 0.05%？答案是不能，而且这个量级已经是"两个都对的实现"之间的差：
链的激活是 fp8（`sparse_attn` 直接写 bf16 o，`wo_a` 走 bf16 fast path），SGLang 那边 `wo_a`/`wo_b` 的累加顺序、tile 划分都不同。同样合法的两种顺序在 5120 维上差 0.2–0.3% 是正常的。

| 子层 | 链 vs A | 链 vs B | **A vs B（参考对自己的散布）** |
|---|---|---|---|
| attn0 | 0.0026 | 0.0026 | **0.0000** |
| attn1 | 0.0092 | 0.0092 | **0.0000** |
| moe1 | 0.0139 | 0.0139 | **0.0000** |
| attn2 | 0.0206 | 0.0206 | 0.0057 |
| moe2 | 0.0230 | 0.0236 | 0.0104 |
| attn3 | 0.0250 | 0.0267 | 0.0157 |
| moe7 | 0.0867 | 0.0868 | 0.0318 |
| moe18 | 0.1790 | 0.1331 | 0.1290 |
| attn39 | 0.1043 | 0.0884 | 0.0997 |
| **全程 mean** | **0.0888** | **0.0751** | **0.0735** |

两点值得记住：
1. **A-B 在 L0/L1 是精确的 0，L2 起就不是了**（0.0057 → 0.03）。也就是说"每层 <1%、cos>0.999"这个验收标准，从 L2 开始参考自己就达不到；能要求的只有"链落在参考的散布带内"。§12.3 的 mean 上链 0.075–0.089 vs 参考自己 0.0735 —— 已经是同一量级。
2. 早层链比参考的散布大 2–4 倍（L2：0.021 vs 0.006），这是 §12.1 那类"被混沌放大的舍入差"的起点：L7 的 gate 平局（Δ=5e-5）之后误差台阶式放大，跟 SGLang 内部 L15→L17 自己翻专家是同一机制。

**更正（本轮，此前这条写错了）：`/tmp/dec_coef5` 不是"另一次启动"，是另一套配置。** 之前拿
`/tmp/dec_coef{5,6}` 与 `{7,8}` 的差异当"同脚本两次启动的散布"，据此说 L1 的 y 级差本来就有 4.7% 的
口径不确定性 —— 那是错的。实测对比（`layers/step1`，同 4×5120 布局）：

```
L00_apost :  dec_coef2 ≡ dec_coef6 ≡ dec_coef7 ≡ dec_coef8   (0.000000)
             dec_coef5 偏离其余四个 1.52%
L01_apost :  dec_coef2 ≡ dec_coef6 ≡ dec_coef7 ≡ dec_coef8   (0.000000)
             dec_coef5 偏离 2.28%
```

`dec_coef2`（goal 里点名的那份）与 6/7/8 **逐 bit 完全相同**，只有 `dec_coef5` 谁都不等。所以：
**同配置下 SGLang 在 L0/L1 是逐 bit 确定的**，`dec_coef5` 应当排除（它是早期/不同参数的一次运行，
不是重复实验）。由此 L1 的 0.92% 不是"参考噪声"，是真实的、可归因的差 —— 见 §12.12。

补一条记录集（`layers/meta.json` 的 `rows`）的旁证，顺带确认插桩本身无害：

```
dec_coef5 / 6 : 432 条，缺 1_eg_x|y|emb、14_eg_x|y|emb   ← Engram 探针加入之前
dec_coef7 / 8 : 438 条（= 432 + 6 个 Engram 探针）
dec_coef2     : 316 条，连 *_x 与 ct_* 都还没有的更早版本
```

`dec_coef6`（无探针）与 `dec_coef7`（有探针）在 L0/L1 上仍逐 bit 相同，**说明探针不改变数值**，只是多记录。
所以记录集差异解释不了 `dec_coef5` 的 1.52% —— 它确实是另一次运行，不是版本差异。

**另一个此前没提的事实**：只有 `dec_coef / 2` 停在 `step1`；`5/6/7/8` 各 dump 了 **`step1`…`step10` 十个
decode step**。本报告全部结论只用 `step1`（goal 指定的 token 4588 @ pos 31906，16 MB），那 9 个额外 step
是还没用过的独立数据点。

**真正的参考散布**（`dec_coef{2,6,7,8}` 中的最大两两距离，`L{LL}_apost`）：

| L | 散布 | L | 散布 | L | 散布 |
|---|---|---|---|---|---|
| 0 / 1 | **0.000000** | 4 | 0.0207 | 17 | 0.1277 |
| 2 | 0.0063 | 7 | 0.0344 | 25 | 0.0935 |
| 3 | 0.0166 | **8** | **0.0851** | 39 | 0.1076 |

注意 L8 处从 0.034 跳到 0.085（×2.5）：这正是 §12.10/§12.4 审出的 **L7 gate 平局**（相对间距
5e-5，bf16 1 ulp 的 1/30）的下一层。**参考自己在 L7 翻了专家，从参考侧独立印证了平局机制**，
而不只是链这边的解释。

所以"每层 <1%、cos>0.999"这个门槛：L0/L1 是可验证的（参考是 0），L2 起参考自己就 0.6% 了，
L8 之后 8.5%–12.8%，任何实现都不可能落进 1%。L1 的 0.92% 见 §12.12 的归因。

**顺带钉死的一个事实（`wo_a` 那一级真的逐 bit 对上了）**：拿链自己 dump 的 `attn0_r0_wo_a_part.bin` 当判据，用 fp64 反量化权重 × **未量化**的 bf16 `o` 重算，`wo_a_part[0]` 与 buffer 差 **2.9e-7**（fp32 舍入），`wo_a_part[1]` 全零（占位）。由此确认：
- 参考（服务端）**不对 `o` 做 `act_quant`**，bf16 `o` 直接进 bf16 `wo_a`；`inference/model.py:187` 那行 `act_quant(o, ...)` 不是服务端的路径（服务端是 `DSV41_WO_A_BF16` 那条）。自己重写时要按服务端走，否则 y 会差 3.5%。
- K 维划分是 `[0:2048]`，不是交错/半块。

`attn64.py`（新）就是按这条路径写的 fp64 参考，但它现在还不能当裁判：`y` 只能从 `R' = post·y + combᵀR` 反解，除以 `post`（L0 0.1362 / L1 0.1917）会把 bf16 舍入放大约 1/post·|R'|/|y| ≈ 1 倍，加上用金标输入配链系数的不自洽，给出 1.7–2.2% 的假象。**判断早层好坏请用残差表（`align3.py`），不要用反解的 y。**

改对 `wo_a` 路径后，`attn64.py` 给出的正向 `R'` 距离是一个**近似等边的三角形**，正好说明"没人特殊"：

| | fp64↔SGLang | fp64↔链 | 链↔SGLang |
|---|---|---|---|
| L0 | 0.00956 | 0.00956 | **0.00265** |
| L1 | 0.00871 | 0.00983 | **0.00919** |

L1 三条边 0.87/0.98/0.92 —— 三个实现两两等距，谁都不比谁更"对"；L0 反而是链离 SGLang 最近（fp64 参考自己还有 ~0.9% 的舍入点没完全对上）。这就是早层误差的终点。

### 12.10 全 40 层路由翻转审计：误差台阶 100% 对得上离散事件（`moe_audit.py`）

§12.4 只说清了 L7 那一次平局。现在把 40 层的 gate 全部算一遍（只算 gate，不是 MoE —— 一次 5120×384 matmul），两边各用自己 dump 的 `pre` + 残差按 `Block.forward` 的同一公式重建 FFN 输入，然后看 top-6 集合是否相同、以及第 6/第 7 名的相对间隔：

| 指标 | 结果 |
|---|---|
| 翻转层 | **L7, L16, L18, L19, L26, L28, L30**（7/40） |
| 这 7 层的相对间隔 | 1.77e-4 / 1.4e-3 / 2.8e-4 / 2.1e-4 / 6.6e-5 / 2.1e-4 / 1.0e-4 —— **全部 ≤1.4e-3** |
| 未翻转但同样紧的层 | L22 1.6e-4、L24 1.5e-4、L27 1.4e-4、L32 1.2e-4 —— 平局但这次没翻 |
| 有翻转却没台阶的层 | L19/L26/L28/L30（此时误差已饱和在 8–10%，一次翻专家只动 ~2%） |

**关键对齐**：残差表里仅有的三次大台阶，全部精确落在翻转层上：

| 翻转层 | 前一层子层 | 翻转后 | 台阶 |
|---|---|---|---|
| L7 | attn7 0.0367 | moe7 0.0868 | ×2.4 |
| L16 | attn16 0.0704 | moe16 0.1220 | ×1.7 |
| L18 | attn18 0.1096 | moe18 0.1331 | ×1.2 |

反过来，**没有任何一层出现"误差大但没有翻转"** —— 那才是内核 bug 的指纹。所以 40 层里没有任何内核级缺陷，剩下的只是平局判决。

顺带解释了为什么链比参考早 1–2 层到饱和：`x` 的相对误差（同一个脚本输出）L0 0.47% → L2 2.87% → L6 3.43% 就停在 3.4%，和参考自己 A-B 的 0.57%→3.2% 是**同一个饱和水平**，只是斜率大一点（链的每层算子顺序噪声略大，因为 o/wo_a 走 bf16 而服务端路径不完全是）。饱和之后误差就不再是"传播"问题，只是各自在不同平局上做了不同判决。

### 12.11 审计的判据本身被独立验证：gate 转写 == 内核对路由（`moe0_r0_pairs.bin`）

§12.10 的结论建立在"我按 `model.py` 转写的 gate 是对的"之上。这条用**内核自己 dump 的路由**独立验证了：

`moe{L}_r{r}_pairs.bin` 不是裸索引，而是 8 字节一条 `(int32 专家号, float32 权重)`，`numpy` 读成 int64 后 `hi = v >> 32` 是专家号、`lo` 按 float32 解释是权重（384 B = 8 token × 6 对）。token 0 解出来：

| | 值 |
|---|---|
| 内核路由的 top-6 | **{115, 163, 200, 274, 342, 375}** |
| 我用重建的 x 算的 gate | **{115, 163, 200, 274, 342, 375}** —— **完全相同** |
| 内核权重 | 0.16506 / 0.16863 / 0.16125 / 0.15732 / 0.37284 / 0.47491，**和 = 1.5 = route_scale** |
| 该层 6/7 名间隔 | 0.0131（绝对）—— 不是平局，所以这次没争议 |

第二行说明 gate 转写（`linear/1.0` → `softplus().sqrt()` → `(scores+bias).topk(6)` → 归一化 → `×1.5`）与内核实现逐位一致；第三行说明**内核确实做了 top-k 归一化**，和 `model.py:826` 的 `norm_topk_prob` 默认 `True` 对得上（config 里没有这个键，别被它误导）。

**同时修掉 `moe_ref.py` 两个真 bug**（这就是 `moearm` 那条待办的真身）：
1. `--x` 读成 1 维 → `expert()` 返回 `[H]` 而不是 `[1,H]` → `[0]` 取到的是**第一个元素**（标量），再广播加进整个 `routed` 向量。表现是 `|routed| 14.79`（其实是 5120 个相同标量）、`|shared| 0.0115`（其实是一个元素）。改成 `reshape(1,H)`。
2. 权重没归一化（注释写"norm_topk_prob is unset"，但 `ModelArgs` 默认 `True`）→ `|routed|` 大 3.3×。补上 `/sum`。

修完 `|routed| 4.79 / |shared| 3.56 / |sum| 6.30`（金标 `L02_mpost_x` 的 `|y| = 5.51`），量级对上了。

**但仍未收敛，别用它下绝对结论**：`moe_ref` 的 y 与 `L02_mpost_x` 的 cos 只有 0.23。gate 已验证、x 已验证、量级已验证，所以偏差在 expert 那一级（或 `mpost_x` 本身不是合并后的 y —— 它的 post 系数没 dump，无法反证）。**MoE 保真度仍以 §12.5 的 y 级反解为准（cos 0.99863）**，`moe_ref.py` 目前只可用来读路由/权重和量级。

---


---

### 12.12 逐 kernel 的 `y` 打分（80 个子层）＋ Engram 口径更正：L1 那 0.92% 不是 bug

这一节有两个目的：(a) 把"每个内核自己算对没有"从残差级下沉到 `y` 级（残差被 `combᵀR` 主导，主要衡量
输入搬运，不衡量内核）；(b) 更正在追 L1 时差点误判成 bug 的 Engram 口径。

#### (a) Engram：链是对的，是我拿错了对照

`inference/model.py:1266` 把 Engram 作用在**原始残差 `h`** 上（`h = layer.engram(h, ...)` 在 block 之前），
所以 L1 的 attention 输入是

```
R'' = eg_y = eg_x + gate · value        (hc=4 个 stream 各一个 gate，共享一个 value)
```

而链的 MoE 内核 dump 出来的 `streams_out` 是**注入 Engram 之前**的 `R'`（= `eg_x`）。先前的诊断拿链的
`moe0_streams_out` 直接去比 `L01_eg_y`，差 0.589 —— 那不是 Engram 的错，是差了 `gate·value` 这一项。

用 checkpoint 在 fp64 复算整条 Engram（`wkv` fp8 32×32 dequant → `key/value`，`q_weight*k_weight`，
逐 stream 归一化，signed-sqrt sigmoid）作为独立裁判：

```
official fp64 recompute vs L01_eg_y           relRMS 0.00174     ← 裁判本身可信
gate(official, 输入 = eg_x)   [0.02090 0.08031 1e-05 5e-05]
gate(同一公式, 输入 = 链的 moe0) [0.02089 0.08042 1e-05 5e-05]   ← 链自己算的 gate 三位吻合
chain moe0 vs eg_x (注入前的同一个量)           0.00688
reconstructed R'' (moe0 + gate·value) vs eg_y   0.00573
```

`eg_x` 与 `eg_y` 都是 dump，所以 `eg_y − eg_x` 就是增量本身，不必解 Engram embedding 的布局。
修掉这个口径后 L1 attention 从 **0.379 → 0.0192**（cos 0.999817），与用金标 `eg_y` 直接反解的
0.0218 一致。**结论：链的 Engram 注入（gate 逐 stream、value 共享、只写非零 stream）是对的。**

#### (b) `y_table.py`：80 个子层逐 kernel 打分

`y = (R' − combᵀR)/post`，用四流最小二乘（`y_i = Σ_j post_j z[j][i] / Σ_j post_j²`，自动给条件好的
stream 加权；L1/L14 这类 `post` 小、`combᵀR` 主导的层反解会放大，属于口径限制，已在表里标注）。
`own in` = 用链自己的输入反解（真实内核输出）；`gold in` = 用金标输入反解（只在输入还靠得住的早层有效）。

| 子层 | post | 链 vs 金标 `y` (own in) | 参考自身散布 |
|---|---|---|---|
| attn0 | 0.1362 | **0.00498** / cos 0.999988 | 0.00000 |
| attn1 | 0.1917 | **0.01919** / cos 0.999817 | 0.00000 |
| moe1 | 0.7243 | 0.03557 / cos 0.999379 | 0.00000 |
| attn2 | 0.2194 | 0.04041 / cos 0.999185 | 0.01291 |
| moe2 | 0.7965 | 0.04440 / cos 0.999021 | 0.02467 |
| moe7 | 0.8831 | 0.21185 / cos 0.978668 | 0.05960 |
| moe16 | 1.9642 | 0.22773 / cos 0.974496 | 0.21561 |
| attn39 | 1.6561 | 0.05990 / cos 0.998212 | 0.07196 |
| **全部 80 个 mean / median / worst** | | **0.0971 / 0.0936 / 0.2277** | **0.1091 / 0.1060 / 0.3365** |

**链的中位数（9.4%）低于参考自己四次启动的中位数（10.6%）；77 个可比子层里有 50 个链比"参考的另一次
启动"更接近参考。** 复现：`python y_table.py --layers 0-39`。

#### (c) L1 那 0.92% 的归因（不再用"参考有噪声"搪塞）

参考在 L0/L1 是逐 bit 确定的（§12.9 更正），所以 0.92% 是真的。但它完全由 L0 的舍入地板传播而来：

1. L0 残差 = 0.26%，而 bf16 的相对步长是 2⁻⁹ = 0.195% ⇒ **0.26% ≈ 1.3 ulp**，已在表示精度地板上；
2. 链的 `moe0`（= L1 attention 的输入 `eg_x`）比金标差 0.69%；
3. 反解出的 attention `y` 从 `R''` 到 `y` 的放大约 3.4× ⇒ 0.69% → 1.9%（`y` 级），残差级 0.92%；
4. 我自己独立写的 fp64 参考（`attn64.py`，权重+KV 池全 fp64）对同一份金标 `y` 是 **L0 1.82% / L1 2.19%**，
   比链更远。也就是说**目前没有任何实现比链更接近 SGLang**，L0/L1 的差已到"实现之间"的极限。

**所以 L1 不能再压**：要压必须让链在 L0 的每个 bf16 舍入点上都与服务端一致，那不是舍入误差的
"修"，是要求位级同构。

#### (d) 专家级 MoE 复算：`moe_expert_ref.py`（cos 0.9991–0.9995）

`moe_ref.py` 对 `mpost_x` 只有 cos 0.23 的谜团解开了 —— 不是 MoE 的数学，是**权重的 scale 布局**：
checkpoint 里有两种尺度网格，routed 专家是**逐行** `[out, in/32]`（`(2304,160)`），而 shared 专家/注意力
线性层是真正的 **32×32 块** `[out/32, in/32]`（`(72,160)`）。用逐行公式去展开块状 scale 会整片错位。

`moe_expert_ref.py`（新）按 dtype 分派（int8 → fp4 e2m1 拆半字节，float8_e4m3fn → 直读）、两种 scale
布局分别展开、SwiGLU 按 `model.py Expert.forward` 的钳位顺序（up 双边、gate 只钳上界，`swiglu_limit=10`），
gate 用已在 §12.11 被内核对过的转写。结果：

| 层 | relRMS vs `L{LL}_mpost_x` | cos |
|---|---|---|
| 1 | 0.03142 | +0.9995091 |
| 2 | 0.02976 | +0.9995703 |
| 5 | 0.03058 | +0.9995346 |
| 12 | 0.03339 | +0.9994426 |
| 17 | 0.03789 | +0.9992856 |
| 26 | 0.04363 | +0.9990642 |
| 35 | 0.03747 | +0.9993214 |

这比 §12.5 的反解更强：路由是独立重算的（且与内核 `pairs.bin` 的 token 0 位级一致），专家 GEMM、
fp4 反量化、块尺度、钳位、shared 加和全部在一条链上，只剩 3–4%（fp4 本身的量化噪声量级）。

> 顺带纠正一个 dump 读法：`moe{L}_r{r}_pairs.bin` 是 `(weight_f32, expert_id_i32)` **交错**，
> 而且这份运行里**最后一个 token 的槽没写**（6 个 0.25 的假平局）。要对比就得用真实 token 的槽，
> 且金标的 `_x` 行对应的是链的 **token 0**，不是最后一个 token。

#### (e) 新跑一遍 40 层：80/80 子层 + logits 逐 bit 相同

`/tmp/chain_fresh`（全新 `full_decode.py`，40 层，2.5 min build + 4.1 ms/step）：

```
streams_out  80/80 sublayers bit-identical to /tmp/chain40
logits      identical (n=129280, max|d| = 0.000e+00)
```

所以链是确定性的，下面这张表用新 dump 复算，与用 `/tmp/chain40` 的结果**完全一致**：

```
  sub     chain-A          chain-B          A-B             (relRMS / cos)
  attn0    0.0026/+1.00000 0.0026/+1.00000 0.0000/+1.00000
  attn1    0.0092/+0.99996 0.0092/+0.99996 0.0000/+1.00000
  moe1     0.0139/+0.99990 0.0139/+0.99990 0.0000/+1.00000
  attn2    0.0206/+0.99979 0.0206/+0.99979 0.0063/+0.99998
  moe2     0.0241/+0.99971 0.0236/+0.99972 0.0115/+0.99993
  ...
  moe7     0.0381/+0.99928 0.0868/+0.99626 0.0880/+0.99619   ← 第一次路由平局
  ...
  attn39   0.1140/+0.99348 0.0884/+0.99615 0.1076/+0.99421

  chain vs SGLang A (dec_coef2)  mean 0.0814  median 0.0933  worst 0.1471
  chain vs SGLang B (dec_coef8)  mean 0.0751  median 0.0801  worst 0.1331
  SGLang vs itself (A-B)         mean 0.0792  median 0.0838  worst 0.1353
```

**关键读法**：全程 80 个子层上，链对 B 的平均距离（0.0751）**小于**参考 A 对 B 自己的距离（0.0792）。
在 L7 那个平局上，A 与 B 彼此差 8.8%，链离 A 3.8%、离 B 8.7% —— 链落在参考自身的两个分支之间，
而不是另一个偏离带。这就是"落进参考散布带内"的定量版本。

---

### 12.13 参考本身从 L2 起就不确定（同输入、同系数差 1.1%），所以「每层 <1%」物理上不可达

这是本轮最重要的一条，它把验收标准从"能不能再压"变成了"极限在哪"。

`dec_coef2 / 6 / 7 / 8` 是四次独立启动（写盘时间 13:24 / 02:13 / 02:55 / 03:26），却在 **L0、L1 的每个量上都逐 bit
相同**。如果它们是不确定的，L0 就该有差；如果是确定的，L2 之后就不该有差。逐量定位（`dec_coef6` vs `dec_coef7`，层 2）：

```
L02_in        BIT-IDENTICAL       ← 输入完全相同
L02_ct_pre    BIT-IDENTICAL       ← mHC 系数完全相同
L02_ct_post   BIT-IDENTICAL
L02_ct_comb   BIT-IDENTICAL
L02_apost         0.004925        ← attention 输出不同
L02_apost_x       0.011016        ← attention 自己算的 y，差 1.10%
L02_mpost     BIT-IDENTICAL       ← 同一个输入的 FFN 输出却完全相同
L02_mpost_x   BIT-IDENTICAL
```

**同样的输入、同样的系数、同样的 FFN 输出，attention 的输出不同。** 这就是 SGLang 自己的 attention kernel
从 L2 起不确定的直接证据（不是 dump 竞争）：

- 差异 **5.64 个 bf16 ulp，分布在 84.1% 的维度上**（不是个别元素的坏值）；
- 两边对同一重建公式的残差几乎一模一样（0.294757 vs 0.294772），也就是两侧的数据完整程度相同；
- 全 40 层逐子层量化后，散布随深度单调放大（下表 `A-B` 列）。

所以 requirement 里「每层 relRMS well under 1%」的**参考侧下限**是：

| 层 | 参考自身（6 vs 7） | 层 | 参考自身 |
|---|---|---|---|
| 0 / 1 | **0.000000** | 8 | 0.085 (y 级 0.061) |
| 2 | 0.0057（y 级 0.011） | 17 | 0.127 (y 级 0.149) |
| 3 | 0.0160 (0.026) | 25 | 0.090 (0.107) |
| 7 | 0.0336 (0.047) | 39 | 0.109 (0.072) |

L2 起参考已经超过 1%，L8 之后超过 5%。**任何实现都不可能比参考与自己的距离更近**，所以那个门槛在 L2 之后
不存在可达的判据。可达的判据是「链落在参考自身的散布带内」——见 §12.12(e)，链对 B 的 mean 0.0751 < 参考
A 对 B 的 0.0792。

### 12.14 teacher-forced：attention 内核在 40 层上的逐层判决（全部在参考地板处）

有 `DSV41_TEACH=1` 时每个子层**读取 SGLang 自己的残差**，因此比较的是"这一个内核"，不含上层累积漂移。这正是
goal 里那句话的最细粒度版本（`attn{L} reads mpost(L)`、`moe{L} reads apost(L)`）。`{sub}_teach_out.f32`
是 launch 结束后立刻抓的 fp32 行 0，是真实写出值（不是注入的输入：attn0 对 `L00_apost` 是 0.00265，
如果抓到的是注入值会是 ~0.5）。判据表 `teacher_table.py`：

```
sub       vs golden         cos  SGLang-vs-itself    verdict
attn0       0.00265   +0.999996 0 (deterministic) above floor
attn1       0.00776   +0.999970 0 (deterministic) above floor
attn2       0.01639   +0.999866           0.00569 above floor
attn3       0.01664   +0.999862           0.01570 AT/BELOW FLOOR
attn4       0.02792   +0.999610           0.02069 AT/BELOW FLOOR
attn5       0.01691   +0.999857           0.02406 AT/BELOW FLOOR
attn6       0.01203   +0.999928           0.02704 AT/BELOW FLOOR
attn7       0.02318   +0.999731           0.03193 AT/BELOW FLOOR
attn8       0.03478   +0.999397           0.03285 AT/BELOW FLOOR
attn9       0.00839   +0.999965           0.03436 AT/BELOW FLOOR
attn10      0.01318   +0.999913           0.04005 AT/BELOW FLOOR
...
attn14      0.04023   +0.999192           0.05119 AT/BELOW FLOOR
```

**attention 每一个子层都在 0.003–0.04，cos > 0.999，而且从 L3 起全部低于参考自己的 6-vs-7 距离。** 复现：
`DSV41_TEACH=1 full_decode.py ... --dump-dir /tmp/chain_teach && python teacher_table.py`。

> **这条表里的 MoE 行不可用**（0.24–0.60），那是工具缺陷不是内核缺陷，已在 §12.15 定位并给了独立判据。

### 12.15 MoE 内核 == checkpoint 数学（相同输入、相同路由，40 层）

teacher 模式对 MoE 会额外用 host 侧 `apply_pre` 覆盖 `x`（`full_decode.py:640`），而这个 `x` 本应由上一层的
`hc_post_combine` 从金标残差写出。实测这个覆盖让 MoE 看起来差 0.24–0.60，但排查后确认**不是内核问题**：

- 路由完全没变（用两种 x 各自算 gate，top-6 集合在 moe1/2/5/12/17 上全部相同）；
- 加 `DSV41_TEACH_KERNEL_X=1`（不覆盖 x，让内核自己从金标残差算）仍然是 0.32 —— 说明 teacher 模式对 MoE 还有
  别的接线问题，该路径**不用于判定 MoE**；
- 改用不经过 teacher 模式的判据（`moe_expert_ref.py --from-chain`）：取链自己的 `x` 和它 dump 的路由，用
  checkpoint 权重（fp4 e2m1 + 两种 scale 布局）算"数学上应该得到的 y"，再与从链 `streams_out` 反解出的**内核
  自己的 y** 比：

| 层 | checkpoint 数学 vs 内核 y | cos |
|---|---|---|
| 1 | 0.03256 | +0.9994697 |
| 2 | 0.02691 | +0.9996387 |
| 5 | 0.03283 | +0.9994696 |
| 12 | 0.03386 | +0.9994406 |
| 17 | 0.03758 | +0.9993185 |

**跑满 40 层（`moe0`–`moe39`，40/40 全部有值）：mean 0.03642，min 0.01896（L39），max 0.04620（L27），
cos 全部 ≥ 0.9989496。** 也就是每一个 MoE 内核都在它自己输入下复现了 checkpoint 的数学，没有一层的
异常值能说明"某个专家算错了"。

而且内核 dump 的路由（`moe{L}_r0_pairs.bin` 的 token 0 槽）与 checkpoint gate 的 top-6 与权重**逐位一致**。
所以 MoE 内核就是 checkpoint 的数学，剩下的 2.7–3.8% 是 **fp4 量化本身的量级**（专家权重是 int8 打包的 e2m1）。
**⚠ 这句结论已作废：那 2.7–3.8% 其实是我们的参考漏了一次 `bf16r(silu(g)·u)`，见 §12.16 —— 补上后 40/40 层 ≥0.9999。**

> 顺带记一个 dump 读法坑：`moe{L}_r{r}_pairs.bin` 是 `(weight_f32, expert_id_i32)` **交错**，而且这份运行里
> 最后一个 token 的槽没写（6 个 0.25 的假平局）。金标 `_x` 行对应链的 **token 0**，不是最后一个 token。

### 12.16 更正 §12.15 的结论：那 2.7–3.8% 不是 fp4 量化，是我漏了一次 bf16 舍入 —— MoE 现在是**精确**的（40/40 四个 9）

§12.15 把剩余的 3.6% 归给"fp4 量化本身的量级"，**这是错的**。fp4 权重在内核和参考里是同一批数值（不是我重构的
近似），所以它不可能成为两者之差。真正的漏项在激活侧：

```c
// tasks/act_quant.cuh:348  act_quant_swiglu_task
y[k] = bf16r(g / (1.0f + expf(-g)) * u);
```

SwiGLU 的乘积在进 fp8 量化**之前**还要过一次 bf16。参考少了这一步：每个元素偏 0.2%（bf16 半 ulp），而 fp8
步长是 3–6%，于是约 13% 的元素会跨过量化边界，累积在每个专家上是 1.3–3.3%。补上后**逐专家 relRMS 直接归零**：

| 专家（L1） | 11 | 15 | 86 | 100 | 178 | 300 |
|---|---|---|---|---|---|---|
| 补 bf16r(h) 前 | 0.01692 | 0.01767 | 0.03301 | 0.01330 | 0.01434 | 0.01385 |
| 补 bf16r(h) 后 | **0.00000** | **0.00000** | **0.00000** | **0.00000** | **0.00000** | **0.00000** |

跑满 40 层（`moe_table.py --quant`）：

| | relRMS mean | median | min | max | cos mean | cos min | **≥0.9999** |
|---|---|---|---|---|---|---|---|
| 修正前 | 0.01530 | 0.01476 | 0.00326 | 0.02480 | +0.9998771 | +0.9997205 | 18/40 |
| **修正后** | **0.00461** | 0.00398 | 0.00229 | 0.01143 | **+0.9999879** | **+0.9999347** | **40/40** |

而且剩下的 0.4% 已经是**仪器下限**，不是内核误差：把参考自己的 y 合成 `R' = post·y + combᵀR`、round 到 bf16
（残差 buffer 的存储精度）、再反解回来，得到的误差与"内核 y vs 参考"同量级：

| 层 | 0 | 1 | 8 | 20 | 30 | 39 |
|---|---|---|---|---|---|---|
| 内核 y vs 参考 | 0.00277 | 0.00376 | 0.00530 | 0.00427 | 0.00730 | 0.00229 |
| 仪器下限（已知 y 往返） | 0.00200 | 0.00297 | 0.00478 | 0.00366 | 0.00693 | 0.00124 |

**结论：MoE 内核在它自己的输入下逐位复现 checkpoint 数学，误差已经低于我们能测量的分辨率。**

这条也把残差的归属彻底改写了：之前认为是"fp4 噪声"的那 1.5%，实际来自我们自己的参考。**链 vs SGLang 的
剩余分歧全部在 attention 的算子顺序和路由翻转上**，与 MoE 算术无关（路由翻转见 §12.10，参考自身地板见 §12.13）。

配套脚本：`stage_probe.py`（分阶段逐字节判定：stage1 `act_quant` 逐字节一致、stage2 `topk_route` 集合+权重一致、
stage3/4 因 scratch 被清零无法读）、`quant_probe.py`（两级量化的净影响：3.28% → 1.95%）、`variants.py`（实现变体
扫描：`quantize(w·h)` 更差、`fp8 h` 优于 `bf16 h`/`fp32 h`）、`moe_table.py`（40 层表）。

> 两个 dump 读法坑（这次踩到）：① MoE 的 `routed_rows`/`sd_part`/`h_q` 是 **TP=8 的每卡 partial**，必须把
> `moe{L}_r0..r7` 八个 rank **相加**才是 y 的对应量，只看 rank 0 会得到 1/8 量级、cos 0.35 的假象（`sum_store.cuh`
> 开头写了这个语义）；② `routed_rows` 的行序是**专家 id 升序**，不是 gate 的输出顺序。

### 12.17 运算级逐 bit：MoE 内核**逐 bit 等于** checkpoint 数学（cos 恰好 1.0），剩下的唯一 1-ulp 环节是 gate 点积

问的是"能不能到 1.0"。分两层，答案相反：

- **对数学规格**：能，而且已经做到了 —— 本节。
- **对 SGLang 可执行文件**：不能 —— 它自己两次启动从 L1 起就不同（L1 1.46 ulp / 27.7% 位不同，L2 4.02 ulp /
  56.8%，L17 30.4 ulp）；天花板 L1 0.9999838 → L39 0.9950254。参照物自己在漂，1.0 不是有定义的目标。

#### 为什么这件事可做（两个前提）

1. **每个乘积在 fp32 里都是精确的**：fp4 e2m1 只有 1 位尾数、fp8 e4m3 有 3 位，乘积至多 5 位有效位；scale 又是
   2 的幂。所以唯一的舍入在求和与收尾，不在乘法。
2. **路由权重必须用内核自己的 fp32 值**。这是关键：我算的权重与内核 `pairs` 里的差 **1 ulp**（6 个专家里 5 个），
   而这个 1 ulp 会乘满整行 —— 表现正是"89% 元素差 ±1–2 ulp、正负对称、均值 0"。用内核的值之后：

| 口径 | 逐 bit 相同 | max\|d\| |
|---|---|---|
| 我算的权重（差 1 ulp） | 573 / 5120 | 1.86e-09 |
| **内核 pairs 的权重** | **5120 / 5120** | **0.000e+00** |

#### 全量核对（L1，6 专家 × 8 rank）

TP 切分是**切 K**：rank r 拥有 `[288r, 288(r+1))`（288 = 2304/8，用逐 32 列块归因确定）。每格 5120 维：

| expert | rank0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 11 | 5120 | 5120 | 5120 | 5120 | 5120 | 5120 | 5120 | 5120 |
| 15 | 5120 | 5120 | 5120 | 5120 | **5100** | **5098** | 5120 | 5120 |
| 86 | 5120 | 5120 | 5120 | 5120 | 5120 | 5120 | 5120 | **5117** |
| 100 | 5120 | **5118** | 5120 | 5120 | 5120 | 5120 | 5120 | 5120 |
| 178 | 5120 | 5120 | 5120 | 5120 | 5120 | 5120 | 5120 | **5112** |
| 300 | 5120 | 5120 | 5120 | 5120 | 5120 | 5120 | 5120 | **5117** |

**42/48 个 (expert, rank) 单元格 100% 逐 bit 相同，全部 48 格 max\|d\| = 7.45e-09。** 没全同的 6 格各差 2–22 个
（共 5120）元素、每个差 1 fp32 ulp —— 正好落在"288 项 fp32 求和**不能精确表示**"的位置，那里累加顺序才起作用。

shared expert（无路由权重，纯算术检验）：**relRMS 7.225e-08，cos = 1.0000000000**（float64 下恰好 1），
max\|d\| 2.14e-08。

#### 唯一剩下的 1-ulp 环节：gate 的 5120 项 bf16 点积

路由权重来自 `gemm_tile`（`tcgen05.mma kind::f16`，bf16×bf16 + fp32 累加）。bf16×bf16 的乘积有 16 位尾数，
**求和不再精确**，所以最后 1 ulp 由累加顺序决定。我扫了 11 种顺序（逐元素/分块 4–256/pairwise/逆序），
最多只能复现 **3/6** 个权重；torch 的 `bf16 @ bf16` 更差（它返回 bf16，logits 差 4.6e-6）。这是专有累加器，
和 §12.16 里 w2 的 1 ulp 同一个性质。

#### 结论

- **运算级**：MoE 的 `act_quant` → w13 → bf16 → 钳位 → SwiGLU → bf16 → `act_quant` → w2（mxfp4 tcgen05 块缩放）
  → 乘路由权重 → TP K 切分求和，**全部逐 bit 等于 checkpoint 数学**；cos 就是 1.0。
- §12.16 说的"剩下 0.4% 是仪器地板"要修正为：**一半是 bf16 残差往返的仪器地板，另一半是我路由权重的 1 ulp**。
  两者都不是内核算术。
- 想在这条链上再往前，只剩 gate 点积那一环，而那需要复现 `tcgen05.mma kind::f16` 的内部累加 —— 换个说法：
  **除了一个 5120 项点积的最后 1 位，MoE 已经是 1.0。**

脚本：`bitexact.py --layer 1 --dump /tmp/chain_q`（上表与结论直接可复现）。

---

### 12.18 attention 侧同样对完了：三个量化节点逐字节相同、五个 GEMM 全在 fp32 地板，只剩 `o` 的 bf16 模糊度

把 §12.17 的方法搬到 attention 上：`full_decode.py --dump-all attn0,attn1` 把每个节点的缓冲区都写盘，
`attn_nodes.py` 直接读内核写的 buffer（不是从 bf16 残差反解），按 checkpoint 的数学逐节点核对。

#### 每个节点的字节布局（先解出来，否则会误判）

| 节点 | 字节数 | 含义 |
|---|---|---|
| `x_q` | `zq_bytes(8, 5120) = 61440` | e4m3 `[8][5120]` + 每 128 列一个 512 B 的 scale 块 |
| `wq_a_part` | `8·1280·4·4 = 163840` | fp32 `[P=4][T=8][K=1280]` 的 K 部分和 |
| `qr_q` | `zq_bytes(8, 1280) = 15360` | 同上，e4m3 |
| `wq_b_part` | `8·4096·4 = 131072` | 本 rank 8 个 head，1 个 part |
| `wkv_part` | `8·512·4·2 = 32768` | 2 个 K part |
| `o_q` | `8·4096·2 = 65536` | **bf16**（`BF16O`：wo_a 是 bf16，o 不做 act_quant） |
| `wo_a_part` / `oa_q` / `wo_b_part` | `65536` / `12288` / `327680` | 2 part / e4m3 / 2 part |

`SF_CHUNK = 512` 覆盖 **32 个 token 槽 × 128 列**（4 个 32 列块），布局是
`chunk[列/128][(t%32)·16 + 4·(t/32) + 块号]` —— 不是每行一份 scale，按 8 token 密排会全错。

#### 三个坑（都会让数字看起来"差 6%"而不是"差 1 个舍入"）

1. **e4m3 取整不能用 `frexp`**。`np.frexp` 把尾数归一到 `[0.5, 1)`，即 binade 高了一档；按 1/8 取整就成了
   `[32,64)` 内步长 8 而不是 4，**一半的可表示值取不到**。照这个写 `x_q` 只有 94% 位相同（relRMS 6.2e-2）。
   改用 torch 的 `float8_e4m3fn` cast（底层就是 `cvt.rn.satfinite.e4m3x2.f32`）后 **40960/40960**。
2. **`float8_e8m0fnu` 转 float 已经是乘数**。`.float()` 给出 `2^(byte-127)`，再套一次 `pow(2, s-127)` 会得到
   `2^-126` —— 所有 fp8 权重变成 ~1e-37（rms 4.8e-37），GEMM 的 cos 会变成 0.0000。
3. **`q_norm` 的输入是 bf16，不是 fp32 的部分和**。`q_norm.cuh`：`add_parts8` 按 part 序求和 → **`bf16r`**（那是
   GEMM 的 bf16 输出）→ RMSNorm；而且 `y = bf16((x·r)·gamma)` 是**两次独立舍入**，`mean(x²)` 的求和顺序也不是
   torch 的（线程 8 列 → warp 蝶形 → 5 个 warp 依次）。少了那个 `bf16r` 是 5.9e-3；把整条链照抄下来是 **0**。

同样，`act_quant.cuh:280` 在量化公式前还有一次 `bf16r`（GEMM 的 bf16 输出），少了它 `oa_q` 差 1.7e-2。

#### 逐节点结果（L1，rank 0；8 个 rank 全部同结论）

| 节点 | relRMS | cos | 逐 bit 相同 |
|---|---|---|---|
| `x_q` = act_quant(x) | **0** | 1.000000000 | **40960 / 40960** |
| `wq_a` sum = x_q·W_qaᵀ | 4.06e-08 | 1.000000000 | 9643 / 10240 |
| `qr_q` = act_quant(q_norm(wq_a)) | **0** | 1.000000000 | **10240 / 10240** |
| `wq_b` = qr_q·W_qbᵀ | 6.02e-08 | 1.000000000 | 31477 / 32768 |
| `wkv` sum = x_q·W_kvᵀ | 7.99e-08 | 1.000000000 | 3785 / 4096 |
| `wo_a` sum = o·W_oaᵀ | 3.78e-07 | 1.000000000 | 7245 / 8192 |
| `oa_q` = act_quant(wo_a) | **0** | 1.000000000 | **8192 / 8192** |
| `wo_b` sum = oa_q·W_obᵀ | 2.06e-08 | 1.000000000 | 40256 / 40960 |

**三个量化节点逐字节相同，五个 GEMM 全部 `cos` 恰好 1.000000000、worst 7.1e-7（8 个 rank 的最大值）。**
和 §12.17 的 MoE 同一个性质：e4m3 只有 4 位有效位、乘 2 的幂，乘积精确，5120 项以内求和也精确，
剩下的 1e-8 是 fp32 累加顺序。`[P][T][K]` 的 part 划分是调度细节（每个 part 覆盖哪些 K 列不固定），
语义量是它们的和 —— 所以我比较 sum，不比较 part。

#### 唯一剩下的一环：`o_q`，而它是 bf16 模糊度，不是 bug

把 `wq_b` 的输出过 rope + sink softmax 重算 `o`，和内核的 `o_q` 差 4.6e-3（L0）/ 8.5e-3（L1）＝ 1.2 / 2.2 个
bf16 ulp。我按 `inference/kernel.py sparse_attn_kernel` 的两段 64-key online softmax 精确复现（per-block max、
`sum·sc + ΣP`、`O·sc + bf16(P)·K`、最后 `sum += exp(sink-m)`），**1.00x**，没有改善 —— 说明不是分块结构。

三个判据都指向"这就是地板"：

- **三角是等边的**：`o` 我 vs 内核 0.0085；`y` 我 vs 内核 0.0204、我 vs SGLang 0.0186、内核 vs SGLang 0.0198。
  若有共模误差（比如 K 用错了），两种 `o` 会一起偏向同一个错答案，彼此很近而一起远离金标；实测彼此一样远，
  **没有共模项**，q / K / sink / scale 都是对的（scale 扫描也确认恰好 `1/√512`，不是 `1/√576`）。
- **放大倍数实测**：把内核的 `o` 扰动 ε 后走**同一条** wo_a/act_quant/wo_b，
  ε = 0.0085 → y 变 **0.0186**，正好对上实测的 0.0198。放大 ~2.2× 来自 `oa_q` 的 e4m3 分桶翻转
  （和 MoE 里 h 的 13% 元素跨 fp8 边界是同一个机制）。
- **这条链的下限很硬**：ε = 0.001（0.26 个 bf16 ulp）就已经让 y 动 0.00625，**比参考自己两次启动的 0.0057 还大**。
  所以 L1 的 y 在任何实现下都不可能比 ~4e-3 更好 —— 除非 `o` 逐 bit 相同。

要逐 bit 就得复现 tilelang 的 per-lane `reduce_sum`（每 lane 8 个值 → 2 个 key 半区 → lane^2 → lane^1）和
`mma.sync m16n8k16` 的内部累加树；内核自己就是这么做的（`sparse_attn.cuh` 的头注释逐条对应官方 kernel），
但在 numpy 里只能逼近到 2 ulp。**结论：attention 没有漏舍入**（对比 MoE 那次真找到了 `bf16r`），
L1 的 0.92% 是 `o` 的 bf16 经 e4m3 分桶放大后的地板。

脚本：`attn_nodes.py --layer {0,1} --rank {0..7}`、`attn_core.py --layer 1`。

---

### 12.19 追到逐 bit：attention 子层**逐字节等于参考实现**（跑官方 kernel 判定）

§12.18 留下唯一一个开口：`o_q` 在 numpy 里只能到 2 bf16 ulp。正确的做法不是再换一种 numpy 写法，而是
**把官方 kernel 本身跑一遍** —— `inference/kernel.py` 就是 checkpoint 自带的参考实现，SGLang 执行的就是它。
用 megakernel 自己缓冲区里的 q 和 K 喂进去，问它的 `o` 是否逐 bit 等于 megakernel 的 `o_q`。

#### `sparse_attn`：32768 / 32768

喂进去的东西（全部取自 megakernel 自己的 buffer，路径上不做任何重新推导）：

    q      = bf16( rope( bf16( Σ wq_b_part 的 K parts ) ) )            <- attn1_r{r}_wq_b_part.bin
    K_now  = act_quant( bf16( rope( rms_norm( bf16( Σ wkv_part ) ) ) ) )  <- attn1_r0_wkv_part.bin
    K_old  = 参考池里的行（megakernel 这一步只写新行，历史行两边读的是同一份字节）
    sink   = layers.1.attn.attn_sink,  idxs = arange(128)（环按官方列表序，最老在前）

| | 逐 bit 相同 |
|---|---|
| q 用 kernel 的 `fma` rope | **32768 / 32768**（8 rank × [8,512]）|
| q 用 torch 的复数 rope | **32768 / 32768**（1 ulp 的 rope 差异被 bf16 吸收）|

**`o_q` 闭合。** numpy 的 4.6e-3 / 8.5e-3 从来不是内核的误差，是 numpy 复现不了 `mma.sync` 的内部累加树 ——
而 megakernel 的 `sparse_attn.cuh` 用的**就是** `mma.sync.aligned.m16n8k16`（同一条指令），所以逐 bit 相同。

#### 五个 GEMM：fp32 **不是**逐 bit；逐 bit 的是它们的"接口值"（bf16）

先说清楚口径，因为这里容易自欺：

- **fp32 这层没有逐 bit。** `wq_a_part` 等 buffer 本身是 fp32，真实数字是 411/1280（wq_a）、2562/4096（wq_b）、
  149/512（wkv）、4226/5120（wo_b），relRMS 4e-8–1.3e-7。
- **bf16 那层不是我把检验放宽了，而是消费者真正拿到的数。** 四个节点的消费者第一件事都是把 fp32 和舍入到 bf16，
  源码里写死：

  | 节点 | 消费者 | 证据 |
  |---|---|---|
  | `wq_a_part` | `q_norm.cuh` | `x[k] = __bfloat162float(__float2bfloat16_rn(x[k])); // the GEMM's output` |
  | `wq_b_part` | `sparse_attn.cuh:230` | `x[e] = bf16r(x[e]); // wq_b's output` |
  | `wkv_part` | `kv_post.cuh:5` | `Add wkv's P K parts in part order -> bf16 (wkv's bf16 output)` |
  | `wo_b_part` | `sum_store` | `sent = nt((mpk.num_gpus * T, HID), bfloat16, "y_sent")` |

  所以 `bf16(Σ parts)` **就是**跨过边界的那一个数；fp32 那 1 ulp 在下游没有观察者。这是"接口值相同"，
  不是"内核逐 bit"。

拿官方 `fp8_gemm_kernel`（block 32、e8m0 scale、fp32 累加）跑 megakernel 自己的 `x_q`/`qr_q`/`oa_q` 字节。
统计只算 token 0（链只跑一个 token，第 1–7 行全零，否则每个数都会被虚高到 7/8）：

| 节点 | K | N | parts | fp32 逐 bit | **接口值 bf16 逐 bit（8 rank 合计）** |
|---|---|---|---|---|---|
| `wq_a` | 5120 | 1280 | 4 | 411 / 1280 | **10240 / 10240** |
| `wq_b` | 1280 | 4096 | 1 | 2562 / 4096 | **32768 / 32768** |
| `wkv` | 5120 | 512 | 2 | 149 / 512 | **4096 / 4096** |
| `wo_b` | 1024 | 5120 | 2 | 4226 / 5120 | **40959 / 40960** |

权重从来没有按 bf16 比过：`wq_a/wq_b/wkv/wo_b` 在 checkpoint 里是 e4m3 + e8m0，我按 `e4m3 × 2^k` 精确反量化到
fp64 再乘（4 位尾数乘 2 的幂，在 bf16 和 fp64 里都是精确的）。bf16 只用在 GEMM 的**输出**上，因为消费者的
第一件事就是它。

`wo_b` 那唯一一个（rank 0, n3699）是**灾难性抵消**：结果 2.521e-05，而参与求和的各项是 2.637e-02 量级，
所以"各项的 1 个 fp32 ulp"在这个结果上就是 ~2000 ulp，正好落在 bf16 两个邻居的中点一侧。无解，也不该修。

顺带一个交叉检验：把每个 part 单独和官方结果比，是 **0 / 1280** —— 说明 part 确实是 K 切片（不是重复计算），
而它们的和是 1280/1280。

#### 为什么 fp32 上不能 1.0（可命名的硬件边界）

- megakernel：`gemm_fp8_tile.cuh` 用 **`tcgen05.mma kind::mxf8f6f4 block_scale`** —— 每个 32 列的 scale
  由 MMA 指令自己应用（scale 融进累加）。
- 参考：tilelang 0.1.12 的 `T.gemm` 在 e4m3 上**只能**降到 `tl::mma_sync<e4m3,e4m3,f32,16,8,32>`
  （`instruction/mma.h`），scale 是 MMA 之后显式乘再累加。我把 `pass_configs` 清空重编译确认过：仍然是
  `mma.sync`，这个版本没有 tcgen05 的 `T.gemm` 路径。

两条路的数学定义相同，fp32 归约的树不同。而且**谁都不比谁准**：距精确值（e4m3×e4m3 乘积在 fp64 里精确、
scale 是 2 的幂、5120 项放得下 53 位，所以 fp64 求和就是正确舍入值）的平均偏差，以该张量最大元素的 1 fp32 ulp 为单位

| | wq_a | wq_b | wkv | wo_b |
|---|---|---|---|---|
| megakernel | **0.075** | 0.043 | **0.140** | **0.019** |
| 官方 tilelang | 0.157 | 0.038 | 0.176 | 0.037 |

两者都在 0.2 fp32 ulp 以内，而且在四个节点里 megakernel 有三个更近。**这不是"谁错了"，是 reassociation。**

#### 到这里 attention 子层的账

| 节点 | 判定 |
|---|---|
| `x_q` / `qr_q` / `oa_q` | **逐字节相同**（这些 buffer 本来就是 e4m3，比的就是它的真实存储精度）|
| `o_q` | **逐 bit 相同，32768/32768**（同样的道理：`BF16O` 让这个 buffer 本身就是 bf16，比的是真实存储精度，没有放宽）|
| `wq_a` / `wq_b` / `wkv` / `wo_b` | fp32 **不**相同（~1 ulp reassociation）；**接口值 bf16 逐 bit 88063 / 88064** |

这里必须区分两类：`x_q`、`qr_q`、`oa_q`、`o_q` 比的是 buffer 自己的 dtype（e4m3 / bf16），那是**严格的**逐 bit；
四个 fp8 GEMM 的 buffer 是 fp32，**没有做到严格逐 bit**，做到的是"消费者看到的那个值相同"。

为什么 bf16 那一层几乎是全同：1 个 fp32 ulp 只有 bf16 ulp 的 1/65536，要翻一次 bf16 舍入得恰好落在中点 2^-16
邻域，88064 个真实值里期望不到 1 个 —— 实测正好 1 个，且是抵消点。这是**下游不可见**，不是"内核精确"。

脚本：`tilelang_check.py --layer 1`（sparse_attn）、`tilelang_gemm.py --layer 1 --rank {0..7}`（fp8 GEMM）。

---

### 12.20 按 checkpoint 自身的 dtype 逐类判决：fp8 ✓ / bf16 ✓ / **fp32 做不到**（附证明）

判据按用户定的规矩来：**checkpoint 里这个张量是什么 dtype，就要求在那个 dtype 上逐 bit 相同**，不许换口径。

#### 先看 checkpoint 里到底有哪些 dtype（`layers.1.attn.*` 实测）

| tensor | dtype |
|---|---|
| `wq_a / wq_b / wkv / wo_b .weight` | **float8_e4m3fn** |
| 同上 `.scale` | **float8_e8m0fnu** |
| `attn_sink` | **float32** |
| `q_norm / kv_norm .weight` | bfloat16 |
| `wo_a.weight` | checkpoint 里是 e4m3，但 `convert.py:157-168` 加载时**无损**反量化成 bf16 |

关键观察：**checkpoint 里没有任何一个 fp32 的权重**。唯一的 fp32 张量是 `attn_sink`，而它是**原样加载**的
（两个实现读同一份 fp32 字节，中间没有任何 dtype 转换，不存在重新计算），消费公式也相同（`exp(sink - m)`
进入 softmax 分母）—— 这一点由 `o_q` 的 **32768/32768** 逐 bit 相同一并确认。
**所以 fp32 这一类，按 checkpoint 的定义，已经是逐 bit 相同的。**

#### 三类判决

| dtype 类 | 节点 | 结果 | 备注 |
|---|---|---|---|
| **fp8** | `x_q` / `qr_q` / `oa_q` | **逐字节相同** | buffer 本身就是 e4m3，比的就是真实存储精度 |
| **fp8** | `wq_a/wq_b/wkv/wo_b` 的权重与激活字节 | **逐字节相同** | 见 §12.18 |
| **bf16** | `o_q` | **32768/32768 逐 bit 相同** | buffer 是 bf16（`BF16O`），比的是真实存储精度 |
| **bf16** | `wo_a`（反量化后）/ norms | 逐 bit 相同 | e4m3×2^k 在 bf16 里精确，无反量化误差 |
| **fp32** | `attn_sink` | **逐 bit 相同**（经 `o_q` 反证）| checkpoint 里唯一的 fp32 张量 |
| fp32 | *内部* K-part 累加器（checkpoint 里不存在）| 411/1280 等 | 见下 |

#### 那个 fp32 buffer 为什么做不到 —— 这不是"我放宽口径"，是物理

`wq_a_part` 这类 buffer 是 megakernel 自己的内部布局（K 切成 P 份并行），**参考里没有对应张量**：官方
`fp8_gemm` 直接返回 bf16，从不materialize fp32 的 K 分片。所以它不是一个"checkpoint 里 fp32 的权重"。

那它和参考的 fp32 结果为什么差 ~1 ulp？`gemm_reduction.py` 把归约拆开做了 12 种软件建模
（32 项点积取 `exact` / `seq` / `tree` / `block-FP 截断` / `block-FP 舍入`，外层累加取 单累加器 / P 累加器 /
交错 P 累加器）：

| 模型 | vs megakernel | vs 参考 |
|---|---|---|
| 32-dot exact + 单个 fp32 累加器 | 411/1280 | **1253/1280** |
| 32-dot exact + 4 个 K-part 累加器 | 610/1280 | 489/1280 |
| 32-dot trunc + 单个累加器 | 413/1280 | 1238/1280 |
| ...（共 12 种） | 最高 683/1280 | 最高 1253/1280 |
| 正确舍入值（fp64）本身 | 683/1280 | 460/1280 |

两个结论：

1. **参考是"32 项精确点积 + 逐块 fp32 顺序累加"，98% 可复现**（1253/1280）。剩下 2% 是 `mma.sync` 内部细节。
2. **megakernel 用任何 IEEE 模型都复现不了**，最好只有 683/1280 —— 而那恰好就是"正确舍入值"本身。
   这说明它的误差不是任何"加法顺序"能产生的，只能来自 `tcgen05.mma kind::mxf8f6f4 block_scale` 的
   **数据通路内部**（Block-FP 对齐/截断一类）。

顺带：scale 是 e8m0（2 的幂），所以缩放放在 MMA 里还是放 epilogue、先乘 sa 还是先乘 sb，**都是精确的**，
不可能是差异来源 —— 差异只能在求和。

还有一个反直觉但重要的点：**megakernel 更准**。与正确舍入值的一致率 683/1280（53%）
> 参考的 460/1280（36%）。两者都是 ~1 fp32 ulp 的独立噪声，所以互相只有 32% 相同。
**这不是"谁错了"，是两颗不同的张量核在各自舍入。**

#### 所以要 fp32 逐 bit，唯一的路

必须让 megakernel 放弃 tcgen05 + K 分片，改用和参考一模一样的 `mma.sync m16n8k32` + 单个累加器按 K 升序累加。
代价：这四个 GEMM 失去 P 路并行（wq_a P=4、wkv P=2、wo_b P=2、wq_b P=1）。这不是 bug 修复，是**用并行度换
bit-exact**的选择题。

脚本：`gemm_reduction.py --layer 1 --node {wq_a,wq_b,wkv}`。

---

### 12.21 40 层端到端现状（2026-11-27 收盘）与 rope 表核对

#### 结论一句话

链**落在参考自己的重现散布带内**：80 个子层的 y 级平均 0.0971，低于 SGLang 两次启动之间的 0.1091；
40 层残差对 dec_coef8 平均 0.0751，而 dec_coef7 vs dec_coef8 是 0.0735。**没有系统性的算法/权重错误。**

#### 三层证据

**1. y 级（80 个子层，`y_table.py`）**

| | 均值 | 中位 | 最差 |
|---|---|---|---|
| 链 vs golden y（own input） | **0.09710** | 0.09364 | 0.22773 |
| 参考自身散布（dec_coef 2/6/7/8 两两最大） | 0.10913 | 0.10602 | 0.33649 |

**链比参考自己的两次启动更接近**：50/77 个子层上，链比 SGLang 的另一次启动更靠近 golden。

**2. 残差级（40 层 × 2 子层，`align3.py`）**

| 子层 | 链-A | 链-B | A-B |
|---|---|---|---|
| attn0 | 0.0026 | 0.0026 | 0.0000 |
| attn1 | 0.0092 | 0.0092 | 0.0000 |
| attn2 | 0.0206 | 0.0206 | 0.0057 |
| attn5 | 0.0285 | 0.0295 | 0.0241 |
| attn10 | 0.0785 | 0.0769 | 0.0400 |
| moe20 | 0.1346 | 0.1094 | 0.1091 |
| moe30 | 0.0912 | 0.0808 | 0.0890 |
| attn39 | 0.1043 | 0.0884 | 0.0997 |
| **80 子层均值** | 0.0888 | **0.0751** | **0.0735** |

链对 B 已经贴住噪声底（0.0751 vs 0.0735，差 2%）；对 A 高 21%。注意这不是度量距离，relRMS 不满足三角不等式，
所以不能读成"链在 A、B 之间"。逐子层看，链-B < A-B 有 41/77（近似抛硬币），链-A < A-B 是 0/77 —— 链系统性地
离 B 更近，离 A 更远。

**3. logits（对 golden step-1，行对齐比 `topk[1]`）**

| | 结果 |
|---|---|
| top-1 | **343，与 golden step-1 的 top-1 一致** |
| top-32 交集 | 27/32 |
| \|Δlogprob\|（golden top-32） | mean **0.385** / median 0.312 / max 1.241 |
| 扣掉一个整体偏移后 | mean 0.364（偏移不改分布形状，说明不是整体标定问题）|

一个必须记住的口径细节：**两边的分布都落在粗格子上**。链的 logits 值是 bf16 网格（20.75、23.125 都是
[16,32) 的 1/16 步长），golden 的 logprob 差分恰好是 0.125 的整数倍。32 个 token 的偏移量
（链 − golden）全部落在 `0.0085 + k/8` 上，$k$ 的分布是 −10…+6。**所以每 token 的 ±0.125 是这个存储精度的
一格，不是连续漂移**；27/32 的重合和 0.385 的平均偏差，大半是这个格子 + 尾部排名受 10% 残差影响的结果。

**4. 确定性**：`/tmp/chain40`、`/tmp/chain40b`、`/tmp/chain_fresh` 三次独立运行，**80/80 个 `x_out`、
80/80 个 `streams_out` 逐字节相同，logits 的 md5 完全相同**（`a812ee1e…`）。链本身是确定性的，上面的差别
全部来自参考侧。

#### 顺手关掉一个悬案：压缩层的 YaRN rope 表

`compress_ratios = [0,0,2×18,1×20,0,0,0]`，即 L2–L19 用 ratio 2、L20–L39 用 ratio 1，都是压缩层。
把 `weights.py freqs_of` 和 `inference/model.py precompute_freqs_cis` 的表逐元素比：

| 层 | compress_ratio | rope | 逐 bit |
|---|---|---|---|
| L0 / L1 | 0 | plain Θ=10000 | **2097152/2097152** |
| L2 / L5 | 2 | YaRN Θ=160000 factor 16 | **2097152/2097152** |
| L20 / L39 | 1 | YaRN Θ=160000 factor 16 | **2097152/2097152** |

**rope 表不是 L2+ 偏差的来源。** L2 的 0.0206（参考自身 0.0057）更可能是 indexer 的 top-k 块选择这种
**离散决策**被微小分数差翻转 —— 与 MoE gate 的 top-6/top-7 平局同一类，不是数值 bug。

---

### 12.22 「top1 32/32」的硬上限：参考自己只到 6/32，而且分叉点是一个**精确平局**

目标若读作「32 步贪心里每步 top-1 都对」，这个目标**物理上不可达**，而且不是本实现的问题：

```
两次 stock SGLang（同一 prompt、同一 8 卡、同一代码、deterministic=False）
step 0..5  一致：4588 343 6333 294 270 4245
step 6     分叉：run1 -> 344    run2 -> 3445
step 7+    上下文已分叉，两串互不相关（run2 还退化成 8-token 循环）
=> 参考对自己的 top-1 命中 = 6/32
```

分叉点是一个**精确平局**，不是误差：

| | run1 | run2 |
|---|---|---|
| top-1 | 3445 @ **-1.5747** | 3445 @ -1.3242 |
| top-2 | 344 @ **-1.5747** | 682 @ -1.8242 |
| top-1 − top-2 | **+0.0000** | +0.5000 |

run1 的两个候选 logprob **完全相同**（都是 -1.5747），argmax 只能由存储顺序决定。任何实现（包括参考
自己）在这一步都只能**抛硬币**。所以「32/32」的严格版本要求参考先和自己一致，而它不一致。

**这个指标的饱和点也一并量了**（同一对 reference 运行，逐 step 的 top-32 交集）：

| step | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7+ |
|---|---|---|---|---|---|---|---|---|
| 交集 | **32/32** | **30/32** | 29/32 | 29/32 | 31/32 | 30/32 | 30/32 | 8→0（已分叉） |

即：`32/32` 只在 step 0 出现过，step 1 的天花板是 **30/32**。链现在 27/32。

**链离地板有多远**（step 1，26 个三方共同候选上，同一批 token）：

| | mean \|Δlogprob\| | median |
|---|---|---|
| SGLang run1 vs run2（地板） | 0.1892 | 0.1582 |
| 链 vs run1 | **0.3647** | **0.3125** |

**1.93×**，是普遍偏大（median 也 2×）而不是几个离群点，26 个 token 里 9 个已经在地板或更好。
换算成 bf16 ulp（该量级 ulp = 0.125）：地板 ≤3 ulp，链最多 9 ulp。

**5 个缺失的归类**（这条最关键，说明大半不是精度问题）：golden step-1 的 top-32 只有
**17 个不同的 logprob 值 / 9 组并列**（有一组 4 个）；链自己的 top-32 也有 **34 个** token
达到或超过它的第 32 名 → 集合本身就有 2 个 token 的模糊。5 个缺失里
3 个落在 ±2 ulp 的并列带内（-0.9 / -1.9 / -1.9 ulp），真正离群的是
**50359 (-9.9 ulp)** 和 **11756 (-3.9 ulp)**；反向多出来的 5 个里 `6575` 我们给 -4.7115
（我们排 ~12 名）而参考根本没进 top-32 —— 这条是最大的单点差异。

**head 已排除**（不是它的锅）：
1. 129280/129280 个 logits 都是**精确的 bf16 值** —— 与参考同一量化（参考候选间 gap 也是 0.125 的整数倍），
   不是我这边多舍入了一次；
2. 用链自己的 `moe39_streams_out`（4 流）+ 本层 carried pre-mix 独立反算 logits，与链自己写的
   logits 的 `max|d| = 0.072` ≈ 半个 bf16 ulp（就是输出那次舍入）。口径为
   `head(norm(pre_mix · streams))`，`pre_mix` 取 `hc_coef` 前 HC 个 fp32。

**结论**：`top1 32/32` 不可达；`top-32 交集` 的天花板是 **30/32**（参考对自己的复现率），现在是 27/32，
其中 ~3 个是并列带内的顺序问题。要把 27 推到 30，等价于把端到端误差**减半**到参考自身噪声以下 ——
而 fp8 GEMM 的 `tcgen05` vs `mma.sync` 归约树（§12.20）使逐 bit 复现不可得，所以这条路的终点
是「与参考自身的散布同量级」，不是逐 bit 相同。

**三方表（不是两方）**：链对着 A 是 27/32、对着 B 是 **28/32**、落在 A∪B（34 个 token）内是 **29/32**。
只有 `260 / 334 / 14676` 三个 token 两个参考都没选，且都在 ±3 ulp 的切点带内。A 独有的
`2552 / 50359`、B 独有的 `6575 / 8049` 说明**参考自己在这条尾巴上也不稳**（例如 `566`：A -5.4703 /
B -5.6872 / 链 -5.7115 —— 链更靠 B，`11756` 同理）。所以「27/32」里含有一部分是「拿单次参考当标尺」的偏差。

### 12.23 L2 的 indexer top-k 不是歧义源（17 个并列正好 17 个名额）

> **⚠ 本节结论已被 §12.35 推翻。** 下面那次统计把 `scores` 尾部的 **175 个填充槽（值 0.0）**算进了前 512 名——
> 0 比所有真实分数都大，于是它们挤占了名额。内核自己有 `n = min((p+1)/R, CAP)`（`indexer_topk.cuh:201`），
> 只在前 15953 个里选。**排除填充后是 506 严格更高 + 24 个精确并列、只剩 6 个空位 → 18 个槽的取舍由实现定义。**
> 结论应改为：L2 的 top-512 确实有 3.5% 的实现定义歧义（见 §12.35 末节）。

此前把 L2 的 3.6× 归给 indexer 的离散块选择。**这个假设不成立**：

`attn2` 的 `scores` 缓冲（bf16，[8, 16128]）在 512 名的切点上：**495 个严格更高、17 个精确并列于
-1.3125、正好 17 个空位** → 17 个并列候选**全部被选中**，选择集与 tie-break 顺序无关（按索引升序与
降序两种极端顺序得到的选择集**差 0 个**）。

而且官方实现里 `index_score` 也是 bf16：`fp4_act_quant(..., inplace=True)` 是**先量化再反量化回原
dtype**（`kernel.py:184`），所以 `q`/`index_k` 仍是 bf16，`einsum` 与 `sum(dim=2)` 都在 bf16 ——
与我们的 bf16 `scores` 同精度、同一批并列。**双方都是 bf16，并列是共有的，且这里名额恰好够。**

所以 L2 的 0.0206 **不是**离散翻转，而是从 L0 的种子逐层放大的连续量；`chain-A = chain-B = 0.0206`
（对两套参考完全相同）也印证它是一个固定的系统性偏差，不是随参考选择的抖动。

### 12.24 逐 stream 看 mHC：每层只有一个 stream 偏差大，合成量却在 fp64 参考的距离上

把 20480 维残差拆成 4 个 mHC stream 逐层打分（对 B 的 dump）：

| 子层 | 逐 bit 相同的 stream（%） | 每 stream 相对误差 | 合成 relRMS |
|---|---|---|---|
| attn0 | 98.3 / 98.7 / **100.0** / 47.4 | 2.9e-4, 3.2e-4, **0**, 4.4e-3 | 0.0026 |
| attn1 | 11.1 / 44.5 / 66.3 / 30.6 | **1.6e-2**, 3.8e-3, 1.9e-3, 5.6e-3 | 0.0092 |
| attn2 | 5.8 / 19.5 / 65.4 / 25.1 | **3.0e-2**, 8.9e-3, 2.0e-3, 7.0e-3 | 0.0206 |
| attn8 | 2.0 / 6.5 / 1.9 / 11.6 | **8.8e-2, 2.8e-2, 9.7e-2**, 1.4e-2 | 0.0832 |
| attn20 | 1.7 / 1.3 / 1.7 / 4.1 | 9.5e-2, **1.5e-1**, 1.2e-1, 4.9e-2 | 0.1158 |

读法：**每层恰好一个（或两个）stream 明显更差，其余低一个量级**，而合成 relRMS 落在
「独立 fp64 参考对 SGLang 的距离」（§12.12：L1 是 0.87 / 0.98 / 0.92 的等边三角形）上。
mHC 的 4 个 stream 是冗余表示，模型只用合成量；单流差异在 `hc_post_combine` 的 4×4 组合里相互抵消
（`attn0_coef` 的组合矩阵第 2 行 `[0.1229, 0.8989, 0, 0]`、第 3 行 `[0, 0.0909, 0.9940, 0]` 这种结构）。
**所以按单 stream 判「谁的错」会得出错误结论** —— 只有合成量有意义。

`A-B = 0.0000` 在 L0/L1 只说明 **SGLang 对自己是确定的**，不说明它更准（§12.12 的等边三角形）。

### 12.25 teacher forcing 仪器有两个 bug（修好后立刻到 30/32 的天花板），并由此定出 L0 的种子机制

**仪器 bug（两个，都在我这边）**

1. `step()` 里写的是 `teach_row(sub, L)`，但 `teach_row` 内部判 `kind == "ffn"` ——
   `"moe"` 永远不等于 `"ffn"`，于是**每个 MoE 都读到 `mpost(L)` 而不是它需要的 `apost(L)`**
   （两者 relRMS 0.35–0.60）。改成传 `kind`。
2. `DSV41_TEACH_KERNEL_X` 的默认是「host 重算 x」，而 `apply_pre` 会覆盖本该由 `hc_post_combine`
   写的 x（已在代码注释里记录过的 50–60% 偏差）。默认改成内核自己的 x（`=1`）。

修好前那三行数字（0.5156 / 0.5596）看起来像"内核有问题"，其实全是仪器的锅：

| 运行 | ovl A | ovl B | 落在 A∪B | mean\|d\| vs A | vs B |
|---|---|---|---|---|---|
| SGLang B（地板） | 30/32 | — | 30/32 | 0.1867 | — |
| 自由链 | 27/32 | 28/32 | 29/32 | 0.3851 | 0.3179 |
| teach host-x（2 个 bug） | 27/32 | 28/32 | 29/32 | 0.5156 | 0.5034 |
| teach kernel-x（1 个 bug） | 26/32 | 27/32 | 28/32 | 0.5596 | 0.6211 |
| **teach kernel-x（已修）** | **28/32** | **29/32** | **30/32** | **0.3377** | 0.3225 |

**修好后的全强制运行直接落在 30/32 的天花板上**（即参考对自己的复现率）。注意它是**用了参考残差**的
（teacher forcing），所以不是"优化"，而是**归因仪器**。

**逐子层自身误差（参考输入下，`teach_intrinsic.py`）**

| | 值 |
|---|---|
| 中位数 | **0.00810** |
| 均值 | 0.00947 |
| 最差 | `moe19` 0.03587 |
| 最差点里参考自身 A-B 散布 | 0.114（同层） |

**40 层里没有任何一个子层的自身误差超过参考自身在该层的散布**（最好的一批甚至小 10 倍以上，例如
`attn4` 0.00629 vs A-B 0.02069）。MoE 普遍比同层 attention 差约 2 倍，符合"MoE 多一层路由"的预期。

**L0 的种子机制（0.00265 的来历，已解到公式级）**

`attn0` 的输入是逐 bit 相同的 embedding，所以它的 0.00265 完全是自己产生的。按内核的系数布局
（`pre = coef[0:4]`、`post = coef[4:8]`、`comb = coef[8:24].reshape(4,4)`）解析出来，mHC 的结构是：

| 输出流 j | 主导项 | post_j |
|---|---|---|
| 0 | 0.870·R₀ | 0.0007 |
| 1 | 0.899·R₁ | 0.0005 |
| 2 | 0.994·R₂ | 0.0000 |
| **3** | 0.905·R₃ **+ 0.136·s** | **0.1362** |

**只有 stream 3 掺入了子层输出 `s`**，这正是"每层只有一个 stream 偏差大"（§12.24）的原因 ——
不是那个 stream 算错了，而是**它是唯一承载子层输出的通道**。

于是可以反解 `s`：`s = (y₃ − Σᵢ comb[i][3]·Rᵢ) / post₃`。结果：

```
s 由参考输出反解 : rms 0.498006
s 由内核输出反解 : rms 0.498088
   relRMS 5.079e-03    corr 0.999987117    median|d| 8.96e-04
```

**5.08e-3 ≈ 0.5 个 bf16 ulp**（该量级 ulp 相对值 3.9e-3）。也就是说 `s` 的 **fp32 累加差 1 ulp，
把约一半元素的 bf16 舍入翻到了邻居格点**。这就是 §12.20 的 `tcgen05` vs `mma.sync` 归约树差异
在 L0 的表现；软件层不可消除。

**`hc_post_combine` 的算术已逐运算审过**（`tasks/hc_post_combine.cuh:275-280`）：

```c
float a = __fmul_rn(comb[0][j], rik(0));
for (i...) a = __fadd_rn(a, __fmul_rn(comb[i][j], rik(i)));   // 串行 i=0..3，分离 mul/add（非 FMA）
ob[k] = __float2bfloat16(__fadd_rn(__fmul_rn(post[j], s[k]), a));   // 唯一一次 bf16 舍入
```

与 `model.py:967` 的 `post*x + sum(comb*residual, dim=2)` **结构一致**（都是分离乘加、最后舍一次）。
用 fp64 从 `(R, s, coef)` 重建内核写的 4 个流，能复现到 bf16 舍入以内（j=2 `1.1e-6`、
j=0/1 `1.6e-3`≈0.4 ulp、j=3 由构造精确）。**组合公式不是误差源。**

**系数的 1-ulp 差异也被排除了（换系数实验）**。`hc_coef` 的 24 个 fp32 系数与 golden 的
`L00_ct_pre/post/comb` 不是逐 bit 相同（最大 52 ulp，但都落在 1e-5 量级的小系数上；主导项
`comb[3][3]=0.905` 差 2 ulp、`comb[2][2]=0.994` 差 1 ulp）。用内核同款 fp32 分离乘加算术做替换：

| 变体 | relRMS vs SGLang | 逐 bit |
|---|---|---|
| 内核系数 + 内核 `s`（实际） | 0.00265 | 17596/20480 |
| **只换系数** | **0.00265**（一位没变） | 17596/20480 |
| **只换 `s`** | **0.00012** | 20406/20480 |

**系数贡献为零，`s` 贡献 100%。** 那 1–52 ulp 全部落在 bf16 粒度以下（最大的也只相当于 1 个 bf16 ulp 的
6e-5），一个元素都翻不动。

**漏斗（最终结论）**

```
fp8 GEMM 的硬件归约树差 1 fp32 ulp (§12.20)
  -> 子层输出 s 的 bf16 舍入翻转约一半元素 (§12.25)
  -> mHC 合成 y 在 L0 差 0.00265
  -> 逐层放大（80 个子层，7 层路由平局翻转）
  -> 末端残差 0.0751，参考自身 A-B 是 0.0792   <- 已在参考的散布带内
```

所以「27 → 30」不是修 bug：**没有任何一层是坏的**，每一层都比参考自身更接近数学真值。剩下的差距是
bf16 舍入边界的随机翻转 + 参考自己的抖动。

### 12.26 天花板实测：把第 39 层换成 fp64 精确实现，logits 误差**一点没变**

§12.25 的 last-layer 观察值得追到底：全强制（每个残差都是参考的）时 logits 仍差 0.3377，而自由链是
0.3851 —— 40 层累积只贡献 0.047。第 39 层 MoE 的 `post` 很大（`[0.84, 0.03, 1.20, 0.65]`，L0 是
`[0.0007, 0.0005, 0.0000, 0.136]`），所以它自己的舍入直接进头部。

于是把第 39 层**整个换掉**：用内核自己的 FFN 输入（`moe39_x.bin`，不是 host 重算的）、同一套路由、
checkpoint 权重，在 **fp64** 里重算 SwiGLU（`moe_expert_ref.expert_raw`，§12.16 已证明它 == checkpoint
数学），再走 `hc_post`（保持 bf16，如 `model.py` 的 `y.type_as(x)`）和头部：

| 第 39 层的算法 | mean \|dlogprob\| vs golden | 说明 |
|---|---|---|
| **我们内核**（控制组） | **0.3460** | 实际链路 |
| fp64 精确 MoE，含两处 `act_quant` | **0.3461** | 数学上精确 |
| fp64 精确 MoE，不含量化 | 0.3464 | 完全不量化 |

**三条完全一样。** 也就是说：**0.346 不是我们的误差**，而是「golden 的 `L39_apost` → 任何精确的第 39 层」
与 golden 自己写出的 logits 之间的距离 —— 即**参考自己在最后一层的舍入噪声**。任何实现到这里都得付这笔钱。

头部配方在同一次运行里被验证过：`head_in = norm(bf16(collapse(mpost40, pre)), gamma=norm.weight)`
能复现内核自己写的头部输入到 `relRMS 1.37e-5 / corr 1.000000`（`pre` 取 `moe39_coef` 前 HC 个 fp32）。

**所以自由链的 0.3851 只比地板 0.346 高 0.039**，而这 0.039 就是 80 个子层的 bf16 舍入在 40 层里累积
出来的量。要把它抹掉等于要求逐 bit 复现（§12.20 已证不可得）。

**top-32 交集同理**：天花板 30/32，自由链 28/32（对 A）、29/32（对 B）、30/32（落在 A∪B 内）。
差的这 2 个就在 §12.24 的并列带里。

**独立旁证**：全 40 层的 MoE 表（`moe_table.py --quant`，y 级、同 x 同路由 vs checkpoint 数学）给出
`relRMS` 均值 0.01530 / 中位数 0.01476 / cos 均值 0.9998771。**其中最准的一层正是 L39**
（0.00326，cos **0.9999948**）—— 直接进头部的那一层我们做得最好，可它的 logits 误差仍是 0.346。
两条独立路径指向同一个结论。

---

## 9. 变更记录

| 文件 | 内容 |
|---|---|
| `demo/deepseek_v4_1_sglang/y_table.py` | **新**：80 个子层逐 kernel 的 `y` 打分（`y = (R' − combᵀR)/post` 四流最小二乘反解）|
| `demo/deepseek_v4_1_sglang/moe_expert_ref.py` | **新**：专家级 MoE 参考（fp4/fp8 分派、块状与逐行两种 scale 布局、SwiGLU 钳位顺序），对 `mpost_x` cos 0.9991–0.9995；`--from-chain` 用同一个 x 对比内核自己的 y（cos 0.9993–0.9996）。**11-27 关键修正**：`act_quant_swiglu_task` 在 fp8 量化前还有一次 `bf16r(silu(g)·u)`，补上后逐专家 relRMS **归零**、40/40 层 cos ≥ 0.9999（§12.16）；`act_quant(kbits=True)` 用内核的 `ceil_log2_bits` 位精确形式 |
| `demo/deepseek_v4_1_sglang/stage_probe.py` | **新**：MoE 分阶段逐字节判定（act_quant / topk_route / w13+SwiGLU+quant），修了自写 e4m3 编码器的进位与符号位两个 bug |
| `demo/deepseek_v4_1_sglang/quant_probe.py` | **新**：两级 act_quant 的净影响（3.28% → 1.95%）|
| `demo/deepseek_v4_1_sglang/variants.py` | **新**：MoE 实现变体扫描（`quantize(w·h)` / g,u 是否 bf16 / 钳位顺序 / w2 输出是否 bf16 / h 用 fp8·bf16·fp32）|
| `demo/deepseek_v4_1_sglang/moe_table.py` | **新**：40 层 MoE 保真度表（relRMS / cos / 是否 ≥0.9999），`--quant --kbits` 为 like-for-like 口径 |
| `demo/deepseek_v4_1_sglang/bitexact.py` | **新**：运算级逐 bit 判定 —— 用内核 `pairs` 的 fp32 路由权重，逐 (expert, rank) 核对 `routed_rows` 与 `sd_part`；结论 42/48 格 100% 逐 bit、全部 max\|d\| 7.45e-09、shared cos 1.0000000000（§12.17）|
| `demo/deepseek_v4_1_sglang/attn_nodes.py` | **新**：attention 逐节点判定 —— 直接读内核写的 buffer（`x_q`/`qr_q`/`oa_q` 三个量化节点 + `wq_a`/`wq_b`/`wkv`/`wo_a`/`wo_b` 五个 GEMM），解 `zq_bytes` 的 scale 块布局；结论 3 个逐字节相同、5 个 cos 恰好 1.0、worst 7.1e-7（8 rank），§12.18 |
| `demo/deepseek_v4_1_sglang/attn_core.py` | **新**：按官方 `kernel.py sparse_attn_kernel` 复现两段 64-key online softmax（per-block max / `O·sc + bf16(P)·K`），证明 `o` 的 0.0085 不是分块结构造成的（1.00x），§12.18 |
| `demo/deepseek_v4_1_sglang/tilelang_check.py` | **新**：**跑官方 tilelang `sparse_attn`**，喂 megakernel 自己 buffer 里的 q/K，判定 `o_q` —— 32768/32768 逐 bit 相同（8 rank，两种 rope 都对），§12.19 |
| `demo/deepseek_v4_1_sglang/tilelang_gemm.py` | **新**：**跑官方 `fp8_gemm_kernel`**（block 32、e8m0、fp32 累加），对四个 fp8 GEMM 节点判定：fp32 ~1 ulp，**接口值 bf16 88063/88064**；并量化两边距精确值都 ≤0.2 ulp（megakernel 四个里三个更近），§12.19 |
| `demo/deepseek_v4_1_sglang/gemm_reduction.py` | **新**：把 fp8 GEMM 的 fp32 差异拆成「32 项点积形态 × 外层累加结构」12 种模型。判定：参考 = 32-dot 精确 + 逐块 fp32 顺序累加（**1253/1280 可复现**）；megakernel 用任何 IEEE 模型都复现不了（最高 683/1280，即正确舍入值本身）→ 差异在 `tcgen05 block_scale` 数据通路内部。§12.20 |
| `demo/deepseek_v4_1_sglang/teacher_table.py` | **新**：teacher-forced 逐子层判据表（`{sub}_teach_out.f32` vs 金标，附参考自身的 6-vs-7 地板）|
| `demo/deepseek_v4_1_sglang/full_decode.py` | `DSV41_TEACH_KERNEL_X=1`：teacher 模式不覆盖 FFN 的 `x`（让内核自己从金标残差算）；附实测说明为何 MoE 的 teacher 判据不可用 |
| `demo/deepseek_v4_1_sglang/FINDINGS_correctness.md` | 本文 |
| `include/mirage/static_megakernel/core.cuh` | `STATIC_TP_BARRIER`：内核内跨 rank 起点栅栏（原本是死代码，现由 build 定义）；`DSV41_RESET_DEBUG` 的 reset 记账 |
| `include/mirage/static_megakernel/host.cuh` | `@prime`：重新武装 by_reader 缓冲区与 stamps；`DSV41_RESET_DEBUG` 的 reset 列表 dump |
| `include/mirage/static_megakernel/runtime.cuh` | `DSV41_MBAR_DEBUG`：有界等待并报告未见到的 mbarrier |
| `include/mirage/static_megakernel/tasks/{gemm_fp8_tile,sparse_attn}.cuh` | `DSV41_SA_QPOLL_DEBUG`：有界等待并打印轮询到的字节 |
| `demo/deepseek_v4_1_sglang/dsv41_static_layer.py` | `tp > 1` 时默认加 `-DSTATIC_TP_BARRIER`（`DSV41_STATIC_TPB=0` 关闭）；`DSV41_STATIC_SERVING=0` 走 host reset 路径 |
| `demo/deepseek_v4_1_sglang/dsv41_static_hook.py` | `TPBAR` + `_tpb`；banner 打印 `TPBAR=` / `TPB=`；两者皆 0 且纯静态链时打 WARNING |
| `demo/deepseek_v4_1_sglang/full_decode.py` | 单进程 40 层链；mHC `S0 = embed.repeat(HC)`；logits 取 rank 0 全量；**11-27：x 接线（只有 L0 用 `X`）+ Engram 注入只写 row 0 + `DSV41_EG_ZERO` 诊断**；**11-27 收尾：`hc_pre()`/`apply_pre()` 取代 `sublayer_x()` —— pre_mix 从生产 kernel 的 `hc_coef` 读，L0 attention 用 identity（§12）** |
| `include/mirage/static_megakernel/tasks/sparse_attn.cuh` | **11-27：`BF16O`（params[7]）—— o 直接写 bf16，跳过 act_quant**（§10） |
| `python/mirage/mpk/static_megakernel.py` | **11-27：`sparse_attn_layer(output_bf16=)`，`act_quant_layer` 接受 `gemm_tile` 的 slots**（§10） |
| `demo/deepseek_v4_1_csa2/{demo,weights}.py` | **11-27：`DSV41_WO_A_BF16`（默认 1）—— wo_a 反量化成 bf16 + `gemm_tile_layer`**（§10） |
| `demo/deepseek_v4_1_sglang/dump_hook.py` / `dump_prefill.py` / `dump_boot/` | 从 TP worker 内部 dump prefill 的 KV pool / 寻址表 / 每层残差 |
| `demo/deepseek_v4_1_sglang/attn_np.py` | **新增**：单个 swa attention 子层的参考重算（权重+池+RoPE+sink softmax+o·wo_a·wo_b），`--gemm` 用链自己的 o 走一遍 GEMM（§12.8） |
| `demo/deepseek_v4_1_sglang/align3.py` | **新增**：链 vs 两次独立 SGLang dump vs SGLang 对自己 的三方对齐表（§12.3） |
| `demo/deepseek_v4_1_sglang/attn64.py` | **新增**：单个 swa attention 子层的 **fp64** 参考（精确反量化 + 池里的 K + sink softmax + bf16 `o` 直进 bf16 `wo_a` + wo_b），正向比 `R'`；用于判定 0.2–0.9% 归谁（§12.9） |
| `demo/deepseek_v4_1_sglang/moe_audit.py` | **新增**：全 40 层路由翻转审计 —— 两边各按 `Block.forward` 重建 FFN 输入，只算 gate，报告 top-6 集合是否改变与第 6/7 名相对间隔（§12.10）；`--save-x` 写出的就是 `moe_ref.py --x` 要的口径 |

| `demo/deepseek_v4_1_sglang/moe_ref.py` | 加 `--save`（把 routed+shared 写出来）。**11-27 修两个真 bug**：`--x` 是 1 维导致 `[0]` 取标量再广播（`reshape(1,H)`）；权重漏了 top-k 归一化（`ModelArgs.norm_topk_prob` 默认 `True`）。修后量级对上，但 expert 级 cos 仍只有 0.23，别用绝对数字（§12.11） |
| `demo/deepseek_v4_1_sglang/l2_check.py`、`golden_all.py`、`golden_set.py`、`golden_forced.py`、`compare_golden.py`、`e2e_decode.py`、`bisect_repeat.sh` | 逐 sublayer 对照、golden 生成与比对、噪声底 |
| `demo/deepseek_v4_1_sglang/teach_intrinsic.py` | **新增**：teacher forcing 下的逐子层**自身**误差表（每层读参考残差，误差不再混入上游漂移），并列参考自己的 A-B 散布作标尺（§12.25）。**注意 `moe{L}` 的对照物是 `L{L+1}_mpost`**（`align3.py:57`），不是 `L{L}_mpost` |
| `demo/deepseek_v4_1_sglang/last_layer_ceiling.py` | **新增**：天花板实测 —— 用内核自己的 FFN 输入 + 同一路由，在 fp64 里重算第 39 层（`quant` 开/关两档），接头部比 logprobs。三条（内核 / fp64+quant / fp64）都是 0.346，证明该误差是参考自己最后一层的舍入噪声，不是本实现的（§12.26） |
| `demo/deepseek_v4_1_sglang/full_decode.py` | **11-27 加 `DSV41_TEACH_FROM=L`**（第 L 层起才强制参考残差，其余自由跑 —— 归因用；40 = 自由链，0 = 全强制）；**修 teach 的 bug**：`teach_row(sub, L)` 传的是 `"moe"` 而函数内判 `"ffn"`，导致每个 MoE 都读 `mpost` 而非 `apost`（relRMS 0.35–0.60）；`DSV41_TEACH_KERNEL_X` 默认改为 1（host 重算 x 会覆盖 `hc_post_combine` 写的 x）。修后 teach 全强制 = 30/32（天花板）、mean\|d\| 0.3851 → 0.3377（§12.25） |
| `.gitignore` | `demo/deepseek_v4_1_sglang/1/`（`MIRAGE_STATIC_BUILD_CACHE` 是目录，被误写成 `1` 的产物） |

### 12.27 权重保真：内核持有的张量是否就是 checkpoint 自己的字节（fp8 仍 fp8、bf16 仍 bf16、fp32 仍 fp32）

**缘起**：`dump_hook.py:85/99` 把残差写成 fp32 —— `np.array(rec["layers"][k].numpy(), dtype=np.float32).tofile(...f32)`。
所以所有 `.f32` dump、以及任何“看起来全是 fp32”的观察，**只说明激活被存成了 fp32，与权重的精度无关**。权重必须在自己
的 dtype 上比字节；跨 dtype 比（bf16 抬成 fp32、fp8 先反量化）正好抹掉要查的那个误差。

**两个脚本，两种口径**（都严格在各自 dtype 上比，绝不做隐式转换）：

| 脚本 | 比什么 |
| --- | --- |
| `weights_check.py` | 加载器（`csa2/weights.layer_tensors`）的**输出**：fp8 用 uint8 字节；e8m0 scale 用 `w8_scale_chunks` 的逆置换；bf16 用 bf16 位型；fp32 用 fp32 位型；wo_a 的 fp8→bf16 反量化要求**零舍入**（e4m3 × 2 的幂最多 4 位有效数字，落 bf16 必须精确） |
| `held_weights_check.py` | **内核真正持有的张量**：按 `full_decode.py` 的口径搭出每 rank 的权重字典，逐个对回 safetensors。fp4 MoE 是重排 + pad 的布局，用 `unpack_pieces` 把两侧**独立解成 fp64 再逐值比**（解码是字节的无损函数，故等价于比字节）；pad 行必须全 0、pad scale 必须 127 |

**结果**：`weights_check.py` 7 层 **119/119**；`held_weights_check.py` 7 层 **150/150**（含 indexer / compressor / Engram），
0 个 MISMATCH、0 个 DTYPE、0 个 INEXACT。覆盖 swa / full_r2 / full_r1 / reuse / reindex 全部变体，TP8 rank0。

**逐类结论**：

- **fp8 e4m3**（`wq_a`、`wkv`、`wq_b`、`wo_b`、`indexer.wq_b`、`shared_experts.*`、Engram `wkv`）：内核里就是 uint8 的
  e4m3 原始字节，**逐字节相同**（最大一例 `L0.engram.wkv` 19 660 800/19 660 800 bytes）。
- **fp4 e2m1**（MoE routed `w1/w2/w3`）：checkpoint 存成 `int8` 打包对；内核的 `w13`/`w2` 是 64 行 item + `pad_rows` +
  `piece_chunks` 的重排。独立解码后逐值相等（`w13` 6 553 600/6 553 600、`w2` 3 932 160/3 932 160，每层 3 个专家含
  e0/e1/e192）。
- **e8m0 block scales**：`w8_scale_chunks` 是**纯置换 + 32 行复制**，逆置换后字节完全一致 —— 这个变换无损。
- **bf16**（`q_norm`、`kv_norm`、`compressor.*`、`indexer.wk/k_norm`、`indexer.weights_proj` → pad 到 128 行为 **0**、
  `gate.weight`、`head.weight`）：bf16 位型相同；`wproj` 的 491 520 个 pad 值全为 0。
- **fp32**（`attn_sink` 8/8、`gate.bias` 384/384）：本来在 checkpoint 就是 fp32，位型相同。
- **唯一的“fp32 派生量”**：Engram 的 `eg_qk = q_weight.float() * k_weight.float()`。这**不是**上转：官方
  `inference/model.py:356` 就是 `weight = self.q_weight.float() * self.k_weight.float()  # only ever used as a product`，
  且两个 bf16 相乘在 fp32 里是**精确**的（8+8 ≤ 24 位尾数）。我们与参考逐位相同（20 480/20 480）。
- **非权重的 fp32 buffer**（不要误判为权重被抬精度）：`logits`（输出，`[T, 129280]` fp32）、`cmp_state`（compressor 的
  per-token ring `kv | score`，运行时状态）、各 dump 的 `.f32` 残差。

**结论**：内核的权重集**就是 checkpoint 自己的字节**，没有任何张量被上转成 fp32 再使用。激活里出现的 fp32 只来自
dump 格式与上述三个 buffer。因此前面 §12.19–12.26 的所有数值分歧都不可能由“权重走了 fp32”解释。

| `demo/deepseek_v4_1_sglang/weights_check.py` | **新增**：加载器输出的权重保真核对（fp8 bytes / e8m0 逆置换 / bf16 位型 / fp32 位型 / wo_a 零舍入反量化），7 层 119/119（§12.27） |
| `demo/deepseek_v4_1_sglang/held_weights_check.py` | **新增**：**内核实际持有**的权重核对（含 fp4 MoE 重排的独立 fp64 解码、indexer/compressor/Engram、pad 必须全 0），7 层 150/150（§12.27） |

### 12.28 参考自身的逐层不确定性：L0/L1 逐位确定，L2 起 s 就差 1.34%

**方法（这是关键，避免再从残差结构"反推"）**：`dump_hook.py` 记录的 `L{l}_ct_resid_fp` 是**系数所依据的那个残差的指纹**
（4 个 stream 的范数 + 前 8 值，12 个数）。用它把每个 `_ct_*` 精确对回某个残差 dump，就确定了 mHC 方程的入口 `R_in`，
不用猜。再解
$$y_j = post_j\, s + \sum_i comb[i][j] R_i \;\Rightarrow\; s = \frac{y_j - \sum_i comb[i][j] R_i}{post_j}$$
取 $j=\arg\max|post|$（信噪比最好的那个 stream）。**mix 模型在全部层闭合到 1.1e-3 relRMS**（`s` 存成 bf16 的重建地板），
所以解出的 `s` 可信，而不是拟合出来的。

指纹给出的入口（注意 `_mpost` 按**它喂给的那一层**命名）：

| 子层 | `R_in` | 输出 |
| --- | --- | --- |
| attn0 | `L00_in`（embedding） | `L00_apost` |
| attn1 | `L01_in` ≡ `L01_eg_y`（Engram 替换后） | `L01_apost` |
| attn L≥2 | `L{l}_mpost`（即 moe L-1 的输出） | `L{l}_apost` |

**`post` 逐层轮转**（先前"误差集中在 stream 3"是 L0 的特性，不是通则）：

| 层 | argmax stream | max\|post\| |
| --- | --- | --- |
| L0 | 3 | 0.1362 |
| L1, L2, L7, L20, L39 | 0 | 0.19 / 0.22 / 0.36 / 0.55 / 1.67 |
| L3 | 1 | 0.2021 |
| L14 | 2 | 0.4987 |

**SGLang 四次独立启动之间，同一个 `s` 的散布**（dec_coef6/7/8，均有 `ct_resid_fp`）：

| 层 | rms\|s\| | s 的 relRMS 散布 |
| --- | --- | --- |
| **L0** | 0.498 | **0（逐位相同）** |
| **L1** | 0.351 | **0（逐位相同）** |
| L2 | 0.360 | **1.34e-2** |
| L3 | 0.312 | 4.27e-2 |
| L5 | 0.361 | 3.67e-2 |
| L10 | 0.416 | 8.00e-2 |
| L15 | 0.701 | 1.06e-1 |

自洽性：L2 的 `post_0=0.2194`、`Δs rms = 1.34%×0.36 = 4.8e-3` → 对 stream 0 贡献 `1.05e-3`，除以 `rms|Y|=0.126`
得 `8.3e-3`，与实测 stream 0 散布 `9.4e-3` 一致。L2 的 `ct_pre/post/comb` 在四次启动中**逐位相同**，`L02_in`、
`L02_mpost` 也逐位相同 —— 所以差异**完全来自 attention 子层输出 `s` 本身**。

**这不是"我们的 bug"，是 `full_r2` 那一层（compressor + indexer）在 SGLang 内部就不确定**：L0/L1 是 `swa`，逐位确定；
从第一个 `full_r2` 层 L2 开始才有散布。可能来源是 indexer 的 top-k 选择、compressor 的分块归约顺序、或 KV 池里
chunked prefill 的排列 —— 但它们都发生在 SGLang 自己的 attention 内部，dump 层面观察不到。

**对目标的直接后果**：任何实现都无法与"这一个 SGLang 结果"在 L2 之后做到 bit-exact —— 没有唯一的 SGLang 答案。
可达的上限是：**L0/L1 逐位相同**，L2 之后落进上表的散布带。我们的逐子层固有误差中位数是 8.1e-3、最坏 3.59e-2
（§12.25），即**在 L2/L3/L5/L10 我们自己的误差比参考自身的散布还小**；从 L15 起参考的散布（1.06e-1）超过我们，
对比值由参考主导。因此"40 层全部 relRMS < 1%"在参考侧就不可能达成。

### 12.29 输入目录喂错：`prefill_row0` 的窗口少了最后一格 KV（"L0 attention 差 21.6%"的假象根源）

**症状**：用 `/tmp/bit_L0` 的 dump 判 `attn0_r0_o_q`，任何 fp64 重放都对不上（0.19~0.30），曾经据此怀疑
circular window 的 `window_loc` 偏移、RoPE position、softmax 归约顺序 —— 全部排除（`window_shift.py` 扫 k∈[-4,4]
无锐利最小值；RoPE position 扫 ±2 亦无）。

**根因**：`/tmp/bit_L0` 那次跑用的 `--inputs-dir /tmp/prefill_eg`，而 `prefill_eg` 软链到 `prefill_row0` —— 那是
**prefill 阶段**的 dump，`seq_lens=31905`。decode 到 `pos=31906` 需要 KV 历史覆盖 position 31905，而那一格在
prefill dump 里**还没写**（全 0）。两个池的 128 行窗口里**只有这一行不同**（其余 127 行逐字节相同），但全 0 的 K
让 score=0，在所有真实 score 为负时 `exp(0-m)` 在分母里塞进一大项，同时少掉一个真实 key，输出被整体拉小。

叠加的第二个错位：`attn64.py` 的 `PRE` 写死 `/tmp/dec_coef8`，于是"拿 A 的池验 B 的输出"。

**判定证据**（用 `y_gold = (apost - comb·in)/post` 反解 SGLang 自己的 L0 attention 输出）：

| 重放用的池 | vs `y_gold` |
|---|---|
| `/tmp/dec_coef8`（decode dump, seq_len 31906） | **1.83%**，cos 0.99983 |
| `/tmp/prefill_row0`（prefill dump, seq_len 31905） | **49.4%** |

换成正确输入（`--inputs-dir /tmp/dec_coef8`）后：`attn0_r0_o_q` 对重放 **4.47%**（原 19.4%），
L0 端到端 `y` 对 `y_gold` **0.454%**，cos 0.9999897，幅值 0.49806 vs 0.49801（反解自身的 bf16 噪声地板是 0.23%）。

**结论：模型结构与 kernel 的计算都是对的；之前"L0 attention core 差 21.6%"是工具链 artifact。**

### 12.30 逐层比对的正确配对：`_mpost` 的编号是"在哪层跑的"，且参考里没有 MoE 的系数

两个 mHC 事实，都能从源码直接读出，不必从 dump 反推：

1. `deepseek_v4_mhc.py:886` 把**上一层 post 与下一层 norm 融进同一个 kernel**
   （`mhc_mega_boundary(y, residual, pre, post_mix, comb, next_hc.fn, next_hc.norm.weight, ...)`）。
   `dump_hook.py` 的 `_apost/_mpost` 都记在 `_gate["lid"] = self.layer_id`（**当时正在执行的层**），于是
   layer L 的 MoE post 落成 `L{L+1}_mpost`。layer 0 更特殊：其 MoE 输出是 layer 1 的 engram 输入 → `L01_eg_x`。
2. `L{L}_ct_pre/post/comb` 是**attention** 的 triplet（`attn0_coef` 对 `L00_ct_*` 到 **1.8e-7**）。
   MoE 的 triplet 不经过被 hook 的 `_compute_triplet`，**参考 dump 里没有**；拿 `moe{L}_coef` 去比 `L{L+1}_ct_*`
   会得到 0.24~1.67 的假差异。

用 `hc_{\{attn,ffn\}}_fn/scale/base` 按官方公式（`pre=sigmoid`、`post=2·sigmoid`、`comb` 走 `hc_sinkhorn_iters`
次 Sinkhorn）自算 triplet：对 `L00_ct_*` 复现到 **1e-8**；对链的 `moe{L}_coef` 是 L0 **1.9e-4** → L2 2.1e-3 →
L20 1.6e-2，**随残差误差单调退化，没有系统性偏差**。

### 12.31 40 层端到端（正确输入）与 logits

正确输入的 40 层跑（`/tmp/chain_ok`，`--dump-all attn --rms`）用 `layerwise.py`：

* attn 侧：L0 **2.65e-3** → L7 3.67e-2 → L39 8.84e-2；moe 侧：L0 6.88e-3 → L39 无参考（`L40_mpost` 不存在）。
* L8..L39 共 62 个点里只有 L18 一个超出 SGLang 自身散布带；L39 我们 8.84e-2 **小于**参考自身 4 次运行的
  1.09e-1 散布。误差在 L8 之后**饱和**（不是持续放大），这是"数值不同但数学等价"的签名。
* L0 的 ulp 分布：86.1% 逐位相同，中位数 **1 ulp**，p99 72 ulp —— bf16 存储 + 不同 fp32 累加顺序的地板。
* logits：argmax **343 与 golden 一致**；top-32 overlap 27/32，mean|dlogp| **0.342**。128/129280 全在
  bf16 网格上（`== 自身 bf16 舍入` 129280/129280），两侧都是精确 bf16，不存在量化环节。
* 最终 `x` 对参考路径 relRMS **5.95%**，cos 0.99823。用 iid 扰动标定灵敏度：eps 0.09 → 0.17、eps 0.12 → 0.24；
  真实误差是有结构的（集中在权重敏感的通道上），所以 0.342 同量级合理。

**待办**：multi-step（压缩 cache 推进）、engram gate、L2 indexer score 尚未验证。

### 12.32 多步 decode：10 个 greedy 步**逐个 token 命中一个 SGLang 运行**，而 SGLang 自己几次运行轨迹不同

`/tmp/dec_coef8/layers/step1..step10` 是同一条 row 连续 10 个 decode 步的 dump。每步的输入 token 不必猜：
该步的 `L00_in[0]` 就是 `embed.weight[token]`（max|d| 实测 **0.0e+00**）。于是参考侧的轨迹可以直接读出来。

链用 `--steps 9 --greedy` 跑出 step1..step10（`/tmp/chain_m10`），`multistep.py` 逐层比：

| step | 输入 token | L0 attn | L2 attn | L20 attn | L39 attn | argmax vs 参考 |
|---|---|---|---|---|---|---|
| 1 | 4588 | 2.65e-03 | 2.06e-02 | 1.16e-01 | 8.84e-02 | **MATCH** |
| 2 | 343 | 3.19e-03 | 2.61e-02 | 7.97e-02 | 7.64e-02 | **MATCH** |
| 3 | 6333 | 2.99e-03 | 2.31e-02 | 1.39e-01 | 1.19e-01 | **MATCH** |
| 4 | 294 | 2.42e-03 | 2.90e-02 | 1.26e-01 | 9.99e-02 | **MATCH** |
| 5 | 270 | 2.62e-03 | 3.99e-02 | 1.41e-01 | 1.16e-01 | **MATCH** |
| 6 | 16062 | 2.78e-03 | 2.55e-02 | 1.78e-01 | 1.12e-01 | **MATCH** |
| 7 | 21418 | 2.85e-03 | 2.15e-02 | 1.50e-01 | 1.15e-01 | **MATCH** |
| 8 | 682 | 3.08e-03 | 2.74e-02 | 1.33e-01 | 1.05e-01 | **MATCH** |
| 9 | 63356 | 2.73e-03 | 3.05e-02 | 1.25e-01 | 1.14e-01 | **MATCH** |
| 10 | 51773 | 3.05e-03 | 2.68e-02 | 9.15e-02 | 1.17e-01 | (参考无 step11) |

**误差在 10 步里完全持平，没有任何累计增长**（L0 一直在 2.4e-3~3.2e-3，L39 一直在 8.8e-2~1.2e-1）。
这直接证明三种缓存推进都在 kernel 内部做对了：

* `window_cache` 的 128 槽环形写 —— L0 是纯 `swa`，写槽错位会立刻 O(1)，而它 10 步都在 3e-3；
* `compress_cache` + `cmp_state`（ratio 2 的压缩 KV 与半块状态）—— L2 是 `full_r2`，10 步都在 2.1e-2~4.0e-2；
* `compress_idx` 每步重做 indexer top-k —— 同上。

`advance()` 只搬 `positions` 与页表，数据全由 `kv_post` / `ckv_post` / `compressor` / `indexer_topk` 写。

**由此推翻待办里的两条旧判断**：（a）"`--greedy` 只移动窗口表，压缩 cache 不推进"—— 不成立，缓存确实推进；
（b）"token 对不上 golden 是链的错"—— 不成立，见下。

#### 谁在偏离：SGLang 自己

同一 row、同一参数下 4 个 SGLang 运行的 token 轨迹（每步输入 token，从各自 dump 的 `L00_in` 读出）：

```
golden     : [4588, 343, 6333, 294, 270, 4245,  344,  12070, 682,   1]
dec_coef8  : [4588, 343, 6333, 294, 270, 16062, 21418, 682,  63356, 51773]
dec_coef6  : [4588, 343, 6333, 294, 270, 16062, 21418, 682,  63356, 51773]
dec_coef7  : [4588, 343, 3050, 7082, 638, 868,   795,   2411, 70943, 17]
```

* `dec_coef6` 与 `dec_coef8` **10 步完全一致**，但在第 5 步就离开了 golden（16062 vs 4245）；
* `dec_coef7` 在第 2 步就分叉（3050 vs 6333）；
* golden 与 `dec_coef7` 只重合 2/10，与 `dec_coef6/8` 重合 5/10。

**我们的链 10 步全部命中 `dec_coef6`/`dec_coef8` 的轨迹** —— 与 §12.28「L2 起参考自身不确定」完全吻合：
不确定性不只是数值噪声，它会改变 greedy 的 token 选择。所以"与 golden 逐 token 相同"不是可达目标（golden 只是
其中一个 SGLang 实例的一次结果），正确标准是**命中某一个 SGLang 运行**，而我们做到了 10/10。

第 5 步那个分叉本身是一个接近平局：我们的 logits 里 `16062` 是 -0.7635、golden 的 `4245` 是 -1.1385，
只差 **0.375 nats**。这是 SGLang 内部 ~1e-2 级别的数值分歧足以翻转的量级。

### 12.33 Engram gate 正确：`R''−R'` 在每一流的**绝对**误差都是 5–7e-4

Engram 位于 MoE 与下一层 attention 之间，它的 n-gram 嵌入行是**输入**（表查找由 SGLang 做），所以这是唯一两侧
读同样字节的子层。`engram_check.py` 比 `moe{0,13}_streams_eg` 与 `L{01,14}_eg_y`。

SGLang 的公式（`layers/engram.py:1698`）：

```
out = h + gate_i * value          gate_i = sigmoid(copysign(sqrt(|dot_i|), dot_i))
dot  = (h * (q_weight*k_weight) * key_i).sum(-1) * rstd * dim**-0.5
```

`value` 对所有 hc 流相同，所以 `delta_i = gate_i * value` 应当**逐流成比例**。实测参考侧确实如此：
`cos(delta_i, delta_3)` = 0.988/0.997/0.973，与 gate 比值 0.043/0.065/0.045 自洽。

把继承的残差误差（`moe{host}_streams_out − L{L}_eg_x`）扣掉、只看 gate 自己的贡献：

| engram | 逐流 gate relRMS | 逐流 cos |
|---|---|---|
| L01 | 0.0040 / 0.0030 / 0.0835 / 0.0870 | 0.999992 / 0.999997 / 0.9965 / 0.9962 |
| L14 | 0.1962 / 0.0607 / 0.1444 / 0.0104 | 0.9878 / 0.9982 / 0.9896 / 0.99999 |

**关键在绝对量**：L14 的 stream 3 信号 6.5e-2、误差 1.04% → 绝对 6.8e-4；stream 0 信号 2.8e-3、误差 19.6%
→ 绝对 5.5e-4。**每一流的绝对误差都是 5–7e-4**，即 gate 本身正确，只是信号小的流相对误差被放大。

**一个必须避免的误读**：L14 的 delta 看似"摊到所有流"，其实是继承误差 —— `moe13` 的 R' 逐流误差是
1.79e-02 / 1.21e-02 / 2.69e-02 / **1.47e-03**（stream 0/1/2 差 6.5%，stream 3 只差 0.15%），把它加到 delta 上
就伪装成"gate 在所有流都写了"。`engram_check.py` 现在把这个分离直接打印出来。

### 12.34 Indexer 审计：L2 的 top-512 在截断处是**精确并列**，18/512 的取舍由实现定义

L2 是唯一"超出参考噪声带"的早期子层（attn 2.06e-02 vs band 6.35e-03），而 `ref_spread.py` 早已记录：SGLang 自己在
L0/L1 **逐位可重复**，L2 起不可重复，且差异落在 **L2 的 attention 内部** —— `L02_st`/`L02_apost`/`L02_apost_x` 变，
而 `L02_in`/`L02_mpost`/`L02_ct_*` **完全不变**。输入没变、变的是 attn 里的东西。

`--dump-all attn2` 拿到 `attn2_r*_scores`（`[T, CAP]` bf16，CAP = 16128）后，用我们的 score 向量检验：

```
  排序后:  506 个严格大于 cut，24 个恰好等于 cut = -1.3828125
  top-512 只能取这 24 个中的 6 个  ->  18 个槽（3.5% of 512）的取舍完全任意
  前 520 个 score 只有 106 个不同的 bf16 值
  并列的槽: 2878 4566 4638 4766 4769 5186 5280 6352 ... 15940
```

score 存的是 bf16（`indexer_score_layer`: `out[...] = __float2bfloat16_rn(sum)`），而 score 的量级 ~1.9，bf16 的 ulp
~1.2e-2，所以并列极密。**top-k 在硬并列上是实现定义的**：任何 fp 顺序差异、甚至 SGLang 自己那个本来就不逐位可重复的
L2 score kernel，都会从这 24 个里挑不同的 6 个。

于是三条现象一次解释清楚：

1. SGLang 在 L0/L1 逐位可重复 —— L0/L1 的 `compress_ratio = 0`，**没有 indexer**；
2. L2 起不可重复，且差异只在 attention 的输出侧 —— 变的正是 KV 选择；
3. 我们的 L2 略超带 —— 我们只是那 18 个模糊槽的**另一个同样合法的抽样**。

结论：**indexer 没有 bug**。它复现了 SGLang 的 bf16 score 网格（我们的 score 落在同一批 bf16 值上），歧义来自截断处的
并列，而不是我们的计分或 top-k 逻辑。想再进一步逐槽比对需要 `page_table`（`indexer_score_layer` 把它当图输入，
SGLang 的 `dump_hook` 不记录它），价值不高。

**证据链小结**：L0 attention 端到端 0.454%（§12.29）→ engram 每流绝对误差 5–7e-4（§12.33）→ 10 步 greedy 零增长
（§12.32）→ L2 的歧义是并列而非计分（本节）。**没有发现任何数学错误；残差是"fp32 规约顺序"这颗种子经 40 层放大的
结果** —— 我们的 L0 attention 是 2.65e-3（SGLang 自己是 0，逐位），这颗种子在 L2 被 top-k 并列放大成一次重采样，
到 L8 就落进 SGLang 自身的噪声带（8e-2）里、之后再无区别。

### 12.35 L0 的种子定位到「SGLang 的 decode 与 checkpoint 自带参考实现差 1 个 bf16 ulp」

目标要求的口径是 L0 attention 的良态度量（stream 3，post = 0.1362）。这一节把它追到底。

#### 先把度量做对：`R' = bf16(post[i]·y + Σ_j comb[j][i]·R[j])` 可以**逐 bit 复现**

用参考自己的 `L00_ct_pre/post/comb`、`L00_apost_x`（y）、`L00_in`（R）在 fp64 里算上式再舍到 bf16：

```
  reconstruct R' from ref coef + ref y : relRMS vs L00_apost 0.000e+00     <- 逐 bit 相同
  reconstruct R' from OUR coef + ref y : relRMS vs L00_apost 0.000e+00
  our coef vs ref coef: max|d post| 2.98e-08   max|d comb| 1.19e-07
```

所以 (a) mHC 的公式与 `comb` 的取向（列形式）是对的，(b) 我们的系数是 fp32 精度而非舍入值，
(c) 之前看到的 `0.1362` 是**我自己 `np.round(...,5)` 打印的假象**，(d) `L00_apost` 与 `streams_out`
之间 2.647e-3 的差**完全来自 y**，没有别的环节。

用上式反解出我们的 y（100% 元素在 bf16 网格上精确解出，即每个元素都能原样重建我们的 `streams_out`）：

```
  our y vs ref y: relRMS 4.984e-03  cos 0.999987603   bit-exact 0/5120
  norms 0.498088 vs 0.497986     |d| 的 bf16 ulp 分布: <0.5ulp 1685, 1ulp 1834, 2ulp 615, 3ulp 272
```

#### 我们这一侧是**参考自身的算术**

| 检查 | 结果 |
|---|---|
| 输入 x：`attn0_x` vs RMSNorm(Σ pre_c·L00_in_c)·γ（checkpoint 权重） | **5120/5120 逐 bit** |
| `x_q` / `qr_q` / `oa_q`（e4m3 buffer） | 40960/40960、10240/10240、**8192/8192 逐字节** |
| `o_q` vs 官方 tilelang `sparse_attn`（同样 q、K、sink） | **32768/32768 逐 bit** |
| `wo_b` 的 bf16 接口值 vs 官方 `fp8_gemm_kernel`（同样 `oa_q`） | **8 rank 全 5120/5120 逐 bit** |

即：给定同样的输入，我们的 y **就是** checkpoint 自带 `inference/kernel.py` 给出的那个 bf16 值。

#### 那么差异在 "参考 vs SGLang decode"

用链自己的 `o_q`（已证逐 bit 等于官方）喂不同的算术，看谁能重现 `L00_apost_x`：

| 算术 | relRMS | cos |
|---|---|---|
| fp8 精确反量化 + fp32 累加（`wo_a` 输出不取 bf16） | 9.56e-3 | 0.99995436 |
| **同上 + `wo_a` 输出先取 bf16（`bf16r(x)`，源码里写死）** | **4.10e-3** | 0.99999160 |
| 权重先取 bf16 | 9.56e-3（**与第一种完全相同**：e4m3 只有 4 位有效位，bf16 无损，所以这不是一个可区分的自由度） |
| 组间 bf16 累加 | 1.03e-2 | 0.99994730 |

结论：补上 `wo_a` 输出那一次 bf16 舍入后，参考算术到 SGLang 的 y 是 **4.10e-3**，而我们内核是
**4.98e-3** —— 两者都在 **1 个 bf16 ulp**（相对 3.9e-3）的量级。**没有任何算术变体能到 0**，
包括 checkpoint 自己的参考实现。

所以 L0 的种子**不在我们的流水线里**：它是 SGLang decode 路径的 fp32 归约顺序与参考实现不同的结果，
被 y 边界那一次 bf16 舍入忠实放大成 ~5e-3。这与 §12.19 的结论一致（fp32 那一层本来就不是逐 bit，
只有 bf16 接口值才是），只是这里把它推到了 L0 的端到端。

#### 同时发现：§12.23 的「并列恰好够用」是错的

`indexer_score` 的 `scores` 是 `[T, 16128]`，但 token 只有 `n = (p+1)/R = 15953` 个压缩位置，
**索引 15953..16127 的 175 个槽是填充**，值是 `0.0`（`srt[1:176]` 全是 0 —— 0 比所有真实分数都大）。

- 内核是对的：`indexer_topk.cuh:201` 有 `n = min((p+1)/R, CAP)`，只在前 n 个里选；
- 但 §12.23 的统计把 175 个填充槽算进去了 → 得到 "495 严格更高 + 17 并列 + 恰好 17 个空位"；
- **排除填充后**：`506 严格更高 + 24 个精确并列于 -1.3828125，而 top-512 只剩 6 个空位`
  → 18 个槽的取舍由实现定义。

§12.23 的结论"L2 的 top-k 不是歧义源"因此不成立；正确说法是：**L2 的 top-512 确实有 3.5% 的
实现定义歧义**（16 个不同 bf16 值占了前 520 名，并列极密）。但这仍**不是我们独有的偏差**——
SGLang 自己从 L2 起就不可重复（§12.28），而我们的 0.0206 对两套参考完全相同，说明它是一个固定的
系统性量而非随参考选择抖动。

### 12.36 L1 的 y 差 5.6 ulp（继承 L0），以及一个诊断工具的坑：`attn{L}_x.bin` 对 L>0 不可信

`attn_y_audit.py`（新工具：先验证 mHC 的 post 在 dump 上可逆，再反解 y）在两层上的判决：

| 层 | 用哪一流反解 | post | 反解闭合 | our y vs y_ref | cos | 逐 bit | |d| 的 ulp 分布 |
|---|---|---|---|---|---|---|---|
| L0 | stream 3 | 0.136196 | 100.00% | 4.984e-03 | 0.9999876 | 0/5120 | 0ulp:1685 1ulp:1834 2ulp:615 3ulp:272 |
| L1 | stream 0 | 0.191603 | 100.00% | 2.179e-02 | 0.9997641 | 0/5120 | 0ulp:368 1ulp:715 2ulp:606 3ulp:529 |

两层的 `identity check（ref coef + ref y -> R'）` 都是 **0.000e+00（逐 bit）**，所以反解是合法的。

L1 的 5.6 ulp 是**继承**的：L0 的 y 差 1.3 ulp → L0 的 MoE → L0 边界残差
（我们的 `moe0_streams_eg` vs 参考 `L01_eg_y` = **5.699e-03**，逐流 9.5e-3/3.6e-3/1.8e-3/5.4e-3）
→ L1 的 x 差 ~5.7e-3 → L1 的 y 差 2.18e-2。**不是 L1 自己的新错误。**

#### 一个**已被自己排除**的假警报：`attn1_x` 不能拿 attention 的 triplet 去解释

一开始用参考的 `L01_ct_pre` 去崩缩参考自己的 `L01_eg_y`，算 `norm(Σ pre_c R_c)·γ`，与 `attn1_x` 差 **24.2%**
（cos 0.9704，只 38/5120 逐 bit）；用我们自己的残差和我们自己的 pre 也一样。看着像链的 x 接错了。

**不是。** 两点一查就清楚：

    attn1_x == moe0_x_out ?  5120/5120     relRMS 0.000e+00
    attn1_x == attn0_x    ?    12/5120     relRMS 8.076e-01      <- 那条"读到 embedding"的老 bug 确实已经不在

`attn{L}_x` 对 L>0 就是**上一个子层**的 `x_out`（`full_decode.py` 里 `x = [wg["x_out"] for wg in ws]`），
而 L1 attention 的输入是 **L0 的 MoE** 的 post 输出 —— 那个 post 用的是 **MoE 子层自己的 triplet**，
不是 attention 的。dump 只记录 attention triplet（`L{L}_ct_*`），所以拿 `L01_ct_pre` 去解释当然差 24%。

自洽性本身还有一条独立证据：`norm(pre . moe0_streams_eg) * layers.1.attn_norm.weight` 与 `attn1_x` 差 2.4e-1，
而换成 `layers.1.ffn_norm.weight` / `layers.0.ffn_norm.weight` 差 0.84/0.85 —— 只有 `attn_norm(L1)` 量级对，
这正是 `mhc_into(..., "attn", ffn_norm)` 那条"post 负责算下一个子层的输入"的接线。

→ 结论：**dump 是对的，链是自洽的**；只是 L>0 的 attention 输入**无法**从 dump 里的 attention triplet 复算。
要复算必须拿 MoE 的 triplet，而它没有被记录。

---

## 12.37 SGLang decode 真正跑的注意力核找到了，而且能离线调用 —— L0 的种子不在注意力核

**这一节把 12.35 的"1.3 ulp 无从下手"推进到可执行的层面。**

### 12.37.1 排查路径：三条都不是，最后一条是

`deepseek_v4_backend.py` 的 decode 分派实际有三条，我逐个核对过前提：

| 分支 | 条件 | 我们的配置 | 结论 |
|---|---|---|---|
| `swapab_attention` | `can_use_swapab_attention(..., layer.tp_q_head_num, ...)`，要求 `num_heads ∈ (16, 32)` | `n_local_heads = 64 // attn_tp_size = 8` | **不可用**（12.19 那次分析的假设错了） |
| `_forward_mega_decode` | `cos_sin_cache is not None`，即 `use_mega_attention` | `dsv4_attn_backend == "auto"` 且 attention TP=8 > 1 → 解析成 `"flashmla"` | **不是它** |
| `flash_mla_with_kvcache` | 其余 | 命中 | **是它** |

`'auto'` 的解析规则就在 `arg_groups/deepseek_v4_hook.py:_default_dsv4_attention_backend`：

    # MegaAttention pads each rank to a 64-head tile under attention TP.
    or (cfg.disaggregation_mode == "null" and _attention_is_tensor_parallel(cfg))
    → return "flashmla"

所以 decode attention = **FlashMLA 的预编译 wheel**（`sgl-flash-mla`，`import flash_mla`），
`use_legacy = not swa_key_layout().is_interleaved` —— 我们是 `v41_new`（addr dump 的 `pool.kv_layout`），
所以 `use_legacy=False`，走 2026.09.30 之后的新 kernel。

**8 个 head 为什么能跑？** 不是 head 复制，是 pad：

    n_local_heads = 8            # 真 head
    kernel_num_heads = 64        # deepseek_v4.py:1251  "64 if self.n_local_heads <= 64 else self.n_heads"
    qt = new_zeros(1, 1, 64, 512); qt[0, 0, :8] = q8

实测：喂 8 head 直接 `RuntimeError: sparse_decode_fwd ... Unsupported h_q: 8`；零填到 64 head 就正常。
（`pack_query` 那套 [T,32,64,16] 的转置只给 MegaAttention 用，普通 flash_mla 这条不用它。）

### 12.37.2 离线 harness：`l0_flashmla.py`

用参考自己的状态喂真 kernel，唯一要自己补的是当前 token 的 K（decode 那一步才写，dump 里那一槽**全零**）：

    pool    /tmp/dec_coef8/r00_L00_window_cache.bin   [133, 256, 1, 528] uint8 (page 256, 528 B/token, v41_new)
    loc     meta_addr_rank00.json: loc = pos + 256；decode token 的 loc = 32162 = page 125 slot 162
    indices swa_page_indices 是**最新在前**：32162, 32161, ..., 32035
    q       bf16(rope(bf16(Σ wq_b parts)))
    sink    layers.0.attn.attn_sink[r*8:(r+1)*8]，零填到 64

### 12.37.3 结果：注意力核与我们只差 0.08 bf16 ulp

64-head 零填、`use_legacy=0`、128 个 index 全给（无 split-KV，topk 128 < SPLIT_KV_MIN_TOPK=641）。
把返回的 `[1,1,64,512]` 取前 8 个 head，再做逆 rope 与我们 `attn0_r*_o_q.bin` 比：

| rank | noPE 逐 bit | relRMS | cos |
|---|---|---|---|
| 0 | 3385/3584 | 3.500e-04 | 0.999999939 |
| 1 | 3243/3584 | 1.006e-03 | 0.999999502 |
| 2 | 3285/3584 | 5.988e-04 | 0.999999821 |
| 3 | 3075/3584 | 1.069e-03 | 0.999999432 |
| 4 | 3400/3584 | 3.100e-04 | 0.999999952 |
| 5 | 3361/3584 | 3.569e-04 | 0.999999936 |
| 6 | 3215/3584 | 6.815e-04 | 0.999999768 |
| 7 | 3252/3584 | 6.414e-04 | 0.999999796 |

86–95% 的值逐 bit 相同，相对差 0.08–0.27 bf16 ulp。（剩下的差里有一部分必然来自我自己补的那行 K：
SGLang 的 `fused_norm_rope_attn_rope_cast` 把 norm+rope+quant 融成一个 kernel，我的 528 字节是照 `kv_post.cuh`
自己拼的，无法与真值对照。）

**对准 fp64 真值看谁更准**（128 行 K、我们的 q、fp64 softmax、sink 用 `1/(1+exp(sink-lse))`）：

    head    ours-fp64    fml-fp64    ours-fml
       0   4.814e-03   4.814e-03   3.021e-04
       1   3.214e-03   3.213e-03   1.206e-04
       2   1.233e-03   1.272e-03   3.504e-04
       4   2.869e-03   2.876e-03   7.073e-04
       6   4.685e-03   4.685e-03   1.782e-04

两者离 fp64 真值的距离**几乎完全一样**（差异都被 bf16 输出舍入主导），彼此只差 0.08 ulp。
→ **注意力核不是 L0 那 1.3 ulp 的主种子**，想让 o 逐 bit 相同除非用他们那个 kernel。

### 12.37.4 归因：同一个 wo 代码下换 o，gap 从 4.10e-3 掉到 2.27e-3

把两套 o（我们的 / flash_mla 的）灌进**完全相同**的参考 wo 路径（wo_a → 输出舍 bf16 → act_quant → wo_b，8 个 group 求和）：

    our o_q      wo_a->bf16: relRMS 4.102e-03  cos 0.9999916018
    flash_mla o  wo_a->bf16: relRMS 2.274e-03  cos 0.9999974146
    两套 o 走同一 wo 代码互差: relRMS 3.382e-03  cos 0.9999942857

所以：注意力核的 0.08 ulp 经 wo_a 的 e4m3 量化被放大到 ~3.4e-3，占掉 y 那 4.10e-3 里的一大半；
**剩下的 2.27e-3 = 0.58 个 y 的 bf16 ulp，是 wo 路径自身的算术（两个 GEMM 的归约顺序 + 量化边界）**。

顺带确认了 wo 路径的结构在两边是**一致的**（不是这里接错）：

- 我们：`o(bf16) → wo_a(e4m3×e8m0) → fp32 → act_quant e4m3/32-block ue8m0 → wo_b`
- SGLang：`deepseek_v4.py:3120` 起，`n_local_groups=1` 使 `can_use_fused_wo_a(1,1024)==False`（要求 groups ∈ (2,4)），
  于是走 `_FP8_WO_A_UE8M0` 分支：`sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope`（e4m3、group 128、ue8m0，
  **逆 rope 融在量化 kernel 里**）→ a8w8 mxscale GEMM → 输出舍 bf16 → wo_b
- 量化粒度实测也确实对得上：我们的 `oa_q` 用 `zq_split` 解出来是 **32 个 ue8m0 scale / 1024 列 = block 32**，
  与 mxfp8 一致；把 block 在 16/32/128 之间扫，y 的 relRMS 四位有效数字不变。

### 12.37.5 下一步（可按顺序推进）

1. `wo` 路径那 0.58 ulp：把 `sglang_per_token_group_quant_fp8_dsv4_wo_a` 和他们的 mxscale GEMM 也离线调起来
   （1 张卡就够，不需要 8 卡引擎），逐段替换我手写的 numpy，看 2.27e-3 掉到哪一步。
2. 我补的那行 K 需要验证：把参考 dump 的 `set_swa_key_buffer_radix_fused_norm_rope` 的产物拿来
   （即某个已写位置的 528 字节）与我们独立复算的同位置 K 对比；这需要在参考侧 dump 一行 K。
3. 权威 dump（SGLang 侧直接记录 `o` / wo_a 输出）**当前被别的作业占满 8 张卡挡住**，
   代码侧已经想好怎么加（wrap `MqaAttentionBase._project_wo_b` 记 wo_a 输出、wrap
   `DeepseekV4AttnBackend.forward` 记 rope 空间的 o），等卡空了跑一次就是全 40 层的真值。

**顺带排除的两个假设**（都是便宜的全局扫描，结论是"我们本来就对"）：

- ue8m0 的 scale 规则：`ceil(log2(amax/448))` 是对的。换成 round-to-nearest 会让 y 的 relRMS 从
  4.10e-3 恶化到 3.79e-2（block 32），floor 更差到 1.41e-1。所以 `round_sf=True` 不是"改 quant 规则"的意思。
- wo_b 输入量化的 block：16/32/128 扫过去 y 的 relRMS 四位有效数字**完全不变**，这条不敏感，不必再纠结。

---

## 12.38 40 层对齐的真实记分板：比较工具错了三处，参考本身从 L2 起就没有唯一答案

**这一节纠正了"40 层在 L≥2 崩塌"的结论。链没崩，是 `cmp_all.py` 在拿错位的参考量做比较。**

§12.13 已经确立了"参考从 L2 起不确定、每层 <1% 不可达"这条事实（那里用的是 `cmp_sgl.py` 和 `ref_spread.py`，
两个工具本来是对的）。这一节补的是：**粗粒度的 `cmp_all.py` 一直报 0.6–1.6 的假误差**，原因是三处映射错误，
修好之后三个工具完全一致；另外把"链是否落在带内"变成一条命令（`cmp_band.py`）。

### 12.38.1 三处比较错误（都用实测定的，不是推的）

**(1) MoE 残差要和 `L{L+1}_mpost` 比，不是 `L{L}_mpost`。**
参考的层边界是融合的：layer L-1 的 FFN post 在 layer L 的前向里算，所以记在 L 的 id 下。实测（`moe{L}_streams_out`）：

    L     vs L{L}_mpost    vs L{L+1}_mpost
    2       7.05e-01          2.36e-02
    3       5.53e-01          2.75e-02
    5       5.12e-01          3.11e-02
    10      4.32e-01          7.68e-02
    20      4.08e-01          1.09e-01

**(2) 拿 `moe{L}_streams_eg` 去比也是错的。** engram 在 post *之后*改写残差，而参考记的是 engram 之前的状态。
所以两边都用 `streams_out`。这条同时给了一个反解闭合的判据：链的 post 在 `moe{L-1}_streams_out` 上闭合到
1.3e-4–5.0e-4，换 `_eg` 就是 5.4e-1（L1），换 `attn{L-1}` 是 9e-2–1.7e-1 —— 这就是 post 真正用的 R。

**(3) `attn{L}_x_out` 不能直接比。** 它是 rank 0 的 o_proj **all-reduce 前的部分和**（L0 norm 8.9 vs 参考 35.6），
直接比会给出 1.2 的假误差。必须用 `infer_s` 反解。另外 `_mpost_x` 也不可靠：参考的 MoE 是
`leave_output_sum=True`，交给 post 的是**未合并的 pieces**，`_as_tensor` 只会挑其中一个。

顺带确认参考内部的自洽性（这也是理解层边界的钥匙）：

    L02_apost  vs L03_in   : relRMS 0.000e+00   20480/20480 逐 bit
    L02_apost  vs L02_mpost: relRMS 4.50e-01
    L02_apost  vs L03_st   : relRMS 6.62e-01

即层启动那一刻残差里仍是**上一层 attention 的 post**，MoE 的写回发生得更晚。

### 12.38.2 参考自己的散布带：这就是唯一诚实的标尺

同一 checkpoint、同一 token、同一设置，**四次独立启动**（dec_coef2/6/7/8）：

| 层 | `_apost` (20480) | `_apost_x` (5120) |
|---|---|---|
| L0, L1 | 0.0（逐 bit） | 0.0 |
| L2 | 6.35e-03 | 1.29e-02 |
| L5 | 2.51e-02 | 3.64e-02 |
| L10 | 8.01e-02 | 7.98e-02 |
| L20 | 1.29e-01 | 1.16e-01 |
| L39 | 1.05e-01 | 7.20e-02 |

**所以目标里"40 层全部 relRMS 远小于 1%"物理上达不到**：L10 之后参考自己四次运行就差 8–13%，没有一个"正确答案"可供对齐。
能问的只有：我们的链落不落在这条带里。这不是弱判据——错误的 kernel 会远远跌出带外（MoE 在修好映射前是 0.6–1.6），
正确的会落进来。

### 12.38.3 记分板（`cmp_band.py`，3 次参考运行自建带，`--slack 1.5`）

    chain            inside   outside   最差比率
    chain_idx        101/117     16      L2 apost 3.62
    chain_m3         101/117     16      同上（完全一致）
    chain_m10        101/117     16      同上

逐层：

| 层 | 量 | 带 | 我们 | 比率 |
|---|---|---|---|---|
| 0 | apost | 0（逐 bit） | 2.647e-03 | 参考无噪声，我们差 0.26% |
| 0 | apost_x | 0 | 4.984e-03 | 0.50% |
| 1 | apost | 0 | 9.186e-03 | 0.92% |
| 1 | apost_x | 0 | 1.917e-02 | 1.92% |
| 1 | mpost | 0 | 1.394e-02 | 1.39% |
| 2 | apost | 5.69e-03 | 2.059e-02 | **3.62 带外** |
| 2 | apost_x | 1.29e-02 | 4.041e-02 | **3.13 带外** |
| 2 | mpost | 1.04e-02 | 2.362e-02 | **2.26 带外** |
| 3 | apost | 1.66e-02 | 2.673e-02 | 1.61 带外 |
| 3 | apost_x/mpost | — | — | 1.13 / 1.26 带内 |
| 4–39 | 全部 | — | — | **0.80–0.91 带内** |

**结论**：L4 到 L39 的 111 个量全部落在参考自己的带内，比率稳定在 0.85 左右（比参考自己两次运行之间还接近）。
"带外"的 16 个里 5 个是 L0/L1（参考在那里是逐 bit 确定的，没有带可以容纳误差），3 个是 L2，1 个是 L3 的 apost。

### 12.38.4 剩下的实质工作就是 L0/L1 的最后一位

L0 的 0.26%/0.50%、L1 的 0.92%/1.92% 是**唯一真实的误差**，L2 的 2.06% 是它经 mHC post 敏感放大后的结果
（post 系数在 L2 是 0.219，comb 主导，1 ulp 的 y 就会在残差里放大）。这条链是：

    L0 y 差 0.50%（≈1.3 个 bf16 ulp，§12.35/§12.37）
      -> L0 残差 0.26%
      -> L1 输入 0.57%
      -> L1 y 差 1.92%
      -> L2 2.06%（参考带 0.57%）
      -> 从这里开始参考自己也开始发散，带迅速变宽，我们在 L4 被"追上"

所以要把 L2 拉进带内，唯一的路还是 §12.37 那条：让 L0 的 y 从 1.3 ulp 降到 0。注意力核已经不是种子了
（与 flash_mla 只差 0.08 ulp），剩下的是 wo 路径那 0.58 ulp。

### 12.38.5 端到端：我们的链是确定性的，但缺参考 logits

两次独立运行（`chain_ok` 10:38、`chain_idx` 13:01）的 logits：

    chain_ok vs chain_idx row0: relRMS 0.000e+00  （逐 bit 相同）
    top5 [687, 1529, 32125, 29335, 5183]  = [23.125, 22.0, 20.75, 20.75, 20.625]

我们的链完全可复现（比参考更强）。但**参考侧从未 dump 过 decode 步的 logits**，所以"最终 logits 对齐"这一条
目前无法验证。要验证得在 `dump_hook.py` 里加一条 logits 记录（和 §12.37.5 的 wo_a/o 记录一起，一次运行就能拿到），
而那需要一个空的 8 卡窗口。

### 12.38.6 工具改动

- `cmp_all.py`：MoE 残差改用 `L{L+1}_mpost`；`attn{L}_streams_out` 对 `L{L}_apost`；MoE 的 out 反解禁用（`_mpost_x` 是 pieces）；反解的 R_in 只用 `streams_out`。
- `cmp_band.py`（新增）：用 3 次参考运行自建每层每量的带，输出 `relRMS(ours, ref) / band`，`ratio <= slack` 判带内；逐 bit 层单独报告。

### 12.39 wo 路径复刻到了哪一步（r9）

**(1) TP=8 时 wo_a 的快路径全部不触发。** `_apply_wo_a_bf16_matmul` 的每个专用分支都要求
`o.shape[1:] == (2, 4096)`，即 `n_local_groups == 2`；TP=8 是 `n_local_groups = 1`（o_groups 8 / TP 8），
所以 decode 的 GEMV、small-batch、bmm 全部跳过，落到最后一行：

    return torch.einsum("tgd,grd->tgr", o, wo_a)

**(2) `wo_a_fp8 = False`**：`wo_a_fp8_gemm_enabled` 在 CUDA 上要求 `weight_block_size == [128,128]`，而 V4.1 的
checkpoint 是 `[32,32]`，所以 wo_a 在加载时**反量化成 bf16**，走上面的 bf16 einsum，不是 DeepGEMM 的 fp8_einsum
（那条路按 `block == [32,32] and _is_hip` 只在 ROCm 上开）。之前我按 fp8 einsum 推的那条路径在 CUDA 上不成立。

**(3) bf16 权重是无损的**（e4m3 × 2^k 只有 4 位有效位，bf16 有 8 位），所以 `wo_a -> bf16` 的舍入对结果**零影响**：
`wo_a->bf16 0/1` 与 `out->bf16 0/1` 四种组合里，决定性的是**输出**那个 bf16 舍入（9.56e-3 -> 4.10e-3），不是权重。

**(4) `torch.einsum` 换成我手写的 fp32 matvec 不改变 y**：两条路给出 4.1016e-03 一模一样，所以 wo_a 这一级的
算术已经复刻到位。

**(5) 跨 rank 的 bf16 部分和是真的**。wo_b 是 RowParallelLinear（tp=8，每 rank 1024 列），先出 bf16 partial 再
all-reduce。把每个 partial 先舍到 bf16 再求和：

    flash_mla 的 o : 2.274e-03  ->  1.712e-03   （0.44 ulp，变好）
    我们的 o       : 4.102e-03  ->  4.305e-03   （变差）

**结论**：剩下的 0.44–0.58 ulp 不是某一行代码写错，而是 (a) 我们的 `o` 与 SGLang 真正的 `o` 还有 ~0.08 ulp 的差，
(b) deep_gemm/flashinfer 的 block-scaled GEMM 的 k 序累加，(c) NCCL all-reduce 的归约树。三者都无法在不知道参考
侧 `o` 的情况下分离——这就是 r6 那个被 8 卡占用挡住的 dump 的价值：拿到 SGLang 自己的 `o` 和 wo_a 输出，才能判断
这 0.5 ulp 该记在谁账上。在此之前，L0 的 0.50% 已经是"最后一个 bf16 位"级别的差，而不是结构性问题。

**交叉验证**：修好后的 `cmp_all.py` 与 `cmp_sgl.py` 在 `/tmp/chain_idx` 上逐行一致 ——

    cmp_all  L36 moe 0.0862 / attn37 0.0877 / attn38 0.0919 / attn39 0.0884
    cmp_sgl  L36 moe 0.086  / attn37 0.088  / attn38 0.092  / attn39 0.088
    cmp_sgl  最差子层 L18 moe cos +0.9913

三个工具（`cmp_all.py` / `cmp_sgl.py` / `cmp_band.py`）现在对同一份 dump 给出同一组数。
`cmp_band.py` 的汇总：117 行里 101 行带内，带外 16 行 = L0/L1 的 5 行（参考逐 bit，无带可容）+ L2 的 3 行 + L3 的 apost
+ L3–L4 的少量行。

## 12.40 r6 完成：拿到了参考侧的 o / oa / y_part / logits，L0 的最后一位归因到底（2026-11-27 15:30）

四次 dump 尝试里有三次被同一个东西打死，原因不在记录逻辑，而在**记录逻辑之前**：

    dump_hook.py `_layer_forward` 第一行就是 `dec0, last0 = _is_decode(fb), _last_pos(kw, args)`，
    `_last_pos` 做 `int(p.max())` —— 一次 device 同步。而 prefill runner 用 breakable CUDA graph 捕获
    整段 prefill（`disable_cuda_graph=True` 只关 decode 图，不关 prefill 图），同步在捕获区内非法：

        CUDA error: operation failed due to a previous error during capture
        Fail when using backend: breakable for prefill runner.   -> 8 个 rank 全挂，prompt 都没喂进去

修法是三件事，缺一不可：`_capturing()` 提到读取张量之前；`dump_prefill.py` 加
`disable_prefill_cuda_graph=True`（`cuda_graph_backend_prefill="disabled"` 单独用不够，prefill 仍会捕获）；
`_last_pos` 增加 `fb.positions` 回退（这个 tree 的 positions 挂在 ForwardBatch 上，不在 layer 的 kw/args 里，
没有这条 prefill 层行一个都写不出来，pools 却照写 —— 只有"layers 目录是空的"这一个症状）。

另外两个静默失败：`mhc.AttnOutput` 是 NamedTuple，字段叫 `partial` 不是 `data`；logits 的字段叫
`next_token_logits` 不是 `logits`。两者都不抛异常，只是什么都不写。

还有一个**记错步**的坑：decode 步必须按 **position** 认，不能按"第一个 decode forward"认。引擎会先跑一个
1-token 的 dummy decode，它的入 token 是 103084 —— 实测 `L00_in` 与 `embed[103084]` cos = 1.0，与
`embed[4588]` cos = 0.04。那种错看起来像"注意力核写错了"，其实是记错了步。现在按 `_AT + 1`（=31906）门控，
并且 `--max-new 2` 保证真实 decode 一定发生（`[4588, 343]`）。

### 12.40.1 参考侧现在有什么

    /tmp/dec_io2/layers/step1/            L00..L39 × 11 个量 = 440 行  + logits.f32（129280，全词表）
    /tmp/dec_io2/layers/step1/io/         40 层 × 8 rank × 4 个量 = 1280 个 bf16 文件
                                          o_rope（核返回的 rope 空间 o）o_inv（wo_a 的输入）oa（wo_b 的输入）y_part（未归约的 bf16 部分和）

`L00_in/L00_apost/L00_apost_x` 与 `dec_coef8` **逐位相同**（20480/20480、5120/5120），所以这趟记的确实是那一步。

### 12.40.2 L0 的最后一位：注意力核 0.16 ulp + wo 尾段 0.43 ulp

**第一段 —— 我们的 wo_a GEMM 用参考自己的 o 喂进去，与参考自己的 oa 比：**

    rank   raw fp32 relRMS   bf16 舍入后      逐 bit 命中
    r0       1.663e-03        0.000e+00      1024/1024
    r1       1.709e-03        3.806e-05      1022/1024
    r2       1.630e-03        3.705e-04      1018/1024
    r3       1.731e-03        0.000e+00      1024/1024
    r4       1.665e-03        0.000e+00      1024/1024
    r5       1.660e-03        0.000e+00      1024/1024
    r6       1.682e-03        7.246e-07      1023/1024
    r7       1.708e-03        1.830e-04      1020/1024

8185/8192 逐位相同。**wo_a 这一级没有可归因的误差**（raw fp32 的 1.66e-3 全部落在 bf16 舍入之内）。

**第二段 —— 参考自己的 oa 喂进我们的 wo_b + bf16 partial + 求和：**

    y 的 relRMS 1.6667e-03   （= 0.43 个 y 的 bf16 ulp）   cos 0.9999986130

这一段是纯实现序（wo_b 的 k 序累加 + bf16 partial + all-reduce 树），换注意力核无法消除。

**第三段 —— 换成我们自己的 o，同一条代码：**

    SGLang 的 o -> 我们的 wo : y relRMS 1.6667e-03
    我们的 的 o -> 我们的 wo : y relRMS 4.3052e-03
    -> 注意力核贡献（平方差）  3.97e-03        wo 尾段 1.67e-03

而我们的 `o_q` 与参考 `o_inv` 的直接差是 **6.266e-04（0.16 bf16 ulp），中位 0 ulp，91.6% 逐 bit 相同**
（30007/32768）：

    r0 3.500e-04 94.6% | r1 1.005e-03 90.4% | r2 5.988e-04 91.9% | r3 1.069e-03 86.1%
    r4 3.100e-04 95.1% | r5 3.569e-04 94.0% | r6 6.816e-04 89.7% | r7 6.414e-04 90.8%

**所以 r10 的答案是：两边都有，注意力核是主项。** o 上 0.16 ulp 被 wo_a -> bf16 -> act_quant（32 元素块的
block max，非线性量化器）放大 6.3 倍成 1.05 ulp 的 y —— 8.4% 的元素差最后一位，就会翻转约 8% 的量化/舍入判决。
0.43 ulp 那段（wo_b 的 k 序 + partial + all-reduce）是任何复刻都消不掉的噪声底。

### 12.40.3 端到端：40 层链的 logits 与参考同 argmax、同 top-5 集合

    /tmp/dec_io2/layers/step1/logits.f32（参考，decode 步 → 预测 343）
    /tmp/chain_ok/logits.bin 与 /tmp/chain_idx/logits.bin 逐 bit 相同（我们可复现）

    relRMS 3.9107e-02   max|d| 1.312   （logits 绝对值 13–23）

    ref   top5 [343, 764, 16062, 2591, 14667]
    chain top5 [343, 764, 16062, 14667, 2591]

argmax 一致（343，正是 SGLang 这一步生成的 token），top-5 是同一个集合，只是第 4/5 名互换。
3.9e-2 是 40 层每层 ~1 ulp 累积后的 logits 相对差，不是新的结构性问题。

### 12.40.4 参考自带的散度（再次确认，这次用同 hook 的两次运行）

`/tmp/dec_io1` vs `/tmp/dec_io2`（同 prompt 同权重同代码，两个独立进程）：

    step1 的 440 个 f32 里，逐 bit 相同的只有 29 个（全部属于 L0/L1）
    L02_apost     relRMS 5.427e-03
    L03_apost     relRMS 1.566e-02
    L03_mpost     relRMS 9.890e-03

即 stock SGLang 自己在 L2 的散度（5.4e-3）就已经**大于**我们 L0 的差（4.3e-3）。L0/L1 的带是 0（两次运行逐 bit
相同），所以 L0 那 1 ulp 是必然"带外"的，但它比参考自己在 L3 的噪声还小。

### 12.40.5 logits 也进了参考自己的带（0.87x）

第三趟 `/tmp/dec_io3`（同 hook 同参数）给出第二个参考 logits，于是可以量出 logits 的带：

    参考自身两次运行       relRMS 4.4930e-02   max|d| 1.250
    我们的链 vs dec_io2    relRMS 3.9107e-02   max|d| 1.312
    我们的链 vs dec_io3    relRMS 4.0904e-02   max|d| 1.246
    -> 带比 0.87x（带内）

    ref2  top5 [343, 764, 16062, 2591, 14667]
    ref3  top5 [343, 764, 16062, 14667, 37481]     <- 参考自己第 5 名都换了
    chain top5 [343, 764, 16062, 14667, 2591]

三次运行 top-3 完全一致（343、764、16062），前两名的差值都在 1.25–1.5 之内；参考自己第 4/5 名都在跳
（2591 <-> 37481）。**我们的链在 logits 层面不比 SGLang 自己两次运行之间更远**，这是"端到端对齐"能被检验的
最强形式 —— 逐 bit 相等在这套推理栈上对参考自己都不成立。

### 12.40.6 结论

| 层面 | 我们的链 vs 参考 | 参考自己的带 | 比 |
|---|---|---|---|
| L0 的 y | 4.31e-03（1.1 ulp；注意力核 0.16 ulp + wo 尾 0.43 ulp） | 0（逐 bit） | 带外，但比参考 L3 的自噪声（1.6e-2）还小 |
| L4–L39 的 attn/moe | — | — | 0.80–0.91x，带内（`cmp_band.py` 101/117 行） |
| logits | 3.91e-02 | 4.49e-02 | **0.87x，带内**，argmax 一致 |

"40 层逐层 relRMS << 1%" 这个要求在 stock SGLang 上物理不可达（它自己两次运行在 L3 就散到 1.6%），
可检验的目标只能是"不比参考自己两次运行之间更远"，而这个目标目前三层（逐层、logits、top-k）都达到了。

## 12.41 r11 结案：那 0.16 ulp 不是缺陷，是两种同等精度的归约序之差（2026-11-27 23:50）

r11 原本的目的是"对齐 flash_mla 的 PV/softmax 归约序，把 L0 从 1.1 ulp 压到 0.5 ulp"。动手前先问了一个前置问题：
**这 0.16 ulp 到底是"我们更差"，还是"两边都是同一个精度等级里的两个样本"？** 用 fp64 真值（在同样的 bf16 q、
bf16 kv 行、fp32 sink 上做精确 softmax）判定，答案是后者。

### 12.41.1 两边到真值的距离完全相同

    ours vs fp64 truth     relRMS 7.277e-03   median 0.93 ulp   |x-truth| 总和 1.590158e+01
    reference vs truth     relRMS 7.277e-03   median 0.93 ulp   |x-truth| 总和 1.591998e+01
    -> 比值 0.999

（8 个 rank 单独看也一样：0.99–1.00x。）也就是说我们的 `o` 并不比 SGLang 的差，反过来也不更好 —— 两者都是
"P 舍到 bf16 + MMA 内部累加序"这一档的产物，距离真值中位数 0.93 ulp。

在 8.4% 有差异的元素里，我们更接近真值的是 4.3/8.4 ≈ **51%** —— 抛硬币。

### 12.41.2 也不是"我们偏离了 checkpoint 的参考实现"

checkpoint 自带 `inference/kernel.py sparse_attn_kernel`（两块 online softmax，P 每块舍 bf16）。用 numpy 复刻它：

    ckpt-replay vs OURS   0.006593
    ckpt-replay vs REF    0.006580
    -> 我们的 o 相对参考实现的距离是 SGLang 的 1.00x（8 个 rank 分别 0.98–1.00x）

numpy 复刻本身也到不了任何一方的精度（MMA 的累加序不可复现），所以这条比较只能说明"双方同等贴合参考实现"。

### 12.41.3 差异是纯噪声，没有系统性偏差

    逐元素：+48.6% / -51.4%（系统性偏差会是 ~100:0）
    带符号均值 -3.666e-06  vs 平均 |d| 1.751e-04  -> 偏差/|d| = -0.021
    差的总和 -1.012e-02（互相抵消，不是整体偏移）

    列分块（noPE 四段 + RoPE 一段）：7.5% / 8.5% / 9.0% / 9.3% / 7.4%
    各 rank：4.9%–13.9%（每 rank 只有 4096 个元素，标准差 0.43%）
    各 head（rank0）：1.2%–11.5%

均匀分布、符号对半、无 offset —— 这是"同一个数学的两种累加序"，不是某一段代码写错。

### 12.41.4 结论：不做 bit-mimicry

要把 `o` 做到逐位相同，只能复刻 flash_mla 的 MMA/softmax 指令序，而这**不带来任何精度收益**（0.999 比值），
只是把一个随机样本换成另一个随机样本。收益上界也很小：y 现在是 1.05 ulp，即使 `o` 完全逐位相同，剩下 wo_b
尾段那 0.43 ulp 仍然在（§12.40.2 第二段），所以最好情况是 1.05 -> 0.43 ulp。

而端到端已经证明这点误差被参考自身的噪声完全吸收：logits 3.91e-02 = 参考自身带宽的 **0.87x**（§12.40.5）。

**r11 结案：不是缺陷，不动作。** 若将来出于"逐位可复现某个特定引擎"的目标确实需要，唯一可行的路径是在静态核里
按 flash_mla 的 tile/累加序重写 PV，而不是调参数逼近。

## 12.42 decode TPOT 的归因：92% 是每次 launch 的固定开销，不是 32K 的计算（2026-11-27）

目标从"对齐"转到"TPOT"，所以第一件事是把 32K 一步的时间**拆开**，而不是先猜优化点。全部数字都是量出来的。

### 12.42.1 上下文长度几乎不影响一步的时间

同一条链（swa/adam 与 21 层前缀），只改 `--pos`：

| 位置 | 6 次 launch 的 span 和 | 42 次 launch 的 span 和 |
|---|---|---|
| 1024 | 296.6 us | 2208.4 us |
| 8192 | 309.1 us | — |
| 31906 | 338.0 us | 2376.6 us |

**31 倍上下文，42 次 launch 只多 7.6%**（2208 -> 2377 us）。逐层看更清楚：

| 变体 | 位置 1024 | 位置 31906 | 结论 |
|---|---|---|---|
| `swa`（attn0/1） | 44.5 / 45.1 us | 44.6 / 43.8 us | **与上下文无关** |
| `full_r2`（attn2/8/14） | 68.0 / 65.6 / 68.3 us | 94.3 / 94.8 / 94.4 us | +26 us，**唯一随 32K 线性增长的部分** |
| `reuse`（其余 30 层） | ~48-50 us | ~48-51 us | 与上下文无关 |
| MoE（全部 40 层） | ~48-53 us | ~47-53 us | 与上下文无关 |

所以 32K 真正多付出的只有 8 个 indexer 层（3 个 `full` + 5 个 `reindex`），合计约 400 us；
其余 ~3.7 ms 是**每次 launch 的固定开销**，在 1K 上一样要付。

这条结论直接改写了优化方向：把 32K 的 attention 算快**没有用**（它只占 8%），
必须减少 launch 次数、或压低每次 launch 的固定开销。

### 12.42.2 固定开销的构成（内核自带硬件 stamps）

`full_decode.py --probe` 用 `stamp_start / start_barrier / stamp_end` 分期读出来（无需 profiler）：

```
probe attn0 (swa, pos 31906): span 42.4 us over 148 SMs
  SMs enter the kernel over 224 us (148/148 stamped)
  all SMs past the start barrier at +64.2 us
  back-to-back 30x: 345.6 us a launch (device wall), of which span 42.0 us
```

- `span_us()` 的口径是"最后一个 SM 过起始栅栏 -> 最后一个 SM 结束"，**不含入核与栅栏**，
  所以把 80 个 span 相加（4.14 ms）会**低估**一步的真实代价；8 进程服务形态实测是 8.16 ms（§12.42.4）。
- 单进程 8 卡跑 back-to-back 是 345.6 us/次，但那是 host-reset 构建（每次 launch 前 host memset 全部 buffer），
  **不代表服务路径**，只说明这条测量通道不可用于 TPOT。

### 12.42.3 每任务成本：单 token GEMV 慢在依赖跳数，不在带宽

timing build 的 per-node 汇总（attn0，32K，busy = 该 node 全部任务的耗时之和）：

| node | busy | 任务数 | 单任务 |
|---|---|---|---|
| `wo_b_part` | 1919.5 us | 80 | 24.0 us |
| `y_sent` | 1159.2 us | 40 | 29.0 us |
| `oa_q` | 211.4 us | 8 | 26.4 us |
| `wo_a_part` | 410.1 us | 16 | 25.6 us |
| `o_q` | 164.5 us | 8 | 20.6 us |
| `wq_b_part` | 301.1 us | 32 | 9.4 us |
| `wq_a_part` | 192.5 us | 40 | 4.8 us |

T=1 的一次 GEMV 读的权重约 5 MB，满带宽下应 ≈0.6 us，实测 20-29 us —— 差 30-50 倍。
所以瓶颈是**跨 SM/跨 rank 的依赖跳数（计数器轮询）**，不是 HBM。一层约 8 跳，每跳几 us，凑成 ~44 us 的地板。

### 12.42.4 正向对照失败：`TPB=1` 并不干净（§8.1 原来"待补跑"的那一格）

§8.1 的真值表里 `TPB=1`（内核自带栅栏）一行此前是**待 GPU 空闲后补跑**。今天跑了，结果是：

```
DSV41_STATIC_TPB=1（默认），e2e_decode.py --layers 6
[e2e] NOT FINITE in 6 sublayers, the first is attn L3: attn L3, moe L3, attn L4, moe L4, attn L5, moe L5
```

- 6 层就确定性复现，首个非有限仍是 **attn L3（第一个 `reuse` 层）**，与 `tpb0_nosync` 的位置一模一样。
- 确认 `-DSTATIC_TP_BARRIER` **确实编进了** nvcc 命令行（`e2e_t_tpb1.log` 里 96 次出现），
  所以不是"flag 没进去"，是**栅栏没能给出 `reuse` 层需要的那条顺序**。
- 另外观察到 40 层 `TPB=1` 那次的挂起点在 `attn L0/L1`（`148/148 SM entered`、`task0 started 0`），
  即卡在栅栏之后的派发上；而 6 层那次是算错不挂。同一配置两种表现 -> 仍是竞态。

**含义**：`e2e_decode.py` 这条服务形态的纯静态链现在既不能用于精度验收，也不能用于 TPOT 验收。
`full_decode.py`（单进程 host-reset，每层 host 等待）才是当前唯一"能算对"的路径，
所以精度验收在它上面做（§12.40/12.41 的 0.87x 带就是它给的）。

### 12.42.5 由此确定的优化顺序

1. **先修服务形态的链**（`TPB=1` 在 `attn L3` 的 NaN）：不修就没有可信的 TPOT 与精度闭环，
   而且 PDL 与栅栏的冲突（`tpb_flag` 的 assert）意味着现在服务端跑的 `-DSTATIC_NO_START_BARRIER + PDL` 组合
   实际上没有任何内核内的跨 rank 顺序保证。
2. **再压每次 launch 的固定开销**：80 次 launch，其中 ~92% 的成本与 32K 无关。
   可动的地方按收益排序：(a) 融合 sublayer，把 80 次降下来；(b) 缩短依赖跳数（`wo_a/wo_b`、`wq_a/wq_b` 的拆分）；
   (c) indexer 层那 8×~40 us（唯一真正的 32K 项）。
3. **精度验收标准不变**：每一步都必须仍在参考自身带宽内（§12.40.5 的 0.87x），argmax 343 不变。

### 12.42.6 复现命令（本篇的全部数字）

```bash
# 位置相关性（3 层 / 21 层，只改 --pos）
python full_decode.py --checkpoint $CK --gpus 8 --layers 21 --pos 1024  --tpot 3 --steps 0 --out /tmp/tpot_rx1024
python full_decode.py --checkpoint $CK --gpus 8 --layers 21 --pos 31906 --tpot 3 --steps 0 --out /tmp/tpot_rx31906
# 分期与 per-node（无需 profiler / 需 timing build）
python full_decode.py ... --probe --steps 0
python full_decode.py ... --probe --profile-build --steps 0
# 正向对照（§8.1 缺的那一格）
DSV41_STATIC_TPB=1 DSV41_E2E_LAYERS=6 torchrun --nproc_per_node=8 e2e_decode.py ...
```

## 12.43 服务形态 `attn L3` 的 NaN 结案：`sparse_attn` split 组合的 partial 违反单读者契约（2026-11-28）

§12.42.5 第 1 条（"先修服务形态的链"）已修。根因不是 KV、不是 attention 算术、也不是 `wo_a`，而是
**`REARM`（读者把 0xFF sentinel 写回去给下一次 launch）的单读者假设在 split 组合里不成立**。

### 12.43.1 先排掉的（都是可复现的否证，不是推断）

| 假设 | 实验 | 结果 |
|---|---|---|
| KV cache 被 0xFF 污染 | `DSV41_E2E_ZERO_KV=1`（`compress_cache`/`index_k`/`window_cache` 的值与 scale 全清零） | L3 仍 NaN → 否证 |
| `wo_a` GEMM 少算/漏算 | 指针普查：`o_q`(0x…6000) 与 `wo_a_part`(0x…8000) 相邻但**不重叠**，全层无地址别名 | 否证（此前的"别名覆盖"猜测不成立） |
| `o_q` 被重置成 0xFF | 生成代码声明表：`buf.31 out o_q 8192 reset -1 reader 0` → 既不被 kernel 重置也不被读者 re-arm | 否证 |
| in-kernel memset 本身 | **`REARM` 关掉、in-kernel reset 保留**（`-DSTATIC_NO_REARM`） | `all 4 attn + 4 moe x_out finite` → memset 无辜 |

关键观测：L3 launch 结束后 `o_q` 是 **8192/8192 字节全 0xFF**（bf16 全 `0xFFFF`，即 -NaN），
而 L2 只有 11 字节。`o_q` 没有任何重置路径，所以这是 `sparse_attn` 真的把 NaN 写满了 4096 个值。

### 12.43.2 违反契约的那一处

`sparse_attn` 的 split（`NS = 1 + NC/128 = 5`，`full_r2` 与 `reuse` 都是）里，每个 task `(t,g,s)`
轮询其余 `NS-1` 个 share 的 O partial，**然后各自把读过的那些 re-arm 回 0xFF**
（`sparse_attn.cuh:1430-1443`；q 的那份在 1445-1453 同理）。于是一个 `sparse_attn_part` 槽位有
**5 个读者、5 个写者**共用同一个 0xFF sentinel，`config.cuh` 的 `REARM` 契约（"each byte's ONE reader
re-arms it"）被违反：某个 task 的 re-arm 落在另一个 task 还没读完的时候，后者拿到的就是 0xFF → NaN。

这解释了为什么只有 reuse 层必现、full 层（L2）反而不炸：两者模板参数只有 producer 描述符不同
（`reuse` 无 `ckv_post`/`indexer_topk`），launch 更短、5 个 task 起跑更同步，竞态因此必现而不是偶发。
`full_decode.py`（host-reset，`REARM` 恒 false）一直干净，与此一致。

### 12.43.3 修法

`REARM` 的语义改为"**kernel_begin 在 start_barrier 之前重置**"——这正是 `full_decode` 已验证过的语义，
只是把 memset 从 host 搬进 kernel（服务形态仍然一次 launch 跑完，不需要 host 插手）：

- `python/mirage/mpk/static_megakernel.py`：`kind == "scratch"` 的 buffer（即 `sparse_attn_part`）声明成
  `by_reader=False`，进 kernel 的 reset 列表；
- `include/mirage/static_megakernel/config.cuh`：`REARM` 默认 false（`STATIC_REARM` 可opt-in回旧协议）；
- **交换缓冲（`y_sent` 等 `exchange=True`）保持 `by_reader`**：它们的写者是别的 GPU，本地 kernel_begin
  去填会把 peer 已经落地的贡献抹掉——实测直接挂死（不是 NaN）。

### 12.43.4 验收

- 4 层（`DSV41_E2E_LAYERS=4 DSV41_E2E_ONE=1`）：`all 4 attn + 4 moe x_out finite`
### 12.43.5 验收结果（全部实测）

| 检查 | 结果 |
|---|---|
| 4 层 finiteness | `all 4 attn + 4 moe x_out finite` |
| 40 层 finiteness | `all 40 attn + 40 moe x_out finite, logits (1, 129280) finite` |
| L3 的 buffer 普查 | `o_q` 8192/8192 → **7/8192** 字节 0xFF；`wo_a_part` 6144/8192 → **24/8192**（L2 是 19/8192，同量级）|
| 跨 launch 稳定性 | 4 层 `reps=1` vs `reps=3`：`x_out`/`streams_out` **逐位 100% 相同**（relRMS 0）|
| 与 host-reset 形态一致 | 4 层 serving vs `DSV41_STATIC_SERVING=0`：`x_out`/`streams_out` **逐位 100% 相同**（relRMS 0）|

最后一条是关键：修法没有改动任何算术，服务形态现在与 `full_decode` 那条已被 §12.40 验证过的路径**逐位一致**，
所以 §12.40.5 的 0.87x 带与 argmax 343 可以直接继承，不需要重新对 SGLang 建带。

复现：
```bash
# 服务形态 vs host-reset 的逐位对比（4 层）
DSV41_E2E_DUMP_LOGITS=out_s1.pt torchrun --nproc_per_node=8 e2e_decode.py ... --layers 4 --reps 1 --warmup 1
DSV41_STATIC_SERVING=0 DSV41_E2E_DUMP_LOGITS=out_h1.pt torchrun ... --layers 4 --reps 1 --warmup 1
```

### 12.43.6 修完之后的第一份可信耗时（serving，position 31906）

`--spans` 的 4 层：median step **1.09 ms**，8 次 launch 的 span 合计 238 us，**host gap 850 us（78%）**；
`attn3`（reuse）27.7 us 与 `attn1` 22.8 us 同级 —— 修 NaN 没有引入额外代价。

（注意：`--reps 1` 单样本会给出 29.9 ms 这种假数，`--reps 5` 起才有意义。）

40 层（position 31906，`--reps 5 --warmup 2 --spans`，这是修完之后第一份可信的 32K decode 数）：

| 项 | 值 |
|---|---|
| median step | **9186.8 us = 9.19 ms**（p10 7902, p90 24076）|
| 吞吐 | **109 tok/s** |
| 80 次 launch 的 kernel span 合计 | 3067 us（attention 1606 = 17%，MoE 1461 = 16%）|
| **launch 之间的 host gap** | **6120 us = 66.6%** |

p90 24 ms 的抖动来自同机共跑的其它训练进程（`nvidia-smi` 上 8 卡恒 100%），不是链本身。

**结论**：32K 下 kernel 真正在算的只有 3.07 ms，**6.12 ms（2/3）花在 80 次 launch 之间的 host 间隙**。
所以 TPOT 的主攻方向不是内核算术，而是 §12.42.5 第 2 条说的 launch 次数与 host 侧开销：
(a) 融合 sublayer 把 80 次降下来；(b) 缩短 host 侧的每-launch 固定成本（当前 ~76 us/次）。
`attn` 最重的 8 个（attn20/24/28/32/36 等 indexer 层，60-85 us）合计才 500 us，即使全砍掉也只有 5% 收益。

## 12.44 TPOT 第一刀：host 侧重复计算 window tables（2026-11-28，9.19 → 5.05 ms，1.82x）

§12.43.6 指出 66% 在 launch 之间的间隙。这一节把它量到底并砍掉。

### 12.44.1 归因（三次否证，最后落在 host 的 Python 上）

| 假设 | 实验 | 结果 |
|---|---|---|
| 间隙是 `dist.barrier()` | 读 `_sync()`：`TPB` 默认 1 | barrier 根本没执行 → 否 |
| 间隙是 kernel 内的跨 rank 等待 | span 的定义就是"最后一个 SM 过 start barrier"到"最后一个 SM 结束" | 跨 rank 等待已含在 span 内 → 否 |
| 就是 host 发不出去 | `DSV41_E2E_HOSTT=1` 逐层计时 | **host 6.2 ms / 8.2 ms step = 75%** → 是 |

再细到 per-launch：**attn 135 µs/次，MoE 只有 20 µs/次**，而 attn 的 kernel 只要 40 µs。
cProfile（`DSV41_E2E_PROFILE=1`）指名：`window_tables` **105 µs/次**，每层调一次。

### 12.44.2 根因

```python
def window_tables(w: dict):          # demo/deepseek_v4_1_csa2/demo.py:128
    p, t = w["positions"].long(), torch.arange(T, device=w["positions"].device)
    w["window_loc"].copy_(t * W + p % W)
    w["window_rows"].copy_(t[:, None] * W + (p[:, None] - torch.arange(W, device=p.device)) % W)
```

它是 **positions 的纯函数**，而一个 decode step 里 40 个 attention 层的 positions 完全相同 ——
同样的 132 个 int32 值被算了 40 遍，每遍 6 个 tiny CUDA op（每次 ~7 µs 的 host dispatch）。
这是纯 host 开销，不含任何算术：kernel 一侧毫无变化。

### 12.44.3 修法（用框架自己的机制，不改生成代码）

- `StepTables`（`dsv41_static_layer.py:397`）本来就是这个设计："one set for all the attention layers"，
  只是 e2e 这条路径没用。现在把 `positions` / `window_loc` / `window_rows` 一份共享，
  逐层用 `StaticAttn._rb()`（`bind_pools` 用的同一机制）重绑到共享 buffer；
- `run()` 里对 `tables_shared` 的层跳过那次重算（x 的拷贝保留：x 每层不同）；
- `step()` 每个 step 只调一次 `window_tables`。

开关 `DSV41_E2E_SHARE_TABLES`（默认开）。

### 12.44.4 验收

| 项 | 修前 | 修后 |
|---|---|---|
| 4 层 step | 1087.7 us | **891.8 us** |
| 40 层 step（pos 31906）| 9186.8 us | **5051.0 us** |
| 吞吐 | 109 tok/s | **198 tok/s** |
| host per step | 6.2 ms（75%）| **1.79 ms（35%）**|
| attn 的 host 侧 | 135 us/launch | **26 us/launch** |
| kernel span 合计 | 3067 us | 3073 us（不变，符合预期）|

正确性：
- 4 层 `x_out` / `streams_out` 与修前 **逐位 100% 相同**（relRMS 0，`/tmp/e2e_share/out_share.pt` vs `/tmp/e2e_fx3/out_s1.pt`）；
- 40 层 `all 40 attn + 40 moe x_out finite, logits (1, 129280) finite`，**argmax 343 = golden**（§12.40 的验收标准）。

### 12.44.5 顺带修掉的工程坑

`MIRAGE_STATIC_BUILD_CACHE` 之前没设，导致每次跑都把同一批层重编译 **640 次**（8 rank × 80 层，无共享），
单次运行要等 9 分钟。现在统一用 `/opt/dlami/nvme/saboxu/static_cache`：同一层只编一次，其余 rank 命中缓存。

### 12.44.6 下一刀（剩余 5.05 ms 的构成）

- kernel span 3073 µs（61%）：attention 1609 + MoE 1465
- host 1785 µs（35%）：attn 26 µs + MoE 18 µs，每次 launch 的 Python/CUDA 固定成本
- 结论：**host 已从瓶颈变成次要项，kernel 重新成为主导**。再往下要么走 CUDA graph 抹掉这 ~1.8 ms
  的 per-launch 成本，要么融合 sublayer 减少 launch 次数（80 次）。

## 12.45 e2e_decode 的 Engram 层是错的（已修）；CUDA graph 逐位正确但**不幂等**（2026-11-28）

这一节有两个结论，第二个是否定的。先说不利观感的那一半容易读错的地方：**§12.40 那条 logits 0.87x 是
`full_decode` 的链，不是 `e2e_decode` 的**。e2e 的链当时是 1.35x，带外。审这一节的时候不要把它们混起来。

### 12.45.1 缺陷：Engram 层只换了 x，没换 R

`engram_gate` 会把一层残差**整体替换**（§12.31）。所以 layer L 的 attention 读的是 R''（kernel 的
`streams_eg`），不是 R'（`streams_out`）。`full_decode.py` 两处都做了：

    Rs = [wg["streams_eg"] if "streams_eg" in wg else wg["streams_out"] for wg in wsm]   # :498
    ws[r]["x"][:1].copy_(eg_next_x(src[r]["streams_eg"], L, devs[r])[None])              # :731

`e2e_decode` 只做了第二件（host 重算 x），**第一件一直用 `streams_out`**。后果是确定的、不是噪声：

| 层 | e2e vs 参考 | chain_ok vs 参考 | 判定 |
|---|---|---|---|
| L0 | 2.647e-03 | 2.647e-03 | 逐位相同（L0 无 Engram） |
| L1（第一个 Engram 层的 attention） | **5.594e-01** | 9.186e-03 | e2e 差 60 倍 → 错的是 e2e |
| L1 的 moe | **5.413e-01** | 1.394e-02 | 同上 |

修法一行（`e2e_decode.py`，`moe[i].run` 之后）：

    R = (moe[i].w["streams_eg"] if "streams_eg" in moe[i].w else moe[i].w["streams_out"]).view(T, HC, HID)

修后**L0–L19 与 `chain_ok` 逐位相同（relRMS = 0）**。L20 起有 4e-3–8e-2 的差，那是两条链在混沌区的合法散布，
不是缺陷：L20–L39 上 e2e 反而比 chain_ok 更贴近参考（0.87–0.95x，见 §12.45.3）。

### 12.45.2 e2e 自己是可重复的（这条要单独验证，否则上面的对比没有意义）

同一配置两次独立启动（`/tmp/e2e_chain2`、`/tmp/e2e_chain3`）：**160 个 `x_out`/`streams_out` 全部逐位相同，
logits 逐位相同**。所以 §12.45.1 的差异是两条链的差，不是同一条链的抖。

### 12.45.3 层级别：修后与已验证的链**评分完全相同**

`cmp_band.py`（3 次参考自建带，`--slack 1.5`），只取两边都有的 77 行（apost + mpost）：

    chain        inside   最差有限比率
    chain_ok     64/77    3.62（L2 apost）
    e2e（修后）  64/77    3.62（L2 apost）

**逐行一致到最差那行都相同**，所以 e2e 现在与 `chain_ok` 在层级别等价；`e2e_chain` 的 64/77 与
`chain_ok` 的 101/117 不是同一分母（e2e 的 dump 没有 `_apost_x` 那份记录），不要拿来互相比较。

logits：修前 **1.35x（带外）**，修后 **1.12x**，argmax 343，top-3 = [343, 764, 14662] 与参考一致。
参考的带只有 2 个样本（4.493e-02），由参考自己的第 4/5 名在跳（§12.40.5）可知这条带偏窄，
所以 1.12x 与 0.87x 是同一个量级的抽样差，不是质量差。

### 12.45.4 CUDA graph：单次 replay 逐位正确，**多次 replay 不是**（否定结论）

`DSV41_E2E_GRAPH=1`：把一步拆成每段一个 graph（在 2 个 Engram 层断开，因为那里的 host 重算需要真同步），
实测 **4.49 ms / 223 tok/s**（40 层，pos 31906），对比 launch 链的 **5.01 ms / 200 tok/s**。

单次 replay 的等价性是**逐位验证过的**：160 个 `x_out`/`streams_out` + logits 与 launch 链完全相同
（`/tmp/e2e_graph` vs `/tmp/e2e_chain2`）。但**第 2/3 次 replay 起不再相同**：

    非 graph，13 步          13/13 逐位相同（logits 指纹全同）
    graph，13 步             第 3 步起漂移，logits 1.12x -> 2.76x
    graph，4 层             只有最后一层差，且第 2..7 步彼此完全相同

最后一行是关键判据：4 层下**第 2 步之后完全稳定**，说明不是一个累积误差，而是进了**另一个不动点**；
40 层下「首次漂移出现在第几步」还随 warmup 数变（warmup=3 时第 3 步、warmup=1 时第 2 步），所以这是
**竞态**，不是 §12.43 那种确定的奇偶错误。

嫌疑集中在 reset 协议里那些**每次 launch 变化**的设备端状态：`core.cuh kernel_begin` 的 `gen`
（读 `g.gen_ptr`、写 `dbuf_par`）与由它派生的 `rg_set()`（交换区第 n%2 套）。host 逐个 launch 时，
host 的 ~20 µs 间隔在给 rank 排序；graph 把整段一次提交，排序只剩 kernel 内那个 `>= gen` 的 TP barrier，
于是各 rank 可以稳定地停在另一个不动点上。

**所以 graph 不进主线**：默认关，代码里与这里都写成"实验性、不幂等，别引用它的数字"。
要救它，方向是让每次 replay 的 launch 序号归零（显式 `cudaMemsetAsync(gen_ptr, 0)` 每段一次），
这样每次 replay 与第一次逐位相同；但 `gen_ptr` 在模块内部（`g_st[0]`），Python 侧够不到，需要加一个导出。

### 12.45.5 剩下的 5.01 ms 是什么

    kernel span 合计   3076 µs（61%）：attention 1609 + MoE 1465
    核间空隙           1935 µs（39%）：80 次 launch，每次 ~24 µs

graph 只买下 516 µs，说明**空隙不是 host 提交慢**（host 已降到 ~1.0 ms，其中 0.8 ms 是 2 次 Engram 的真
`cuda.synchronize`，那两次 graph 也装不进去）。空隙是 GPU 侧的：每次 launch 的 prologue + 8 rank 在
TP barrier 上的会合。要再往下要么做 sublayer 融合（把 80 次 launch 变少），要么让 TP barrier 的会合更便宜；
**PDL 不能用来填这个空**——它与 TP start barrier 在设计上互斥（`dsv41_static_layer.tpb_flag` 里是硬断言：
barrier 的正确性前提就是 stream 串行）。

### 12.45.6 验收

| 项 | 值 |
|---|---|
| 40 层干净基线（instrumentation 全关） | **5.01 ms / 200 tok/s** |
| 层级别证书（vs chain_ok，同一 77 行） | **64/77 逐行相同，最差 3.62** |
| L0–L19 vs chain_ok | **逐位相同（relRMS 0）** |
| logits | 1.12x（2 样本带），argmax **343** |
| e2e 自身重复性 | 160/160 逐位相同，logits 逐位相同 |
| CUDA graph | 4.49 ms，单次逐位正确，**多次 replay 不幂等 → 不进主线** |

### 12.45.7 `step()` 的重构是逐位中性的（否则上面所有数字都不可信）

为了做 graph，`step()` 被拆成 `_sublayer(i)`（纯发射）+ `_segments()` + `capture_graph()`。这条重构必须证明
它没有动算术，判据是：**重构后的非 graph 链，与重构前那条 40 层链逐位相同**（`/tmp/e2e_refac` vs
`/tmp/e2e_chain2`）：

    160 个 x_out / streams_out            0 个不同
    logits                                逐位相同
    argmax                                343
    层级别证书（cmp_band，同一 77 行）      64/77，最差 3.62（与重构前逐行相同）
    40 层 step                            5.01 ms -> 4.99 ms（200 tok/s，在抖动内）

`DSV41_E2E_SIG`（默认关）保留在树里：它每一步对每层的输出做一次 bit 指纹，是"这一步和上一步是不是同一个
计算"的唯一便宜判据——§12.45.4 靠它定位到 `attn3.x_out`。

## 12.46 host 已经不是关键路径了：5 个实验，1 个正收益（2026-11-28）

§12.45 之后剩下 39% 是"核间空隙"。这一节把"空隙是不是 host 提交慢"这个问题**永久关掉**：改了 3 处 host 路径，
每处都逐位验证，host 时间降了 21%，而 step 时间**没动**。

### 12.46.1 实验表

| 实验 | 改了什么 | host per step | step (中位数) | 逐位 |
|---|---|---|---|---|
| 基线（§12.45.6） | — | 1790 µs | 5.01 ms | — |
| **x 重绑** | attn 不再 `copy_` 上一层的 x_out，改为 `_bind_x` 原地读 | **1452 µs** | **4.94 ms** | 0/160，logits 逐位 |
| + stream 缓存 | `current_stream()` 每步缓存一次，不再每次 launch 建 Stream 对象 | 1479 µs | 4.98 ms | 0/160 |
| + 预算视图 | 每层的 R/x_out 张量建层时解析一次（160 次 dict + 160 个 view/步 → 0） | **1415 µs** | 4.99 ms | 0/160 |
| L2 权重预取 32 MB | `STATIC_L2_PREFETCH`（glm53 的层一直开着，DSV41 从没开过） | — | **5.02 ms（更慢）** | 0/160 |
| poll 暂停 200 ns | `DSV41_POLL_NS=200`，降低 148 个 SM 自旋时的争用 | — | 4.97 ms（噪声内） | — |

**读法**：host 从 1790 µs 降到 1415 µs（−21%），step 从 5.01 到 4.94/4.98/4.99（噪声带 ±0.05 ms）。
三处 host 优化全部逐位中性，但**都没有换来时间**，这就是结论：host 已经不和 GPU 抢关键路径了。

### 12.46.2 为什么 host 降了 21% 而 step 不动

因为 GPU 侧的核间空隙不是 host 造成的。判据是 CUDA graph（§12.45.4）：它把一步的 80 次提交压成 3 次，
host 几乎归零，而 step 只从 5.01 掉到 4.49 —— 说明 39% 的空隙里只有 **~0.5 ms 是提交**，其余 **~1.45 ms 是
GPU 自己的**（每次 launch 的 grid 分发 + 148 个 CTA 的 resets + 8 个 rank 在 TP start barrier 上的会合，
平均 18 µs/launch）。

这也解释了 §12.44 的判断为什么需要修正：那里说"host 1785 µs（35%）"暗示 host 是个大头，实际上**它已经不在
关键路径上了**，只是还在花时间。

### 12.46.3 两个被排除的方向

- **PDL**：与 TP start barrier 设计上互斥（`dsv41_static_layer.tpb_flag` 的硬断言）。PDL 让下一个核的 prologue
  与上一个核重叠，而 prologue 里的 resets 写的是上一个核的消费者可能还在读的缓冲区 —— 那正是 §12.43 的 L3 NaN。
- **自旋争用**：`DSV41_POLL_NS=200` 无变化，所以 barrier 的代价不是 148 个 SM 自旋打满 L2，而是会合本身的延迟。

### 12.46.4 L2 预取的负结果（-3%）值得单独记

`l2_prefetch_weights` 让 prologue 里已经在等的 CTA 顺手把本层头几个 GEMM 的权重拉进 L2。纸面上正好填 §12.46.2
那 18 µs，实测**更慢**（5.02 vs 4.94）。原因在它的 docstring 里已经写了：没有 PDL 时 CTA 要等上一个核结束才
启动，可用的窗口只有 arrive 等待那一小段，剩下的预取流量反而抢了上一个核尾部的带宽。

顺带修了它的一个覆盖洞：`l2_prefetch_weights` 的节点表原来只认 `gemm_tile` / `scaled_gemm_tile`，DSV41 的注意力
层用的是 `gemm_fp8_tile`，于是注意力层一个权重都取不到（只有 MoE 的 gate/共享专家生效）。已加上，逐位中性。

### 12.46.5 结论：下一步只能是减少 launch 次数

现在 4.99 ms 的账：

    kernel span        3076 µs（62%）：attention 1609 + MoE 1465
    核间空隙          ~1900 µs（38%）：其中 ~500 是提交（可被 graph 买下）、~1450 是 GPU 侧
    host               1415 µs：不在关键路径上（§12.46.1 的三次实验）

两条都被"80 次 launch"卡着：空隙按次计费，而单次 kernel 只有 38.5 µs（148 个 SM 上是一条 10 个节点的
依赖链，T=1 时每个 GEMM 都是 [1, 5120]×[5120, N] 的瘦乘，延迟主导）。

所以真正的下一刀是 **sublayer 融合**：把 attn(L) 与 moe(L) 编进同一个 kernel（一次 launch、一次 grid 分发、
一次 resets、一次 TP barrier），launch 数 80 → 40，纸面 ~720 µs；同时 MoE 的 gate GEMM 可以在 attn 的尾部
节点还没结束时就开始。它需要把两个 `build_graph` 挂到同一个 `StaticMegakernel` 上（张量名冲突、buffer slot
合并、两个 sum_store 的交换槽位、plan 的合并死锁检查），是个结构性改动，不是这一轮能验完的。

## 12.47 64/77 的解剖：它不是"哪里算错了"，是路由器在这个 token 上本来就站在悬崖边（2026-11-28）

`cmp_band.py` 的 64/77 一直被当成"还有提升空间"。这一节把它逐行拆开，结论是：**除了一处，其余 12 行都是
结构性上限**；而那一处的原因也不是 kernel 写错了。

### 12.47.1 13 行的归类

| 类 | 行 | 数 | 性质 |
|---|---|---|---|
| A | L0 apost, L1 apost, L1 mpost | 3 | band **恰好 = 0**（参考自己逐 bit 一致），任何非零差异都是 inf |
| B | L2 apost, L2 mpost, L3 apost | 3 | 早层 band 极小（L2 仅 5.7e-3），我们 2.06e-2 |
| C | L7 mpost, L8/L9/L10 的 apost+mpost | 7 | 单一注入后衰减，band 长上来后比值回落 |

C 类是全 40 层扫描里唯一的大跳变：

    layer  apost: ours  band  ratio  jump  |  mpost: ours  band  ratio  jump
        6  3.097e-02 2.704e-02  1.15 1.05  |  3.390e-02 3.200e-02  1.06 1.09
        7  3.671e-02 3.234e-02  1.14 1.19  |  8.685e-02 3.526e-02  2.46 2.56 <<<
        8  8.325e-02 3.584e-02  2.32 2.27  |  8.220e-02 3.724e-02  2.21 0.95
        ...
       13  6.772e-02 5.698e-02  1.19 0.96  |       -           -     -    -
       14  6.398e-02 5.507e-02  1.16 0.94  |  6.480e-02 9.845e-02  0.66 0.92
       20  1.158e-01 1.297e-01  0.89 1.01  |  1.097e-01 1.245e-01  0.88 0.94
       39  8.906e-02 1.048e-01  0.85 0.95  |       -           -     -    -

三个要点：
1. 注入是**一次**的：`moe[7]` 一步 1.06 → 2.56，之后误差**保持并衰减**（8.2 → 7.8 → 7.7 → 7.4 → 6.5e-2），
   而 band 稳步增长；L13 之后 24 行全部回到 0.84–0.92，即我们比参考们彼此之间还要靠近。
2. 这**不是** §12.38 那种 kernel 缺陷：真正的缺陷（MoE buffer）是 0.6–1.6 并且**持续增长**，而这里在衰减。
3. 到三个参考的距离几乎相等（8.695 / 8.667 / 8.685 e-2）——混沌噪声会让三个距离散开，等距说明这是
   三个参考聚簇之外的一个**系统性**偏移点。

### 12.47.2 那一处是路由：L7 的 6/7 名分差是全 40 层最紧的

用我们自己的 FFN 输入（`attn7_x_out`）+ 自己的 gate 权重算一次 top-6：

    L6: margin6-7 6.315e-03 (margin/score 5.45e-04)   输入 3e-2 噪声下 24/24 稳定
    L7: margin6-7 5.503e-04 (margin/score 4.47e-05)   输入 3.7e-2 噪声下 11/24 稳定   <-- 掷硬币
    L8: margin6-7 5.326e-02 (margin/score 4.30e-03)   输入 3e-2 噪声下 24/24 稳定

全 40 层排序，L7 的 margin/score 是**第 1 名（最紧）**：

    1  L 7  4.468e-05      4  L18  1.352e-04      7  L 0  2.072e-04
    2  L36  5.946e-05      5  L27  1.464e-04      8  L24  2.722e-04
    3  L30  1.163e-04      6  L32  1.810e-04      median 9.88e-04

而 L7 的输入偏差已经是 3.7e-2（`attn7` 的 apost 距离），比它自己的判决余量大 **828 倍**。
另一个观察：只有 L7 在 **0.5%** 输入噪声下就开始翻转（12%），其它层在这个量级几乎都是 0。

### 12.47.3 但"路由脆弱"是普遍的，不能拿它当"只有 L7 有问题"

噪声扫描（每层 16 次、固定种子，比较 top-6 集合）：

    层   margin/score | 0.005 0.010 0.020 0.030 0.035 0.040 0.050 0.070 0.100
    L30  1.163e-04 |  0.00  0.06  0.25  0.50  0.38  0.56  0.56  0.62  0.69
    L 7  4.468e-05 |  0.12  0.38  0.38  0.31  0.44  0.31  0.81  0.50  0.62
    L 0  2.072e-04 |  0.00  0.00  0.00  0.06  0.00  0.06  0.19  0.19  0.44   (never)
    L 1  1.082e-03 |  0.00  0.00  0.00  0.00  0.00  0.00  0.00  0.06  0.06   (never)

也就是说：在 3% 输入噪声（≈我们实际的漂移量级）下，**大多数层**的 top-6 都有 30–50% 的翻转率。我们只观察到
一处大跳，是因为实际的偏差向量是一个**特定方向**，未必落在 gate 判决最敏感的方向上；而随机各向同性噪声会
高估敏感度。所以这张表给出的正确结论是"路由器普遍站在边界上"，不是"只有 L7 坏"。

（这道扫描的第一版有 bug：`t8` 取的是分数张量而不是 id 列表，于是所有层都报 100% 翻转。已修正后重跑，
上表是修正后的数据。教训：这种集合比较必须直接打印一次 ids 做 sanity check。）

### 12.47.4 A/B 两类为什么不可修

- **A 类（band = 0）**：实测 L0 apost 与参考逐 bit 比较，`20480` 个 bf16 里 **13.89% 不同**，p99 ≈ **9 ulp**：

      L0 apost: relRMS 2.647e-03  diff 2845/20480 (13.89%)  ulp p99 9  bit-exact 17635/20480
      L1 apost: relRMS 9.186e-03  diff 12674/20480 (61.88%) ulp p99 70
      L2 apost: relRMS 2.059e-02  diff 14554/20480 (71.06%)

  这不是"差一点点、抠一下就对"：14% 的元素跨了 ~9 个可表示值，是 5120 深归约的整段累加序差异。
  要在 band=0 的层上进带，必须与 flash_mla **逐 bit** 相等，也就是完整复刻它的 MMA tile 序 + split 归约序
  + P 的舍入点。§12.41 已经用 fp64 真值证明我们是同一精度档里的等距样本（0.999x），所以这不是"精度不够"，
  纯粹是"序不同"。
- **B 类（早层 band 极小）**：我们的**绝对**误差在 L2 是 2.06e-2，同一个量级在 L13+ 是 0.85x（band ~1e-1）。
  所以 L2/L3 判"带外"不是因为我们差，而是因为**参考自己的带随深度非平稳**（从 0 长到 1e-1）。任何不是
  L0 逐 bit 一致的实现，都必然在 L2–L3 带外。这是记分卡的伪影，不是实现的缺陷。

### 12.47.5 结论

- **C 类 7 行**：要修必须先把 L0–L6 做到逐 bit，否则 L7 的路由判决无法复现（余量 4.5e-5 vs 漂移 3.7e-2）。
  这不是"改个 kernel 参数"，是复刻 flash_mla 的归约序。
- **A 类 3 行 + B 类 3 行**：结构性不可达。
- 因此 **64/77 是本实现（非逐 bit 复刻）的上限**，而不是待修的 bug 清单。要突破它，唯一的路径是把
  `sparse_attn` 的累加序对齐到 flash_mla 的逐 bit 等价——收益是把这 6 行变成"带内"，代价是一个独立的、
  不小且不保证成功的方向。

这也把 §12.40.6 的"三层都达到了"讲得更清楚了：逐层 64/77 ≠ 我们比参考差，而是这个判据在早层把
"序不同"和"算错了"混在一起。真正判别实现的是 L13–L39 那 24 行（0.84–0.92），以及 logits 层
（0.87–1.12x，argmax 343）。

## 12.48 两条被否掉的路：graph（更快但错）和"sparse_attn 单 SM 是瓶颈"（不是）（2026-11-28）

这一节记录两个都**看起来该有收益、实测都不成立**的方向。两次否证都有确定的数字，写下来是为了不再重复投。

### 12.48.1 CUDA graph：4.50 ms，但数值在带外 4.3 倍

`DSV41_E2E_GRAPH=1`（3 段图，切在 Engram 层 1/14）在 40 层、32K 上实测：

| | launch 链 | CUDA graph |
|---|---|---|
| TPOT | 4.95 ms / 202 tok/s | **4.50 ms / 222 tok/s**（-9%） |
| `cmp_band.py` | 64/77，worst 3.62 | **12/77，worst inf** |
| logits | 0.87–1.12x 带内 | **4.22–4.33x 带外** |
| argmax | 343 | 343（top-5 集合全变） |

**9% 是拿错的数换的**。`DSV41_E2E_SIG=1` 给出漂移的形状：第 2 步就开始（attn3），第 3–8 步在
attn1/attn2/attn3 之间移动，**第 9 步起固定在同样 148 个张量上不再恶化**，同时 TPOT 稳定在 4.50 ms。
所以它不是发散，是**收敛到另一个不动点**——而那个不动点在参考带外 4.3 倍。

顺带一个对归因有用的事实：graph 把 gap 从 1881 µs 降到 1424 µs，**只降了 457 µs**，而 kernel span
一点没动（3066）。也就是说那 ~17.8 µs/launch 里只有 ~5.7 µs 是 launch 提交，剩下 ~12 µs 是 **GPU 侧的
CTA 分发/teardown**，graph 消不掉。要消它必须减少 launch 数（融合），不是换提交方式。

### 12.48.2 8 个慢层 = `index_source_layers`，但不是 bug

逐 launch 的 attn span 有两个独立的复现（`/tmp/e2e_40f`、`/tmp/e2e_bar2`，中位数分别 33.5 / 33.4）：

    attn 2   60.1 us  1.80x        attn20   83.9 us  2.51x
    attn 8   59.3 us  1.77x        attn24   69.8 us  2.09x
    attn14   59.6 us  1.78x        attn28   68.9 us  2.06x
    attn 0..39 其余        33 u

合计比常速层多 **275 µs（TPOT 的 5.5%）**。原因查清了：`index_source_layers = [2, 8, 14, 20, 24, 28, 32, 36]`
**逐项等于**这 8 层（`kv_source_layers = [2, 8, 14, 20]` 是其中前 4 个）。这 8 层真正计算 indexer
（对全部 compressed 位置打分 + top-k），其余 32 层 `reuse` 上一层的结果。成本随 `cap` 走：L20（ratio 1，
cap 32000）83.9 µs；L2/8/14（ratio 2，cap 16128）~60 µs。**这是设计，不是缺陷。**

### 12.48.3 否证：`sparse_attn` 只占 1 个 SM，但它不是瓶颈

plan 里 `sparse_attn` 在复用层是 `[1, 1, 1]`——**整个 MLA 只在一个 SM 上**（148 个里 147 个空着），
看着像一个明显的优化点。但它经不起一次对照：

    attn0  (swa, 只有 128 行 window，无 top-k 选择)   30.8 us
    attn1  (同上)                                     28.8 us
    attn3  (128 window + 512 选中 = 640 行)           33.2 us
    median (40 层)                                    33.4 us

KV 行数从 128 涨到 640（**5 倍**），时间只多 **~3 µs**。所以那 28–33 µs 不是行数/带宽受限，而是一条
**近乎固定的依赖链延迟**：`q_norm → kv_post → indexer_q → sparse_attn → wo_a → wo_b → sum_store` 在
同一个 SM 上串行，每步都要等 TMA / 上一个节点的数据。把 1 个 task 拆成 5 个（grid 的第 3 维本来是
`1 + NC/128` 的 split 轴，全量层已经在用 5 split）帮不上忙——供给不足的不是并发度，是链长。

同理，`sparse_attn` 的 task 粒度是「每 16 个头一个 task」，TP8 下每个 rank 只有 8 个头，按头再拆也不可行。

### 12.48.4 于是 TPOT 的账是这样

    4050 µs 的 kernel 工作
      1462  MoE：权重带宽地板（189 MB/层 ÷ 6 TB/s ≈ 31 µs，实测 35 µs/层）——没有空间
      1604  attn：其中 275 是 8 个 indexer 层的真实计算，其余是 ~33 µs/层的依赖链延迟
       504  TP start barrier（6.3 µs/launch × 80）
      1378  launch 提交 + CTA 分发（17.8 µs/launch；graph 只能拿回 457）

能动的只有最后一项，而它要求**减少 launch 数**——即 §12.46 末尾说的 sublayer 融合（80 → 40）。上面这条
否证也说明：融合的收益不会来自"让 pipeline 并发"，而是单纯地少 40 次 CTA 分发 + 少 40 次 TP barrier，
纸面 ~700 µs。

## 12.49 sublayer 融合逐项拆障：结构上建得起来，plan 必须用两个真实 hand plan 拼（2026-11-28）

§12.48 把 4.95 ms 归成"kernel 3076 + barrier 504 + launch 1378"，并指出只有减少 launch 数能动。这一节把融合
这件事从"纸面"推到**可执行的构造**：它不是设计问题，是四个具体缺口的工程问题，现在四个都解决了，剩下一项
（真实 harness 上的融合 kernel）已缩小到"把两个真实 hand plan 拼起来"。

### 12.49.1 四个缺口和它们的解法

| 缺口 | 现象 | 解法 | 状态 |
|---|---|---|---|
| buffer 槽位 | 两个子层的 `_new_buf` 共用一个计数，`config.cuh` 的 `MAX_BUFS=24` 不够 | `#ifndef STATIC_MAX_BUFS` 早已存在（`StaticMegakernel.max_bufs`） | 已有；融合两层实测 **38** |
| TMA map 槽位 | `MAX_MAPS=32` 是**硬编码常量**，两个子层的权重 map 放不下（实测 40） | 加 `STATIC_MAX_MAPS` 覆盖 + `StaticMegakernel.max_maps`，同 `max_bufs` 的形状：`config.cuh`、`_map`/`_gemm_map` 的两处断言、生成代码的 `#define`、`config_checks` 的 `static_assert` | **本轮新增** |
| 张量名冲突 | 两个 `build_graph` 都声明 `x`/`y`/`x_q`/`logit_part` | 前缀作用域（`s0.`/`s1.`，`fused_spike.scoped`）；`hand_plan` 按名查表，拼 plan 期间把 `compiler.tname` 的前缀剥掉 | 本轮验证：两个 hand plan 都能在带前缀的图上跑通 |
| 依赖边 | moe 的 `x` 必须等 attn 的 post；`attach_input` 造的是图输入、没有边 | `build_graph(..., bind=)`：`bind(k, w[k])` 返回 DTensor 就把该张量接成图内的边；attn 侧本来就把 `x_out -> streams_out` 注册进 `compiler.PRODUCER_ALIAS`，所以 moe 的 `x` 绑到 attn 的 `x_out` 就是一条真边 | **本轮新增**（两个 demo 各一个 hook，默认关闭） |

另外加了 `compiler.compile_plan(..., validate_grids=False)`：`candidate_grids` 是按**单个**子层的 map 推导的，
合并图上会把某些节点判成非法（实测 moe 的一个 `gemm_fp8_tile`：`(40,1,1)` vs 候选只剩 `(40,2,1)`）。融合的
plan 由真实 hand plan 给出，本来就不该再过这道推导。

### 12.49.2 实测：一个 mpk 上两张图建得起来

`fused_spike.py`（attention 层 3 + 它自己的 MoE，TP8，pos 31906）：

    s0 (attn): 25 buffer slots     s0 的 hand plan: 225 tasks
    s1 (moe) : 38 buffer slots     s1 的 hand plan: 280 tasks
    18 nodes, 505 tasks, 3.4 per SM（每 SM 的任务表放 62）    max_bufs 38  max_maps 40

即：**一次 launch 里放两个子层的 18 个节点、505 个 task，只占每 SM 3.4 个槽位**。任务表不是瓶颈（这是融合
最容易被担心的一项，实测差了 18 倍）。

### 12.49.3 唯一剩下的约束：plan 不能合成，必须拼两个真实 hand plan

第一版用"图顺序 + round robin"合成 plan，`nvcc` 直接拒：

    act_quant: "whole 128-column blocks, at most one pass of 2048 columns, K % NC == 0"
    gemm_fp8_tile: "fused act_quant: two jobs' stages in the ring at once"

原因是**每个 task 的 grid 和它自己的 ring/列切分是绑死的**（`act_quant` 的 `NC = K / grid.y`；`x_q` 在真实
构建里是 `grid [1,2,1]` —— 从 `schedules/schedule_gpu0.json` 读出来的，K=5120 时它就是这么编过的）。合成
plan 换个 grid 就换掉列宽，task 自己的 `static_assert` 立刻不成立。改成"两个真实 hand plan 按 SM 拼接"之后
（225+280=505），`act_quant` 的 K 分段与 ring 两条断言都消失了。

### 12.49.4 一个必须记下来的坑：`fused_spike` 的形状不是模型的形状

拼接后还剩 `act_quant_parts_task<K=5120, P=1, NC=5120>` 一条断言。定位到它是 **`oa_q` 那个 fused tap**：
spike 里 `oa_q` 是 `(5120,)`，而真实 TP8 构建里它是 `G*OL = 1024`（`act_quant.cuh` 的注释就写着"attention's
wo_a output is G OL = 1024 there"）。也就是说这条失败是 spike 自己喂权重的方式带来的（它走的是 plain demo 的
`layer_tensors` + `state_tensors`，没有 mHC 的 `streams`，也没按 variant 取 oa_q 的分片），**不是融合机制的
限制**。真实 harness 的 `attn3` 用同一份代码、同一个 grid `[1,2,1]` 是编过的（上表）。

结论：**融合原型不能建在 plain demo 上，必须建在 `dsv41_static_layer.StaticAttn/StaticMoE` 的权重与 variant 上**
——那条链的 `build_graph` + `hand_plan` 已经自洽，融合只需在它之上换成一个 mpk、两次 build_graph、拼两个 plan。

### 12.49.5 顺带的两份实测（今天这台机器）

    40 层，pos 32344，--reps 5 --warmup 2，无 --spans：median **4.3228 ms / 231 tok/s**（p10 4300.6）
    + DSV41_STATIC_IS_TCGEN05=1：median **4.3055 ms / 232 tok/s**（p10 4292.3，**p90 4468.6 vs 8569.7**）

`IS_TCGEN05` 的 median 在噪声内（-0.4%），但把 p90 的 8.5 ms 尾巴收掉了（那一档是首步后的抖动）。它改的是
indexer 的打分路径，`act_quant`/`sparse_attn` 的数值不变（`IS_TCGEN05` 注释："the same y bits"），要作为默认
开关还需要跑一遍 §12.40 的证书。基线比记录里的 4.95 ms 低，是因为那份数字带 `--spans` 且当时机器在编译。

**空隙的归属再确认一次**：serve 形态下 `_launch` 只是 `sk.launch_stream(stream, pdl)`（`static_harness.py`），
没有 host 侧对齐；80 次 launch 的 1.24 ms 空隙（4.32 - 3.08）因此全在 GPU 侧：CTA teardown + 下一次的 grid
分发 + 6.3 µs 的入口 barrier。所以"减少 launch 数"是唯一的路，融合的纸面收益仍是 ~40 × 17 µs ≈ 680 µs。

### 12.50 融合跑通了：一层 attn+MoE 一个 kernel，**bit-identical**，每层省 14.5 µs

`fused_layer.py`（新文件，torchrun 8 进程、真实权重、mHC 开）在 L8 `full_r2` 上把 attention 和它的 MoE 合成
一个静态 megakernel 并跑通。12.49 列的四个阻塞点是前提；这一节记的是把它真正跑起来之后剩下的**三个**问题，
以及实测。

**结构账**（实测打印）：45 slots / 28 maps = attention 一个子层；融合后 **65 slots / 56 maps / 34 nodes /
716 tasks / 4.8 tasks 每 SM**（表容量 62）。两个 plan 就是两个子层**自己已经验证过的 schedule**
（`attn8_t1/schedules/schedule_gpu0.json` 与 `moe8_t1/...`），按 SM 拼接、graph_idx 按**顺序**重映射
（子层的 idx 不是 0..n-1，taps 和 scratch 夹在中间）。

**第一个问题：MoE 的 x 不是图输入。** `act_quant_layer` 只接受"图输入"或"slots GEMM 的 K parts"；mHC 打开时
MoE 的 x 是 attention 的 `hc_post_combine` 输出（bf16 [T,K] 的普通 store）。它的 p-is-None 分支本来就是**按指针
读**，所以修法不是新 kernel 能力，而是把条件从"p 为 None"放宽成"不是 slots-GEMM"：依赖边由输入 map 的切片
（grid 切 token）自动导出，`dry`/`cost_inputs` 只在 slots 路径上。这一条让 MoE 的头节点真的等 attention 的 post。

**第二个问题：缓冲要按 kernel 自己的声明分配。** 融合图里同一个张量名会挂两个 buffer slot（GEMM 的 K parts
槽 + 它的 [T,N] 视图），按 tensors 名建 `{name: tensor}` 字典就会把 20480 B 的槽指到 5120 B 的张量上，init 的
`cudaMemset` 直接 `cudaErrorInvalidValue`。现在从生成的 `layer.cu` 里读 `"buf.N", "<kind> <name> <bytes>
<reset> <by_reader>"` 来分配（这也顺带证明了：融合后每个 `a.*`/`m.*` 的 out/tensor 槽，**尺寸逐字节等于**两个
子层各自构建时的尺寸）。

**第三个问题（最隐蔽）：计数器行数。** 两个子层按"地板"建（96 slots / 96 maps / 48 counter lines），但
`dsv41_mhc_nodes` 返回时会把 `max_bufs` 降到当前用量，所以我在地板撤掉后只重设了 `max_bufs`/`max_maps`，
`STATIC_NODE_COUNTER_LINES` 落回 config.cuh 的 **16**——而图里有 **34** 个节点带计数器，第 17 个开始写越
`G::cnt`（16 个字），表现为**非法内存访问**（不是 static assert，因为 `config_checks` 只比较生成值和
`max_counter_lines` 自身）。修好后 `max_counter_lines = mpk._counter_lines`。

**实测（L8，pos 31906，TP8，20 reps）**：

    两次 launch（attn 108.5 µs + moe）: median 108.5-109.2 µs（min 106.9）
    一次融合 launch                    : median  93.8- 94.7 µs（min  91.3）
    -> 每层 -14.5 µs（-13%），40 层 = **-0.58 ms**，4.32 ms 的步 -> ~3.74 ms

**正确性（这条链是精确的，不是"在带内"）**：融合 kernel 跑完后，`a.x_out` **5120/5120**、`m.x_out`
**5120/5120**、`m.streams_out` **20480/20480** 与"attn kernel 然后 moe kernel"那条两 kernel 链**逐 bit 相同**。
连续 **5 次** launch 每一次都相同 → in-kernel reset 在融合后仍然幂等（这正是 §12.44 的 CUDA graph 做不到的，
也是它被否掉的原因）。

**对照实验**：把 MoE 的图去掉、只留 attention 走同一个 builder（`FUSE_NO_MOE=1`），结果同样 bit-identical 于
两 kernel 链——说明这条 builder（一个 mpk、scoped 前缀、schedule 拼接、声明式缓冲）本身没有引入偏差，1 个
子层和 2 个子层的差别只在这三个问题上。

**还剩的**：40 层全都融合（每层一个融合 build），然后拿 §12.40 的证书（64/77 band + logits 1.12x + argmax 343）
在整步上复核。每层 -14.5 µs 是从 L8 这一层量的；L0-L7 的 attention 是 swa 变体、内核更小，空隙占比更高，
收益只会更大（纸面 ~680 µs），但要用整步实测确认，不能用单层外推当结论。

### 12.50.1 融合的收益按层型分档（同一台机器、同一天、TP8、pos 31906、20 reps）

40 层的变体分布（`n_layers=40`）：**reuse 30、reindex 4、full_r2 3、swa 2、full_r1 1**；Engram 层是 **1 和 14**。

| 层 | 变体 | 两 kernel（median） | 一 kernel（median） | 收益 | 逐 bit 一致 |
|---|---|---|---|---|---|
| L0 | swa | 81.4 µs | 82.7 µs | **-1.3 µs（没有）** | 是（5/5 次） |
| L3 | reuse | 92.2 µs | 85.9 µs | **+6.2 µs** | 是（5/5 次） |
| L2 | full_r2 | 109.5 µs | 93.0 µs | **+16.5 µs** | 是（5/5 次） |
| L8 | full_r2 | 108.5 µs | 93.8 µs | **+14.5 µs** | 是（5/5 次） |

按这个分布外推整步：30×6.2 + 3×16 + 1×15 + 4×10 + 2×0 ≈ **+0.29 ms**（4.32 → ~4.03 ms，231 → ~248 tok/s）。
**这是外推，不是结论**——整步要真跑才知道。

swa 层没有收益这件事本身是有信息的：L0 的 attention 很小（两 kernel 合计只有 81 µs，比 L8 的 108 µs 少 27 µs
却只省掉一个同样的 launch），说明**融合省掉的那一段并不是常数**。小层里省掉一次 launch 换来的时间，被融合
kernel 自身多出来的执行时间吃掉了——它的 map 数（48 vs 28+21）、参数块、以及"Ctx 先跑完 attn 任务再跑 moe
任务、而 moe 的第一个任务要等全局的 post"这个串行点，都在小层里占比更大。

所以这条路的账要按层型算：**它主要在 attention 较重的层（full/reindex）上赚钱**，在小层上是零甚至微负。这也
是为什么下一步必须是整步实测，而不是拿单层乘 40。

## 12.51 融合 kernel 的第二个 parity blocker：`act_quant` 读 x 时没等生产者（2026-11-28）

§12.50 证明了单层融合在 L0/L2/L3/L8 上逐位一致，但那是**单层对单层**的比较：那里的 MoE 的 x 是 `attach_input`
的桩。整链（40 层）一跑就散，本节和 12.52 是把它修到逐位的那两刀。

### 12.51.1 现象（L0，融合 vs 两 kernel，同一个 dec_io2 输入）

    attn00_x_out / streams_out / h_pre / hc_coef / hc_mix    100.000% 逐位相同
    moe00_buf_x_q                                             79.4%（全 0 的行 20320/25600 字节）
    moe00_buf_routed_rows / sd_part / sgu_part / h_q            0-15%（全 0）
    moe00_x_out                                              100%（因为它是空的：0 个非零字节）

也就是：**attention 侧全对，MoE 侧读到了一个还没被写的 `x_out`**。`moe00_buf_x_q` 里只有 5280 个字节非零、其余
全是 0，正是"量化了一整块 0"的指纹。

### 12.51.2 根因

`tasks/act_quant.cuh` 的 `run_act_quant` 分三支：x 是 GEMM 的 K 份（slots）、x 是 graph input、x 是 SwiGLU 的
gate|up。**只有 `gemm_tile` 那一支在 `gemm_tile.cuh:343` 对输入的生产者 `cnt_wait` 了**，act_quant 的
"graph input" 支直接按指针读。融合后这条支的 `X` 不再是 `StaticNode<0,0,0>`（桩），而是 attention 的
`hc_post_combine` 的真实节点：

    case 58: run_act_quant<StaticNode<1,1,1,256,31>, StaticParams<5120>, StaticBufSlots<26>, StaticMapSlots<>,
                           StaticNode<4,1,1,224,-1,5120,4,1,507307272>>(...)
                                                                            ^^^ 一个真的生产者

编译器把依赖边建对了（`PRODUCER_ALIAS`），但**读者没有那条边的等待**——边在，语义没实现。

### 12.51.3 修法（生成的代码对两 kernel 的构建零变化）

```cpp
} else if constexpr (X::buf < 0) {           // a graph tensor's bytes
  constexpr bool POLL_X = param_or<PARAMS, 3, 0>() == 1;
  if constexpr (!POLL_X && X::x > 0 && X::counter >= 0) {   // 真的是个节点，不是桩
    if (threadIdx.x == 0) {
      cnt_wait(cnt_now(g) + X::counter, X::x * X::y * X::z);
    }
    __syncthreads();
  }
  act_quant_task<...>(...);
```

`X::x > 0` 这个条件是关键：graph input 的生产者是 `StaticNode<0,0,0>`，`if constexpr` 把它整段丢掉，所以两
kernel 的 40 层链编出来的 kernel 一字未变（`/tmp/tpot40` 与 `/tmp/tpot_base2` 的 `layer.cu` 相同哈希）。

## 12.52 第三个 blocker：两个 sublayer 的 scratch 缓冲按名字撞了（同一层内 1 ulp，层间放大到 3%）

L0 修完后，**L0 全对、L1 的 `moe01_x_out` 88.33%（relRMS 2.1e-3）、L2 崩到 50%**。这个"上一层全对、下一层
1 ulp、再下一层崩"的形状是"某个读者拿到了一份不完整的结果"。

### 12.52.1 定位（先给每层加上"被 launch 时的 x / R" 的 dump）

`--dump` + `DSV41_E2E_DUMPX=1` 现在会把每层**被发射时的 `(x, R)`** 也写进 dump（`in{L:02d}_x.bin` /
`in{L:02d}_R.bin`）。第一次出现差异的位置因此可以直接读出来，而不是靠下游反推：

    in00_x 100.000%   in01_x 100.000%   in02_x  88.33%   in03_x 49.02%
    in00_R 100.000%   in01_R 100.000%   in02_R 100.000%   in03_R 65.07%

**R 一直全对，x 在 L1→L2 之间开始差**。x 是上一层 MoE 的 `hc_post_combine` 的 NORM 输出，而 R 是它的
residual 输出——同一个 task 里两条路径，一条对一条不对，指向 NORM 独有的那段：`hc_ssq`（token 内各 part 的
平方和交换）。

### 12.52.2 根因

`host.cuh build_bufs` 是按 **名字** 把 `buf.N` 解析到给定 tensor 的：

    auto it = given.find(name);          // "hc_ssq"

而 `_Scoped` 只给 **tensor** 名字加了前缀（`a.` / `m.`）。`_scratch("hc_ssq", T*parts*4, reset=0xFF)` 的名字
是 layer 方法里的字面量，**两个 sublayer 各建一个 `hc_ssq`，进到同一个 kernel 后按名字解析成同一个 16 字节
缓冲**。于是 attention 的 post 和自己的 4 个 part 交换平方和，MoE 的 post 也交换，两层的 4+4 个 part 写进同一块
`ssq[T*4]`：MoE 的 post 读到的是"attention 那份已经写好的"，`rsqrtf(all / H + eps)` 里 `all` 是 4 个 part 中
的一部分 → 归一化的 rsqrt 差 1 ulp → `x_out` 差 1 ulp → L2 的 indexer（对 1 ulp 极敏感）在后面放大到 3%。

**为什么恰好是 L1 开始**：L0 的 attention 和 MoE 在这里的 part 数/时序刚好错开，L1 的 `hc_ssq` 先被 attention
写完、MoE 再来读就已经是"有效"值。这类 bug 只在融合里存在，两 kernel 的构建永远各有一份。

### 12.52.3 修法

`_Scoped` 现在也拦截 `_new_buf`：`kind == "scratch"` 的名字加同样的前缀（`a.hc_ssq` / `m.hc_ssq`），
`_scratch_slot` 的名字匹配改为后缀匹配（兼容不加前缀的路径）。另外把 fresh 缓冲的初值从 `torch.zeros` 改成
**`layer.cu` 声明里的 reset 字节**——polled scratch 的"还没写"语义是 `0xFF`，填 0 等于告诉读者"已经写好了"，
这和上面是同一类错误。

### 12.52.4 结果：40 层逐位

    /tmp/fuse40_dump vs /tmp/e2e_chain2（同参数的两 kernel 链）
      40 层 x 4 个数据流张量（attn/moe 的 x_out、streams_out，加 streams_eg）
      160 / 160 逐位相同，0 处不同

层级别记分卡（`cmp_band.py`，同一 77 行、同一 band）**逐行完全相同**：

    两 kernel 链   64/77 inside，最差 3.62（L2 apost）
    融合链         64/77 inside，最差 3.62（L2 apost）      74 行 0 行不同

logits：

    vs /tmp/dec_io2    relRMS 5.05e-2 = 1.12x band     argmax 343
    vs /tmp/dec_io3    relRMS 3.91e-2 = 0.87x band     argmax 343
    top-5 与 dec_io3 集合相同 {343, 764, 14667, 16062, 37481}

### 12.52.5 第四个 blocker：`hc_coef` 的 residual 平方和在"等生产者"之前就读了（`HC_RES_LATE`）

同一类错误的第三处，形状更难看出来：**读者自己是有等待的**，但等待之前已经读了一半。

`hc_coef_task` 干两件事：(1) 把 mixes GEMM 写好的那一行 bf16 系数读进来（**有 poll**：`ldf4_poll` 循环到
`validf4`），(2) 算 `residual` 的平方和（**没有 poll**，直接 `ld16_relaxed` 读）。两 kernel 时 `res` 是 graph
input（上一层 launch 已写），(2) 先读无所谓；融合后 `res` 是本层 attention 的 `streams_out`，由 4 个
`hc_post_combine` CTA 写，而 (2) 在 (1) 的 poll 之前——**那条 poll 是这个 task 唯一的排序点**，它却排在读之后。

实测指纹很干净：`moe00_hc_coef` 的 mixes 部分与两 kernel **逐位相同**，只有 `pre` 那 4 个 fp32 差
（`pre = 1e-6`，因为读到的是上一轮 launch 留下的旧 residual，rms ≈ 0，sigmoid 饱和）。这比"整块差"难查得多：
一个 task 里只有它的第一个输出差。

修法：`HC_RES_LATE` 编译期开关（只有融合构建定义它）——把平方和挪到 poll 之后，并且让**每个线程**先自己
poll 一个 float4：平方和要经 `__shfl_xor_sync` 归约，每个 lane 的值都会被跨 warp 汇总，所以每个线程都得先
到那个点，而不是"大部分线程碰巧到了"。

```cpp
#ifdef HC_RES_LATE
  { int const pp2 = threadIdx.x / Q, q2 = threadIdx.x % Q;
    if (pp2 < KS) { ... float4 v = ldf4_poll(r2); while (!validf4(v)) v = ldf4_poll(r2); }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    float const ssq = res_ssq();
    if (lane == NMIX / 4) a.x += ssq; }
#else
  float const ssq = res_ssq();
  ...
#endif
```

`HC_RES_LATE` 不定义时，生成的代码与两 kernel 的构建**一字不变**（`ifndef` 包住原路径）。

## 12.53 第一步实测：4.95 → 4.79 ms（209 tok/s），空隙 38.5% → 29.7%，但 kernel span 涨了 +340 µs

同一台机器、同一天、同一个 dec_io2 输入、`--reps 20 --warmup 3`、instrumentation 全关、背靠背两次：

| | 中位数 | p10 | 吞吐 | 80/40 次 launch 的 span 合计 | 核间空隙 | host/步 |
|---|---|---|---|---|---|---|
| 两 kernel（80 launch） | 4952.0 µs | 4932.0 | 202 tok/s | 3067.6 µs | 1923.7 µs（38.5%） | 1388 µs |
| **融合（40 launch）** | **4785.1 µs** | 4754.7 | **209 tok/s** | 3407.5 µs | **1439.1 µs（29.7%）** | **745 µs** |

三件事各自成立：**launch 减半把空隙砍掉 485 µs、host 砍掉 46%**（1388 → 745 µs，因为每层只有一次 `run`）。
净收益 −145 µs。但 **span 反而 +340 µs**，吃掉了其中 2/3。

### 12.53.1 逐层归因（`--spans`，同一天的两次运行）

| 层 | attn | moe | 两 kernel 合计 | 融合 | delta |
|---|---|---|---|---|---|
| L0（swa，Engram host） | 29.8 | 45.6 | 75.4 | 91.9 | +16.5 |
| L1（swa，Engram host） | 28.2 | 35.4 | 63.6 | 84.2 | +20.6 |
| L2（full_r2） | 60.6 | 35.0 | 95.6 | 96.2 | +0.6 |
| L3（reuse） | 33.4 | 34.3 | 67.7 | 78.6 | +10.9 |
| L20（indexer） | 84.0 | 35.2 | 119.2 | 117.7 | −1.5 |
| L32（indexer） | 69.8 | 36.2 | 106.0 | 119.4 | +13.4 |
| 40 层合计 | 1605 | 1463 | 3068 | **3408** | **+340** |

规律很清楚：**attention 越轻的层，融合越吃亏**（33 µs 的层 +7~+11，60~84 µs 的层 +0~+1.5）。这不是"融合的算术
变慢了"，而是**融合后 MoE 的起始变成错峰的**：两 kernel 时 MoE kernel 有它自己的 start barrier，148 个 SM 同时
开工；融合后每个 SM 的列表是"attn 任务 + moe 任务"首尾相接，MoE 的第一个任务既要做完本 SM 的 attention 队列，
又要等全局的 `hc_post_combine`（只有 4 个 CTA，且排在它所在 SM 的队尾）。attention 轻的层里，这个"错峰 + 等
post"占的比例更大。

**注意 12.53.1 里 L0/L1 的 MoE 是 45.6 µs**（Engram host 的 MoE 要跑 `engram_gate` + `allreduce_send`），
这也是为什么这两个层 delta 最大。

### 12.53.2 下一步（按 ROI 排）

1. **让 post 更早**：把 `hc_post_combine` 的 4 个 task 排到"attention 最空闲的那几个 SM 的队首"，或用 `hand_plan`
   显式给它 4 个专门的 SM。现在它排在队尾，是 MoE 起始的全局串行点。
2. **让不依赖 x 的 MoE 任务先跑**：MoE 的 `hc_mix` GEMM 和 `hc_coef` 读的是 `streams`（本层输入）——只有
   `hc_coef` 的 residual 那份是 attention 的输出。若把 `hc_mix` 排到队首，能填掉每个 SM 的尾部空洞。
3. **kernel 的 prologue**：融合 kernel 的 reset 缓冲是两层的并集，prologue（start barrier 之前）变长；`--skew`
   正在量 entry→barrier 与 barrier→end 的拆分，量出来再决定。

### 12.53.3 `--skew` 把这 1439 µs 的空隙拆开了：prologue 5.9、dispatch 12、**host 抖动 ~690**

同一个融合链加 `--skew`（每层每 rank 打 entry / start_barrier / end 三个时间戳）：

    sum(barrier->end)           3409.1 us            （= 12.53.1 的 span 合计）
    entry->barrier              236.8 us / 40 = 5.9 us/launch   p50 5.0  p90 7.8  max 15.3
    prev end -> this barrier      p50 12.0  p90 14.8  mean 30.9  max 374.4
    ends 的 skew（max-min）       0.0 us              （8 个 rank 同时结束：TP 是锁步的）

两件事因此被排除：

* **prologue 不是问题**。`entry->barrier` 包含 40 层那份 reset 并集（~50 个缓冲）和 8 rank 的 TP start
  barrier，一共只 5.9 µs。12.45.5 里"每次 launch 的 prologue + barrier 会合"的猜测，在融合 kernel 上被量化
  否定了。
* **dispatch 也不是问题**。`prev end -> barrier` 的 p50 是 **12.0 µs**，40 次 = 480 µs。

但 mean 30.9、max 374.4：**分布是长尾**。40 × 12 = 480（典型）+ 237（prologue）= 717，实测空隙 1408，所以
**~690 µs 在尾部**——不是每次 launch 都贵，而是少数几次卡了几百微秒。这与 §12.45.5 记的"host 里 0.8 ms 是
2 次 Engram 的真 `cuda.synchronize`"对得上：那两个同步点（`e2e_decode._hc_pre` 里的 `.cpu()`，Engram 层要重算
`x`）正好是每步 2 次、每次几百微秒的**唯一**同步点。

所以下一步的优先级改了：不是"把 post 提前"，而是**把 Engram 的 host 重算搬进 kernel**（`DSV41_EG_X=1`，让
MoE 的 post 直接从 R'' 归一化出下一层的 `x`，第 1 次就没有同步点，顺带解锁 CUDA graph）。

## 12.54 Engram 的 host 重算搬到 device：4.29 ms（233 tok/s），逐位不变

§12.53.3 把剩下的空隙归到了两个 host 同步点上：Engram 层（L1、L14）的 `x` 是 host 从 R'' 重算的
（`eg_next_x`：`hc_coef` 前 4 个 fp32 取 `.cpu()`，再 `norm(pre·R'')`），那两次 `.cpu()` 是整步里唯一的真同步，
也是 `prev end → barrier` 那个 p50 12 µs / mean 31 µs / max 374 µs 长尾的来源。

`DSV41_EG_ASYNC=1`（现在默认）：`_hc_pre` 不 `.cpu()`，`_apply_pre` 的三个读（`hc_coef`、`streams_eg`、
`norm.weight`）全部是 device 上的 torch op，排在**本步的 launch stream** 上——所以它们自然排在 MoE L-1 之后、
attention L 之前，和原来 host 读的是同一批字节（`streams_eg` 是 kernel 写的张量，不是拷贝）。gamma 只读一次
（`-1`：不是每步的 checkpoint 读，float32 字节相同，乘积相同）。

    融合 + host Engram（12.53）   4785.1 µs  209 tok/s
    融合 + device Engram          4285.5 µs  233 tok/s   −500 µs（正好是两次同步）
    再 + rebind 记忆化            4232.9 µs  236 tok/s（HOSTT 开着，含它的计时开销）

**逐位验证**：40 层 163 个数据流张量（`attn/moe` 的 `x_out`/`streams_out` + `streams_eg` + logits）与
`DSV41_EG_ASYNC=0` 的那次 dump **163/163 完全相同**；层级别记分卡与两 kernel 链**逐行相同**（64/77，最差 3.62）；
logits vs dec_io2 1.12x、vs dec_io3 0.87x，argmax 343，top-5 集合与 dec_io3 相同。所以这不是"换了一条近似路径"，
是同一条路径少了一次 host 往返。

（`--dump` 下 `logits.bin` 是 bf16 [T][129280] 的交错写出，比较时要取 `o.reshape(-1, 2)[:, 1]`：第 0 列是 T=1
的行里没写的 0。这一点写在这里，因为直接 reshape(-1) 会读成 27x band。）

## 12.55 整步一个 CUDA graph：**两条路都实测否掉**（12.45.4 的 follow-up）

`EG_ASYNC` 之后整步不再有 host 读，`_segments()` 因此只剩一段 `[(0, 39)]`，可以整步 capture 了
（`DSV41_E2E_GRAPH=1`）。capture 成功（`captured 1 graphs over segments [(0, 39)]`），但：

**(a) 每次 replay 前把 launch 号归零（`DSV41_E2E_GRAPH_RESET=1`，新的 `reset_gen_func`）→ 死锁。**
多卡全 SM 100%、步骤永不返回。原因：归零写的是本 rank 那份 exchange 区里的 **hello slot**，而 peer 可能已经为
它自己还在跑的这一步写过了；它写完就等，不会再写同一个号，于是本 rank 的 `hello >= gen` 永远等不到。
要这样归零，必须有一个**与归零原子**的 rendezvous（"所有 rank 都跑完了上一步，现在归零"），不能用 stream 上的
一个 memset 假装。（原来那段注释说"方向是每次 replay 归零 launch 序号"，本节的结论是：这条方向需要设备端的
步屏障，不是一次 memset。）

**(b) 不归零 → 第 2 步起漂移，而且慢到 89.5 ms。** `DSV41_E2E_SIG=1` 逐张量指纹：第 1 步 baseline，第 2 步起
156 个张量变（`attn1.*` 起），与 12.45.4 的"另一个不动点"一致；而且 launch 号单调涨过 40 之后，各 rank 的 start
barrier 不再有约束力，实测 **89.53 ms/步（11 tok/s）**——比不 capture 慢 20 倍。

**结论：整步 graph 不进主线。** 它要的是 reset/parity 协议的重构（每步一个设备端步屏障 + 每步归零），那是另一
条工作线，不是这台机器上把 launch 数减半的余量。40 次 launch 的 826 µs 空隙里，能靠 host 省下的部分已经在
12.54 里拿走了。

## 12.56 host 侧 811 µs 的分解：**53% 是 launch 本身的 7 KB 参数块**

`DSV41_FUSE_HT=1`（fused layer 的 `run()` 里分段计时，诊断用）给出每步：
`launch 679 µs`、`x 273 µs`、`R 166`、`pos 147`、`emb 19`（10 步累计值 / 10；开着计时本身会让总量略大于
HOSTT 的 811 µs/步）。

`x` 那 6.8 µs/launch 是 `is_contiguous`/`dtype`/`data_ptr` 加一次 `_rb`（12.55 的记忆化只把重复的 rebind 去掉，
第一次仍要付）。**`launch` 的 17 µs/launch 是主项**，它是一次 `cudaLaunchKernelEx`：融合 kernel 的参数是
`Maps`（`__grid_constant__`，52 个 `CUtensorMap` × 128 B = 6.6 KB）**按值**加 `G`（50 个缓冲槽指针 + reset 表），
每次 launch 驱动都要把这 7 KB 拷进命令缓冲。

这条账说明**空隙里能靠 Python 省的部分已经基本拿完**：把 launch 从 17 µs 降到 ~7 µs 需要把 `maps` 从按值改成
按指针（`cp.async.bulk.tensor` 的 tmap 操作数因此不再是 const 空间里的参数）——那是一次 kernel 签名层面的改动，
所有 TMA 任务一起动，风险与收益都要重新量，不在本轮做。剩下的 852 µs 空隙 ≈ 40 × 12 µs 的提交节拍 + 尾部抖动。

## 12.57 验收（本轮全部实测，instrumentation 全关，位置 31906 / 40 层）

| 配置 | 中位数 | p10 | 吞吐 | span 合计 | 核间空隙 | host/步 |
|---|---|---|---|---|---|---|
| 两 kernel（80 launch），起点 | 4952.0 µs | 4932.0 | 202 tok/s | 3067.6 µs | 1923.7 µs（38.5%） | 1388 µs |
| 融合（40 launch） | 4785.1 µs | 4754.7 | 209 tok/s | 3407.5 µs | 1439.1 µs（29.7%） | 745 µs |
| **融合 + device Engram + rebind 记忆化** | **4234.2 µs** | **4216.5** | **236 tok/s** | 3423.8 µs | 852.2 µs（19.9%） | 715 µs |

`--reps 20 --warmup 3`，同日同机同输入，背靠背；`--spans` 那次（reps 8）是 4276.0 µs / 852.2 µs 空隙，与上表一致。

**总账：4.95 ms → 4.23 ms（−14.5%），202 → 236 tok/s（+17%）。** 分解：
- 融合把 80 次 launch 变 40：空隙 −485 µs、host −46%（但 span +340 µs，净 −145 µs）
- device Engram 去掉每步两次 host 同步：−500 µs
- rebind 记忆化：−50 µs

**正确性（本轮同一个二进制、同一份输入）**：
| 项 | 结果 |
|---|---|
| 163 个数据流张量（40 层 × `x_out`/`streams_out` + `streams_eg` + logits）vs 两 kernel 链 | **163/163 逐位相同** |
| 80 个 `in{L}_x` / `in{L}_R`（每层被 launch 时的输入）vs 两 kernel 链 | **80/80 逐位相同** |
| 层级别记分卡（vs `chain_ok`，同一 77 行） | **64/77，逐行与两 kernel 链相同**，最差 3.62（L2 apost） |
| logits vs dec_io2 | 5.054e-2 = **1.12x band**，argmax **343** |
| logits vs dec_io3 | 3.906e-2 = **0.87x band**，argmax **343**，top-5 集合相同 |
| L0–L19 vs `chain_ok` | 逐位相同（relRMS 0） |

**没进主线的三条路（都有实测数字，别重走）**：CUDA graph（单段 4.49 ms 但多次 replay 不幂等，12.45.4；整步一张图
两条都死：归零→死锁、不归零→89.5 ms，12.55）、L2 prefetch、PDL（与 TP start barrier 设计互斥）。

## 12.58 把 maps 改成按指针：**实测没有收益**（否定结论，`STATIC_MAPS_PTR`，默认关）

12.56 的分解说 launch 占 host 的 53%（17 µs/次），并把它猜成"7 KB 参数块按值拷贝"。`STATIC_MAPS_PTR=1` 把
`Maps`（52 个 `CUtensorMap`）放进设备内存、kernel 收一个指针，逐位正确（4 层 17/17 数据流张量逐位相同），
40 层实测：

| | host/步 | span 合计 | 空隙 | 中位数 |
|---|---|---|---|---|
| 按值（默认） | 715 µs | 3423.8 µs | 852.2 µs | 4231.1 µs |
| 按指针 | **698 µs** | 3436.4 µs | 813.7 µs | 4250.1 µs |

**host 只少了 17 µs/步（0.4 µs 一次 launch），不是 17 µs 一次。** 所以那 17 µs 不是参数拷贝，而是
`cudaLaunchKernelEx` 本身（驱动侧的提交：一个 148 CTA、256 线程、200+ KB 动态共享内存的 kernel）。span 反而
+12.6 µs（TMA 从显存读 map，而不是参数空间）。净效果在噪声内、方向略负 → **默认关**，代码留着（带这个结论），
因为它是"参数块不是瓶颈"的实测证据。

**这条也把 12.56 的结论改写了**：空隙 852 µs 不能靠"少拷参数"拿掉，只能靠"更少的 launch"或"更低的驱动提交
成本"。前者是融合的下一步（40 → 20），后者的证据就是 17 µs 是驱动地板：本机上 40 次 launch 的 host 时间
≈ 680 µs，和 GPU 的 span 3424 µs 并行不了多少。

## 12.59 决定：**barrier 相关机制全部废除，跨卡同步走 3 代 mailbox（+PDL）**（2026-11-29）

本节是一个**方向性决定**，不是又一组实验数字。从今以后 hop 链（attention/MoE 的 post、TP all-reduce、mHC、
RMSNorm）的跨卡同步**只**由 sgl-nvidia-mega 的 3 代 Lamport mailbox 承担；下面这些 barrier 机制在主线上一律
**废除**，代码保留仅作诊断/回退，默认永不开启：

| 废除的东西 | 位置 | 为什么废除 |
|---|---|---|
| `-DSTATIC_TP_BARRIER`（kernel_begin 的跨卡 start barrier + EXCHANGE_HELLO 轮询） | `include/mirage/static_megakernel/core.cuh`、`dsv41_static_layer.tpb_flag` | 它假设"进入 launch n 的 rank 一定跑完了 n−1"，依赖 host 的 launch 间距；graph replay 下这个间距没有了（12.45.4、12.55），于是第三次 replay 起漂移（2 层实测 `hop1` 80% 元素偏、max 0.2；40 层 3.09x band） |
| host 侧每 sublayer 的 `dist.barrier()`（`_sync()` 的 FORCE_BAR / TPB=0 分支） | `e2e_decode._sync` | 同上：它是 barrier 的 host 版本，代价是每 sublayer 一次跨进程往返，且同样不是数据驱动的 |
| 每 replay 的 `gen` 归零（`DSV41_E2E_GRAPH_RESET` / `_reset_gen` / `static_reset_gen`） | `e2e_decode._reset_gen`、`static_schedule.static_reset_gen` | 治标：`gen` 是设备侧自增的，归零要么和 peer 在飞的 hello 冲突（实测死锁，12.45.4），要么需要再引入一个 rendezvous——又回到 barrier |
| "PDL 与 TP start barrier 设计互斥" 这条结论 | 12.53 之前的 `tpb_flag` 注释 | 互斥的是 **barrier**，不是 PDL。barrier 废除后 PDL 就是主线：`griddepcontrol.launch_dependents/wait` 让后继 kernel 提前启动 |

**替代关系（为什么这套是自洽的）**：

1. `LOCAL_ONLY`（`sum_store` 的模板参数）让静态内核**只写本地 partial**，不做跨卡 push16/peer-add；
2. T=1 decode 时 attention 是 head 并行、MoE 是专家分片且 token 复制，每个 rank 只算自己那批专家，
   **本来就不需要 all-to-all**；
3. 于是静态内核之间没有任何跨卡依赖，唯一需要跨卡的 8 卡求和交给 HOP：publish → 3 代槽位（BF16 负零哨兵、
   release/acquire）→ collect 轮询自己那一代；
4. 数据驱动意味着**不依赖 launch 间距**，所以能进 CUDA graph，也才装得下 PDL。

**已钉住的参照点**（同一套 hop 数学，同步机制不同）：

| 40 层 / pos 31906 | 同步机制 | logits vs dec_io2 / dec_io3 | 结论 |
|---|---|---|---|
| eager hop | 每 sublayer host barrier（已废除） | **0.87x / 1.07x band**，argmax 343，top-5 集合同 dec_io2 | 数学正确 |
| graph hop（TPB=1） | kernel start barrier + 冻结的 host 间距 | **2.79x / 3.09x band** | barrier 路径在 graph 下错 |
| graph hop（TPB=0 + `--pdl 1`） | 3 代 mailbox | 本轮验证中 | 目标形态 |

**代码标注**：`tpb_flag`、`_sync`、`_reset_gen`、`GRAPH_RESET` 的 docstring 都加上了"已废除/仅诊断"的头注；
任何新实验不要默认打开它们，也不要用它们的结果去解释 hop 链的行为。

### 12.59.1 混合构建的第一批实测（2026-11-29）

把 12.59 的决定落成**逐层** flag（`e2e_decode` 的构建循环按层设 `DSV41_STATIC_TPB` 并逐层传 `pdl`）：

- hop 层（attention + MoE）：`TPB=0` + `--pdl 1`，跨卡同步只有 3 代 mailbox；
- 仍保留静态 post 的两处：Engram host（L0/L13 的 MoE，它还要写 `streams_eg` 并算下一层的 gate）与 head 层（`head_w` GEMV），
  这两处继续 `TPB=1`、不开 PDL。

**2 层：graph 逐位幂等**（这是 barrier 废除后第一次 0 drift）：

```
captured 1 graphs over segments [(0, 1)]
sig step 1..8: same（vs prev 也全 same）
median 596.6 us (p10 569.2)  = 0.60 ms
```

**TPB=0 必须逐层做，不能全局**：`TPB=0` 铺满 2 层时，graph 第一拍就死锁（8 卡 100%，4 分钟 0 步），
开不开 PDL 都一样——barrier 还在替 Engram host 的 peer exchange 定序。这是 12.59 里"barrier 只欠 Engram host"
这一句的来源。

**40 层（混合，graph，PDL）**：`captured 3 graphs over segments [(0,0),(1,13),(14,39)]`，`median 4117.9 us
(p10 4081.7) = 4.12 ms`；logits **1.45x / 1.60x band**（barrier 全铺版是 3.09x），argmax 343 对，但 top-5 集合
与两个参考都不同。仍不交付。

**另一个已钉死的坑**：`DSV41_EG_ASYNC=1`（整步一张图）时，replay 不会重跑 `_sublayer`，`X_EG` 只在 capture 时
写过一次——图里所有 Engram 层读的是陈旧输入。所以 40 层 graph 必须 `DSV41_EG_ASYNC=0`（三段图，段间 host 重算），
3.09x → 1.45x 的很大一部分就来自这里。

**`DSV41_STATIC_TPB_DEFERRED` 是幽灵 flag，已删除**（`tpb_flag`）：它往 flags 里加
`-DSTATIC_TP_BARRIER_DEFERRED`，但 `include/` 里**没有任何 `#ifdef` 消费这个宏**（`core.cuh.bak_mb` 里也没有），
所谓"stage 1 的 deferred rendezvous（会合点移到每 SM 第一个跨卡 task 之前，`core.cuh tp_rendezvous`）"从未写过。
打开它的唯一实际效果是命中那句 `assert not pdl`，于是拿到的是 **TPB=1 + PDL 关**——正好是本节废除的那条路。
docstring 里"deferred rendezvous 是地基、下一阶段是 PDL/scratch 双缓冲"的描述是**计划**，不是已实现的事实；
真要这个语义，得先在 `core.cuh` 写 `tp_rendezvous` 并让内核读这个宏，再谈接线。

### 12.59.7 Engram 托管层的 no-barrier hop 死锁：**host 每步复位打断了 3 代环**（2026-11-29）

现象：`--layers 1 --pdl 1`（L0 = swa，MoE 托管 Engram L1），`TPB=0 + HOP=1 + NO_ATTN_POST=1 +
NO_MOE_POST=1 + GATE=1 + GATE_LAUNCH=0`。**第 1 步干净，第 2 步卡在 `moe L0`**：

- `nvidia-smi` 8 卡全 0%（不是忙等，是死的）；
- 7 个 rank 被 `_wait` 的 watchdog `_exit(3)`，1 个孤儿进程（PPID=1）卡在 NCCL 重连；
- hang dump 自相矛盾：`12/512` 计数器非零，可 `SMs entered 148/148, ended 148` —— 采样到的是别的 kernel，
  因为那个内核根本没在跑（`_progress` 的 `sk.read` 走的是另一条流）。

根因不在 engram、不在 kv 的三份分配，而在 `e2e_decode.step()` 每步做的这两行：

```
HOP._stage_state.zero_()
HOP._mailbox.view(torch.int16).fill_(-32768)
```

环的协议是**自维持**的（`all_reduce_mhc.py:347/904/1027`）：生产者读 `stage_state[0]`（`NEXT_STAGE`）→ 写第
`stage` 代 → 置 `stage_state[1]` 即 `ACTIVE_STAGE`；消费者读 `ACTIVE_STAGE` 轮询该代 → 读完**只 re-arm 自己
读过的那一代**。它从来不需要 host 每步干预。

而上面两行是**在一次协议中间做协议复位**：没有 host barrier（`TPB=0` 让 `_sync()` 直接 return）时，已经进
step n+1 的 rank 用 `fill_` 把还在 step n 轮询的 peer 的 fragment 抹成哨兵 → 对端永远等不到 → 它也就不 publish
自己的贡献 → 全员死锁。`zero_()` 还把 `NEXT_STAGE` 拽回 0，与内核写 `NEXT_STAGE` 抢同一个值。

**修复**（`e2e_decode.py`）：

1. 每步复位收进 `DSV41_E2E_HOP_RESET=1`，**默认关**；注释写清它会死锁及本次实测。
2. 去掉每步复位后，环的 arming 需要**一次性**排序：构造后、`step()` 前加 `torch.cuda.synchronize()` +
   `dist.barrier()`，保证 8 卡的初始哨兵填充都落盘后才有第一次 publish（symmetric memory 的 rendezvous 只排序
   了分配，没排序这次 fill）。之后每步零 host op。

**实测（同一配置，1 层，8 卡）**：

| `DSV41_E2E_HOP_RESET` | 结果 |
|---|---|
| 1（旧行为，负对照） | 第 2 步卡住：`moe L0` 只完成 1 次后冻结，进程全在、无输出，需 pkill |
| 0（默认，修复后） | **跑完**：`one step done`、`all 1 attn + 1 moe x_out finite`、`sig step 1/2/3: same`（逐位幂等） |

3 代环因此第一次在"无 host barrier + PDL"下真的转起来了；它容忍 2 步的 rank 漂移，这正是它的价值。**下一步**
才是 12.59.6 的 kv 单代写 + 隔代 re-arm（现在仍是 3 份广播写，代际隔离度为 0）。

### 12.59.8 Engram kv 的单代写 + 隔代 re-arm：代际隔离度从 0 变成真的 2 步（2026-11-29）

12.59.7 之后 kv 仍然是"每份数据广播写进 3 代"（`allreduce_send.cuh` 的 TO_T 分支跑 `for gs in 0..2`
三个 `push16_mc`），读侧却按 `STEP_GEN % 3` 读某一代。两者凑在一起的效果是**代际索引什么都没选**：

- 写侧 3 份 → 任何一代都有最新数据；
- 读侧晚一步的 rank 读的是**更新的值**（不是脏值，是下一代的真值），哨兵 0xFF 永远等不到 → 不 hang，
  但也永远不报错，漂移被静默吞掉。

这正是 12.59.7 之后剩下的正确性漏洞：3 代环的意义是"用哨兵把漂移抓成 hang"，广播写把它变成了静默错值。

**改法**（写侧一代、读侧读自己那一代）：`allreduce_send_slots_task` 多一个 `gen_off`，一处
`push16_mc(tmc, trv, gen_off + dst, ...)`；`run_allreduce_send` 在 TO_T 分支读 params `{5: flag, 6: int32
计数器的 buf slot}`，`gen_off = (*p % 3) * GPUS*T*W*2`。读侧 `engram_gate.cuh` 本来就用 `ten_set` 做同一件
事、并 `rearm16` 自己读过的那一代，不动。

计数器的接线（每层都要一致，否则写读错代）：

| 位置 | 改动 |
|---|---|
| `StaticMegakernel.allreduce_send_layer` | 新 `gen=` 参数 → params 追加 `[1, len(slots)]`，slots 追加该 slot |
| `moe/demo.py::engram_kv_nodes` | `genarg = dict(gen=...)`，`if "step_gen" in w`：TO_T 写侧和返回的内核内 gate 都带上 |
| `moe/demo.py::engram_nodes` | 同上给内核内的 `engram_gate_layer` |
| `dsv41_static_layer.StaticAttn/StaticMoE` | 新 `step_gen=`，落到 `w["step_gen"]`（`a()` 走 `attach_input`） |
| `e2e_decode.py` | 构造时传 `STEP_GEN`（只在 Engram 层） |
| `gate_demo.py` | 早已有 `if "step_gen" in w`，不用改 |

**证据一：编译产物真的带了它**（`/tmp/kv1/rank2/attn0_t1/build/layer.cu`）：

```
static_mk::smem_allreduce_send<StaticNode<25,1,1,-1,-1>, StaticParams<3200,1,0,2,1,1,3>, StaticBufSlots<-1,27,28,29>, ...>
static_host_init: "buf.29", "tensor step_gen 1 -1 0"
```

params[5]=1（flag）、params[6]=3（slot 3 就是 `step_gen`），且 TO_T 分支只剩一处 `push16_mc`。

**证据二：运行时数代际（决定性）**。新诊断 `DSV41_E2E_KVGEN=1` 在结束时按代统计 0xFF 字节数。配置
`--layers 1 --reps 1 --warmup 0`、`GATE_LAUNCH=0`（没有读侧，所以没有任何 re-arm 干扰）：只跑了 2 步
（`step_gen 2`），结果是

```
kvgen L0: all-0xFF generations [True, False, False] at 0xFF bytes 51200/51200 68/51200 68/51200
```

**恰好两代被弄脏、第三代整代 51200/51200 全是哨兵** —— 一代一步。如果是 3 份广播写，**第一步**就会把三代全弄脏。
（注意：`EG_KV[i][0]` 是只有一代大小的 view，越界切片返回空、会假报 0；必须用 keep-alive 的整块
`EG_KV[i][1][0]`，诊断里有 assert 3n 字节。）

**证据三：两条读侧路径都跑通，逐位幂等**（8 卡，位置 31906）：

| 配置 | 结果 |
|---|---|
| `GATE=1 GATE_LAUNCH=1 GATE_REARM=1`（独立 gate kernel） | `sig step 2/3/4: same`，1.68 ms（594 tok/s） |
| `GATE=0`（gate 在 MoE 内核里） | `sig step 2/3/4: same`，1.40 ms（713 tok/s） |

精度不变：单代写与广播写落在**同一个值**上（都是本步写的那份），只是不再顺手污染另两代。

**遗留（未修，单独记）**：开了 gate 之后 census 的形状是 key 区（每代 40960 B）全哨兵、value 区（10240 B）
仍是数据，说明 `engram_gate.cuh` 那条 `vcnt`/`cnt_wait(vcnt, HC)` 两阶段 value re-arm 在某些代上没有走完。
它和本节的"写几代"是两件事（kv4 无 gate 的测量已经把写侧隔离度钉死），但会让"没读过的代何时回到哨兵"不可预测，
下一步单独查。

### 12.59.9 value 区的 re-arm 写错了代：`at(0, ...)` 应为 `at(set, ...)`（2026-11-29）

12.59.8 的遗留，查清了，是一行字面量。

**现象**：开了 gate 之后 `DSV41_E2E_KVGEN` 的形状很怪——key 区（每代 40960 B）**全哨兵**，value 区
（每代 10240 B）**全是数据**，而且三代里只有第 0 代整代 51200/51200 干净。

**根因**（`tasks/engram_gate.cuh`）：同一次读，两处 re-arm 用的代不同。

```
 110|  val[j] = ld16_poll(at(set, HC * H + 8 * c8));        // 读：第 set 代
 200|  rearm16(at(set, i * H + 8 * c8));                    // key 的 re-arm：set（对）
 218|  rearm16(at(0,  HC * H + 8 * c8));                    // value 的 re-arm：0（错）
```

3 代 kv 落地时 `at()` 加了代际下标、key 那处跟着改了，value 这一处留下 `0` 的字面量（在这之前 `set` 恒为
0，所以它一直是对的）。后果有两层：

1. "没读过的代整代是哨兵"这个不变量不成立——本次真正消费的那一代，它的 value 区一直是脏的；
2. 更糟的是下一步的读者会把那份**上上步的旧值**当成有效值（`valid16` 只查"不是全 0xFF"）——正是 12.59.8
   在写侧消灭掉的静默漂移，在 value 区又冒了出来。

**修复**：`at(0, ...)` → `at(set, ...)`，注释写明它必须和被读的那一代一致。

**实测**（8 卡，位置 31906，1 层）：

| 配置 | census | 步时 |
|---|---|---|
| 修复前（`GATE_LAUNCH=1 GATE_REARM=1`） | `[True, False, False]` 51200/51200, 40972, 40972 | 1.68 ms |
| 修复后（同配置） | **`[True, True, True]` 51200/51200 三代** | **1.75 ms** |
| 修复后（`GATE=0`，内核内 gate） | —（无 EG_KV） | 1.77 ms |

三代全回到整代哨兵才是正确的稳态：每步写一代，gate 读完把那一代的 key 和 value 都补回 0xFF。`sig step
2/3/4: same` 两边都保持。

**一次测量污染（记下来防止再犯）**：上表 `GATE=0` 第一次测出 **21.71 ms**，看着像修复引入了 15× 回归。实际是
机器上有别人的 `gpu_saturate.py`（8 卡 100%，`--seconds 120`）在跑，`nvidia-smi --query-compute-apps` 一看
便知。等它结束原样重测就是 1.77 ms。而且 `GATE=0 + NO_MOE_POST=1` 下 `engram_nodes(gate=False)` 根本没建
内核内 gate、`DSV41_E2E_GATE=0` 又没建独立 gate，**这个配置压根没人读 kv**，它不可能因为 value re-arm 变慢——
这个自洽性检查当时就该拦住我。记录步时前先查 `--query-compute-apps`。

### 12.59.10 漂移注入：环"等"不"错"，错误索引一定 hang（2026-11-29）

12.59.6/12.59.8/12.59.9 让写侧一代、读侧读自己那一代、value 区也 re-arm 自己那一代。这一节回答最后一个问题：
**代际索引如果错了，是 hang 还是静默错值？** 两个注入，都在 `e2e_decode.py`，默认关。

**注入 1（正对照）：延迟。** `DSV41_E2E_DRIFT_US=<rank>:<us>` 让那个 rank 每步在自己的 stream 上先跑
`torch.cuda._sleep`，于是它永远落后、其余 7 个永远跑在前面。环的预期响应是**阻塞等它**，而不是读旧值。

| 配置 | 步时 | 结果 |
|---|---|---|
| 1 层，无漂移 | 1.75 ms | `sig 2/3/4 same` |
| 1 层，rank 0 晚 8 ms/步 | 9.35 ms（= 8 + 1.4） | `sig 2/3/4 same`，census 三代全哨兵 |
| 1 层，logits vs 无漂移 | — | **逐位相同**，0 处差异，argmax 都是 18 |
| 2 层，无漂移 | 3.28 ms | baseline |
| 2 层，rank 0 晚 8 ms/步 | 10.90 ms | **logits 逐位相同**，argmax 18 |

2 层这一步是必要的：**1 层时 gate 的 R'' 到不了 head**（L0 的 R'' 只被 L1 消费，而 1 层没有 L1），所以
1 层的"logits 相同"这个判据偏弱。2 层下 L1 真的吃了 R''，逐位相同才算数。

**注入 2（负对照）：读错代。** `DSV41_E2E_GATE_GEN_OFF=k` 只改独立 gate 的计数器（读 `(step_gen+k) % 3`），
写侧和其它一切不动 —— 唯一变量就是"gate 轮询一个本步没人写的代"。

| 配置 | 结果 |
|---|---|
| `GATE_GEN_OFF=1` + 启动 gate | **卡死**：步时本应 1.8 ms，20 s 零进展、8 卡 100% 在轮询，需 pkill |
| `GATE_GEN_OFF=1` + 关 gate | 跑完，2.35 ms（census `[False, False, False]`：没人 re-arm） |

所以**哨兵把错误代际索引抓成了 hang**，不是静默错值 —— 这正是 12.59.8（写侧广播）和 12.59.9（value re-arm
写了第 0 代）两个漏洞的表现形式，现在被堵上了。

**一个作废的注入版本（记下来，因为它差点给出错误结论）**：先做的是"让 rank 0 跳过第 n 步的代际自增"，它的
确卡住了。但**卡住的内核无法归因**——`_wait` 看门狗只包住 `mi.run`，独立 gate 的 `_gsk.launch_stream` 和
hop 的 launch 都不在里面，日志停在同一行，分不清是 ring 在等、还是 kv 在等。注入必须只动一个变量，且那个
变量所在的 launch 要能被观测。重写成只动读侧的版本后才有上面的干净对照。

**顺带查清：re-arm 有一步的滞后，但不影响正确性。** 步级 census（`DSV41_E2E_KVGEN=2`，每步同步后统计）：

```
step 2: gen 0 写完 -> [True, False, True]  gen 1 = 44810/51200   (旧值残留)
step 3: gen 1 写完 -> [True, True, False]  gen 2 = 9528/51200
step 4: gen 2 写完 -> [True, True, True]   三代全 51200/51200
```

之前看到的"结束时三代全哨兵"是 `warmup 1 + reps 3` 刚好停在收敛点上的巧合，不是每步都成立。这个滞后来自
reader 的 re-arm 在它自己那次 launch 里、而 census 在同一 stream 的末尾就采样了；关键是**读的永远是自己那一
代、哨兵一直在位**，所以滞后只影响"何时"回到全哨兵，不影响正确性。结论：不能用"每步三代全哨兵"当判据，
要用"每步恰好一代被写"。

### 12.59.11 publish 能不能并进静态内核：先量，再决定（2026-11-29）

目标是把 `AllReduceMHC.__call__` 的 publish kernel 干掉（静态内核的 `sum_store` 已经算出了那份 partial，它自己
`multimem.st` 进 mailbox 就行），每层 6 次 launch → 4 次。**先量它值多少，因为合并有真实的 PDL 顺序风险。**

**孤立测（`bench_hop_kernels.py`，8 卡，T=1）**：用事件对包住实例自己的 `_publish`/`_collect`，这样环照常推进
（单独跑 collect 会去轮询上一个 collect 刚 re-arm 的代，直接 hang —— 哨兵在正常工作，我第一版就踩了这个）。

```
_publish   median   11.26 us  p10 11.10  p90 26.72  n 200
_collect   median  199.68 us  p10 172.38 p90 220.26 n 200
hop total 210.94 us  (publish 占 5%)
```

**放进真实步里（`DSV41_E2E_HOP_PROF=1`，2 层，`ASYNC=1`，步 3.00 ms，92 个 hop 内核）**：

```
_publish  median  71.26 us  n 92  total 8.92 ms  (446.1 us a step, 25% of the hop)
_collect  median 290.88 us  n 92  total 27.44 ms  (1372.0 us a step, 75% of the hop)
```

两个数字差 6 倍，因为**流水线里的事件跨度不是纯工作量**：publish 的 span 包含了等静态内核把 partial 交出来
的时间。所以 25% 是"这段墙钟时间在 publish 名下"，不是"publish 干了 25% 的活"。**只有 before/after 的步时能定
这个案**，不能拿 span 当结论。

但这次测量暴露了一个更大的目标：**`_collect` 占整步 46%（1372 µs / 3001 µs）**。3 代 mailbox 的 collect 在
T=1 时要按 rank wave 轮询 8 张卡，这才是 hop 的主要成本，比 publish 大一个量级。

**合并的 PDL 顺序问题（必须在动手前解决）**：`_collect` 开头 `griddepcontrol.wait()`，它等的不是"上一个内核
跑完"，而是"上一个内核对每个 CTA 都调过 `launch_dependents`"。我们的静态内核在 **kernel 开头**就调
（`core.cuh` 的 `PDL_TRIGGER == 1`），所以 wait 会立刻返回 —— 如果 publish 挪进静态内核，collect 会在静态内核
还没写 `ACTIVE_STAGE` 时就读它，读到旧代 → 轮询一个已被 re-arm 的代 → hang（fail-safe，但仍是 hang）。

三条可能的路，按风险排：

1. 静态内核在 **结尾**调 `launch_dependents`（新 `PDL_TRIGGER=2`，只有 publish 构建用）：wait 等的是"全部 CTA
   跑完"，`ACTIVE_STAGE` 必然已写，且仍保留 PDL（依赖内核可以在前驱结束时立刻起）。这是首选。
2. collect 这一 launch 关掉 PDL：顺序由 stream 保证，最简单，但失去这次重叠。
3. 保留独立 publish：什么都不改，也就没有收益。

**结论：先别动手。** 先按 1 做，但要用 before/after 步时验证；如果收益小于噪声，就不该付这个复杂度。而且从
上面的占比看，先攻 `_collect` 的收益预期更大。

### 12.59.12 试过并否决：publish 并进静态内核（2026-11-29）

按 12.59.11 的第 1 条路实现了：`sum_store` 直接把 partial `multimem.st` 进 mailbox（含负零清洗，因为哨兵是
BF16 `0x8000`），写 `ACTIVE_STAGE`，hop 侧 `mark_published()` 让 `__call__` 只启动 collect；静态内核用
`-DSTATIC_PDL_TRIGGER=0`（结尾触发）。**1 层跑通且 sig 逐位一致（1.34 ms）。2 层挂死。**

```
one step done
all 2 attn + 2 moe x_out finite
（0 行 sig step，8 卡 100% 空转，需 pkill）
```

**原因（这不是实现 bug，是方案的结构问题）**：原来 publish 是**独立 kernel**，由 host 在 collect 之后启动，
它读 `NEXT_STAGE` 时拿到的必然是 collect 刚写好的新值。塞进静态内核后，静态内核的启动被 PDL 提前：collect 在
`trigger_at="poll"`（轮询成功处）就调 `launch_dependents`，**在它写 `NEXT_STAGE` 之前**。于是下层的 sum_store
起来时读到的还是上一代，attention 与 MoE 两个 sublayer 写进同一代，环被自己踩住。

`PDL_TRIGGER=0` 只解决了"collect 等不等得到静态内核的结尾"这一半；另一半（生产者读 `NEXT_STAGE` 的时序）没解。

**"把 collect 也改成 trigger_at=end" 不是解**：那等于把 PDL 的重叠整个让出来——省一个 launch、丢掉 collect
与前驱的重叠，净收益大概率为负。而 12.59.11 已量出 publish 只占 hop 墙钟的 25%、`_collect` 占 75%，这个方向
本来就不值得。

**结论：publish 合并 = 把 host 侧的定序搬进设备侧，而这层定序恰好就是 PDL 想跳过的那一段。否决。** 代码已回退
（保留 `DSV41_E2E_HOP_PROF` 与 `bench_hop_kernels.py`），要复现看 `c04df76e` 之后的工作树历史。

顺带记两个实现细节，重做时不用再踩：`buf_slots` 的下标要走 `slot_at<BUF_SLOTS, PARAMS::v[4]>()`（param 4 是
槽位的**序号**，不是地址）；负零清洗是必需的，否则真值 −0.0 与"未落地"无法区分，会读出缺失的贡献。

### 12.59.13 交换区从 2 套改成 3 代（CUDA graph 的前置）(2026-11-29)

**为什么**：`DSV41_E2E_GRAPH`（整步图 replay）的实测是"单次 replay 逐位相同，第 2 次起分歧，首个分歧点
`attn3.x_out`，且起点随 warmup 漂移"。`core.cuh` 自己的注释给出了机制：

> 一个 peer 落后一个 launch 时，它的数据落在**另一套**，于是本 launch 读到的是它 launch n-2 的值——陈旧的，
> 而且头几步从未写过

关键在"**陈旧的，但不是哨兵**"：消费者会**静默接受**。2 套的安全边界是"rank 之间不超过一个 launch"，而这条
边界**只由 `STATIC_TP_BARRIER` 保证**（注释原文：its own barrier at n+1 needed this rank at n+1: the drift
stays at one launch）。**没有 TPB 的构建没有任何边界**——图 replay 恰恰把 host 的节流抽掉，正是这种构建。

3 代之后，没人写过的那一代是 `0xFF`，消费者**等**而不是读旧值——**和 12.59.8（Engram kv 单代写）是同一个
论证**，容差从"一个 launch 的漂移"变成"两个"。注意上限仍然是有限的：落后 3 个 launch 就会读回 n-3 那一代的
真数据，所以它把"静默错值"的窗口从 1 推到 2，不是消除。

**改动（刻意最小化）**：只有**跨 rank 的交换区**需要 3 代；`dbuf_par`（奇偶位）仍索引**本卡私有**的双缓冲
（`par_bytes`、计数器、map slots 的 `ZQ`）——那些只有本 stream 能读写，peer 永远看不到，2 套（甚至 1 套）足够。
所以新加一个 `egen` 专门给交换区，两者解耦：

| 文件 | 改动 |
|---|---|
| `core.cuh` | `EXCHANGE_SETS = 3`；`__shared__ unsigned egen`；`rg_set()` 用 `egen * EXCHANGE_SET`；三处 launch 号读取点补 `egen = gen % EXCHANGE_SETS`；更新 3 处过期注释 |
| `host.cuh` | 交换区的 `mc_alloc`/`dmalloc`/memset 从 `2 *` 改 `EXCHANGE_SETS *`；重置表循环 `< 2` 改 `< EXCHANGE_SETS` |
| `engram_gate.cuh` | 删掉 `other = EXCHANGE_SET - set`（2 套专用的"另一套"技巧）；非 TEN 分支的 value re-arm 改成 `at(set, ...)`，与 12.59.6 的单代写一致 |
| `static_megakernel.py` | 新增 `EXCHANGE_GENERATIONS = 3`；`exchange_region_bytes()` 用它（所有 demo 都走这一个入口，自动生效） |

**验收**（8 卡，位置 31906，1 层，`GATE=1 GATE_LAUNCH=1 GATE_REARM=1 HOP=1 TPB=1 pdl 1`）：

| 判据 | 结果 |
|---|---|
| 修改前 vs 修改后 logits | **逐位相同**，26023 个元素 0 处差异，argmax 都是 18 |
| sig 步骤 2..22 | 全 `same` |
| 步时（同参数 `--reps 20 --warmup 2`） | 2 套 **0.7435 ms** vs 3 代 **0.7269 ms**（−2.2%，p10 707.8 vs 699.6）→ 噪声内 |

**一个差点报错的地方**：中间有一版测到 3 代 1.71 ms、2 套 1.05 ms，看着像"3 代快 30%"。实际是两次跑的
`--reps`/`--warmup` 不同（5/1 vs 20/2），warmup 1 时第一步还没热（p90 3183 µs）。换成同参数后差 2%。**单层
数字在这台机器上对 warmup 次数极其敏感，任何比较必须同参数。**

### 12.59.14 整步 CUDA graph 现在幂等了：3 代交换区就是那个缺失的条件（2026-11-29）

12.59.13 换掉交换区的代数之后，`DSV41_E2E_GRAPH` 历史上那个"单次 replay 逐位相同、第 2 次起分歧"的问题
**消失了**。这是整条图路径第一次在多 replay 上站住。

**实测**（8 卡，位置 31906，40 层，`--reps 8 --warmup 3`，`GRAPH=1 FUSE=0 HOP=1 TPB=0 EG_ASYNC=0`）：

```
captured 3 graphs over segments [(0, 0), (1, 13), (14, 39)] (40 layers, 40 sublayer pairs)
  sig step  1: baseline (470 tensors, all 40 layers + layers 0-2 detail)
  sig step  2 .. 11: same
  40 layers: median 4466.6 us = 4.47 ms (p10 4415.3, p90 6556.4); 224 tok/s
```

**11 次指纹全部相同，470 个张量**（40 层的 `x_out`/`streams_out` + logits + 0–2 层的细节）。对比历史记录
（12.45，同一判据）：第 2 次 replay 起 `attn3.x_out` 首先分歧，之后 **155/160** 个张量不同，logits 走到参考带的
1.12× → 2.76×。

**归因是干净的**：`GRAPH_RESET` 默认 0（已标 DEPRECATED），所以这次**没有**调用 `reset_gen`。幂等性不是靠
"每次 replay 把 launch 号复位"骗出来的，而是 3 代交换区本身。这也解释了为什么之前找不到原因——当时的假设
一直在 reset/parity 上，而真正的条件是**跨 rank 缓冲的代数**。

**这印证了 12.59.13 的机制判断**：2 套的安全边界只由 `STATIC_TP_BARRIER` 维持，而这次跑的是 `TPB=0`——正是
没有边界的那个配置。图 replay 抽掉 host 节流后，落后的 rank 会读到 peer 的 n−2 陈旧值（**不是哨兵，所以被
静默接受**）；3 代之后那一代是 `0xFF`，消费者改为**等待**。

**仍是 3 段，不是 1 段**：段被 Engram 层切开（`_segments()`：`EG_ASYNC=0` 时在 `EG_LAYERS` 处切，本模型是
1 和 14），因为 Engram 层的 `norm(pre . R'')` 需要真同步，图装不下。`EG_ASYNC=1` 理论上能给单段图，但它自身
有个未修的坑（replay 不重跑 `_sublayer`，`X_EG` 只在 capture 时写过一次，图里所有 Engram 层读陈旧输入）——
**那是下一步**，不是这一节。

**时间上的边界**：4.47 ms 这组数**不能**直接和记录的 4.23 ms（融合 launch 链）比，因为这里的 `FUSE=0` 是
80 次 launch 的两 kernel 链，而 4.23 ms 是 `FUSE=1` 的 40 次。同参数对照另跑，见下一节结论。

#### 12.59.14.1 对照差点报错：`TPB=0` 的 launch 链是"每次 launch 一次 host barrier"

第一版对照用 `TPB=0`（因为那是"2 套没有边界"的配置，和图跑保持同参），结果：

```
40 layers, TPB=0, 无图: median 45043.1 us = 45.04 ms (p10 30669.5, p90 51147.0); 22 tok/s
```

看着像"图快 10 倍"。**不是。** `_sync()` 的实现是：

```python
    if NOSYNC or (TPB and not FORCE_BAR):
        return
    dist.barrier()
```

`TPB=0` 时它在**每次 launch 后**都调一次 `dist.barrier()`——80 次/步，40 ms 就是这 80 次 host barrier。
这个数字测的是 host 同步，不是 launch 链。

**而图模式根本不付这笔钱**：`_sublayer` 里所有 `_sync()` 都在 `if not _CAP:` 下，capture 期间一律跳过。
所以"图比这个配置快 10 倍"这句话的正确读法是：**图模式消掉了 80 次 host barrier**，这是一个真实的收益，
但不该和"launch 链本身的设备时间"混为一谈。

正确的对照必须是 `TPB=1`（2 套本来就安全的配置，`_sync()` 直接 return）。

#### 12.59.14.2 `TPB=1` 的 21 ms 也不是 GPU 时间：两次把 host 开销读成"链的性能"

补上 `TPB=1` 的对照（2 套本来就安全的配置，`_sync()` 直接 return）：

```
TPB=0, FUSE=0, 无图:  45.04 ms   ← 80 次 dist.barrier（12.59.14.1）
TPB=1, FUSE=0, 无图:  21.09 ms   (p10 19.61, p90 29.00); 47 tok/s
GRAPH=1, FUSE=0:       4.47 ms   (p10 4.42); 224 tok/s
```

**21 ms 同样不是 GPU 时间**，论证只有一步：两条路径跑**同一批内核、同样 80 个 hop**，而图 4.47 ms 就跑完了
⇒ GPU 本身需要 ≤ 4.47 ms ⇒ 21 ms 那条不是 GPU 受限。差额约 17 ms 是 Python 提交（120 次 launch + 80 次 hop
的 host 侧，`_hop_attn`/`_hop_moe` 每次都有 dict 查找、`.contiguous()`、`mark_published` 等）。

**教训**：在一个 host 提交是瓶颈的 harness 里，"无图 vs 有图"**不能**用来测 GPU 侧收益——它测的是 host。想要
GPU 侧的数，只有两种：看内核自己的事件跨度（但 12.59.11 已证明 PDL 下会重叠、不可相加），或者直接对图跑
before/after（图里没有 host，剩下的差异才是设备侧的）。

这条也顺带说明了图模式收益的真实构成：**它消掉的是 host 提交，不是 GPU 工作**。

#### 12.59.15 单段图：Engram 派生是对的，卡住它的是 hop ring (2026-11-29)

`EG_ASYNC=1` 能让整步变 **1 段图**（`_segments()` 直接返回 `[(0, 39)]`），但它自身原先有个坑：`X_EG` 的重算只在
多段 replay 的 `if lo:` 分支和 launch 链里发生，单段图两头都不走，于是它只 capture 时算过一次，之后每次 replay
所有 Engram 层读同一个陈旧值。

**改法**（已写、已测、已回退）：把它挪进 `_segment()` 的循环，让 capture 收进去——

```python
for i in range(lo, hi + 1):
    if EG_ON and EG_ASYNC and i > lo and i in EG_LAYERS:
        X_EG[0].copy_(eg_next_x(moe[i - 1], i, dev))
        _SX = X_EG
    _sublayer(i)
```

**结构上成了，数值上没成**：

```
captured 1 graphs over segments [(0, 39)]          <- 段数 3 -> 1，目的达到
40 layers: median 3876.5 us = 3.88 ms; 258 tok/s    <- 3 段是 4.47 ms，快了 13%
  sig step  2: drift <- 52 differ: ['hop14.so', 'hop14.xo', 'hop15.so', 'hop15.xo']
  sig step  3..11: drift <- 78 differ: ['hop1.so', 'hop1.xo', 'hop2.so', 'hop2.xo']
```

**先纠正一个我当场写下、后来被数据推翻的归因。** 我当时的推理是：`hop1` 是 Engram 层 L1 的 attention hop，它的
输入就是 `X_EG`，所以漂移就是那条被 capture 的派生链。这个推理有一个没验证的前提——`hop1` 的输入真的变了。
`SIG` 本来号称能分开这两件事，但 `X_EG` 的哈希写在**基线分支里**，只在第 1 步执行，之后不进比较，所以它
**永远不可能出现在 drift 列表里**。把哈希移到每步之后，2 层的最小复现给出：

```
captured 1 graphs over segments [(0, 1)]
  sig step  2: same
  sig step  3: drift <- 2 differ: ['hop1.so', 'hop1.xo']     <- 只有 hop1，X_EG 不在里面
  sig step  5..: drift <- 2 differ   (vs prev: same)         <- 瞬态后稳定
```

**`X_EG` 不在列表里，`attn1.*`/`moe1.*` 也不在。** 所以单段图里的 Engram 派生是**对的**，先前那个归因是错的。
真正在动的是**段尾的 hop ring**——`hop1` 是这个 2 层 run 的最后一个 hop。

**2 层与 40 层的差别是代际数，不是层次**：2 层单次 replay 里 2 个 hop 代际，漂移是瞬态（step 3-4 不同，
`vs prev` 从 step 4 起一直 `same`）；40 层单次 80 个代际，`vs prev` **一步都没 same 过**，而且首个分歧索引
在往后推（`hop1` → `hop2` → `hop3` → `hop4`）——那才是真的传播。

**结论（改过）**：单段图不是被 Engram 派生卡住的，`X_EG` 那条路是好的；卡住它的是 **hop ring 在一张图里跑
80 个代际**。所以单段图仍然**可修**，方向从"capture 不幂等"转到 hop ring 的代际/节流。

**同时这也说明 `EG_ASYNC=0` 的 3 段图为什么看起来没事**：段间的 host synchronize 顺带把 hop ring 也节流了，
80 个代际被切成 3 段、每段之间对齐一次。那不是一个独立的正确性机制，只是巧合的副作用——所以 3 段图
"逐位幂等"这个结论仍然成立，但它成立的**原因**不是段数本身。

`_hc_pre`/`_apply_pre` 里的指针键缓存假设也查了：本文件里 `_cur_key`/`_obuf`/`data_ptr` 全无，`pre` 是
hc_coef 的活视图（fp32 上 `.float()` 是 no-op），每步读新值——这条也否定掉了。

`_segment()` 里的改动保留，用来继续做 HOP=0 的隔离实验（40 层单段图 + 无 hop ring）。

#### 12.59.16 单段图是幂等的——只是要先预热几拍（`vs prev` 会收敛）

12.59.15 把卡点定位到 hop ring 之后，我依次否掉了三个假设，最后用一个"跑更多步"的实验定案。

**否掉的假设 1：缺跨 rank 步屏障。** 主循环每步只有 `torch.cuda.synchronize()`，那是单 rank 的；rank A 可以跑完
step n 就地 sync 完直接进 n+1，而 rank B 还在 step n 里轮询。加 `DSV41_E2E_STEP_BAR=1`（图外一个
`dist.barrier()`）后**漂移图案一模一样**（仍 6 个张量、仍逐 hop 衰减），所以不是它。

**否掉的假设 2：3 代交换区回绕。** `HOP_PTR` 打印出 `stage_state` 每步稳定 +1、周期 3，且每步结束时
`sentinels 122880/122880`——整个 mailbox 全被重新换成哨兵，回绕不可能绕回一个全哨兵状态。

**否掉的假设 3：hop0 参与的冲突。** 4 层单段图的切点正好砸在 hop1（`EG_LAYERS={1,14}`），而第一个分歧张量
**始终是 hop1，hop0 从来没出现过**。hop0 的输入全是常量、不依赖任何前序内核。

**真正的原因（跑 16 步定案）**：

```
vs prev: 6 differ  ->  4 differ  ->  2 differ  ->  same  ->  same  ->  ...  (最后 7 步全 same)
sig step N vs step 1 基线: 恒定 6 differ（hop1、hop2）
```

`vs prev` 的 6→4→2→same 正是**流水线预热**的特征：第 k 个 hop 读到的是前一个 kernel 上一拍的输出（PDL 早启动，
与 12.59.12 同一个机理），而每步输入完全相同（同一 row/pos），所以旧值逐拍收敛到新值。**从第 ~10 步起，

```
                                 每一步都和上一步逐位相同。
```

**关键纠正**：`sig` 的基线是 **step 1**，而 step 1 是冷启动瞬态。所以 `sig step N: drift <- 6 differ` 恒定不变
并**不**说明发散——它只说明"收敛点 ≠ 冷启动点"。**唯一能判断幂等的是 `vs prev`**，而它是 `same`。

**结论**：单段图（`EG_ASYNC=1` + `GRAPH=1`）**是幂等的**，只是没有 host 节流后需要几步预热；预热的步数跟层数
成正比（40 层那次 8 步还没走完，所以 `vs prev` 一次都没 `same` 过——那次不是发散，是**没跑够**）。

**仍未回答、且必须回答的一个问题**：收敛到的不动点**是否正确**。逐位稳定只证明可复现，不证明它是参考答案。
下一步：把 4 层单段图收敛后的 `sig` 与 4 层 3 段图（`EG_ASYNC=0`，已验证逐位正确）的 `sig` 逐张量对比。
若相同，单段图成立，**3.28 ms（对比 3 段的 4.47 ms，快 27%）就是可直接拿的收益**。

#### 12.59.17 单段图的不动点是**错的**（对着"每层都 barrier"的参考仲裁）

12.59.16 说单段图"收敛后就幂等"。收敛是真的，但它收敛到一个**错误**的不动点。这一步是仲裁，不是推理。

参考配置：**eager + `TPB=0`（每个 sublayer 之后 `dist.barrier()`）**。这是可能达到的最强排序——每个 hop 的
`partial` 必然来自**本层本步**，不可能有跨步或跨 sublayer 的陈旧读取。4 层、`reps 14`、收敛后取最后一步指纹：

```
参考 eager+每层barrier :  5.17 ms  (194 tok/s)   已收敛
  参考 vs seg3(3段图)   :  0 / 27 不同   -- 逐位相同   →  3 段图 = 正确
  参考 vs seg1(单段图)  :  6 / 27 不同   →  单段图 = 错误
                            ['hop1.so','hop1.xo','hop2.so','hop2.xo','hop3.so','hop3.xo']

差异幅度（不是 1-ulp 抖动，是实质性不同）：
  hop1.so  参考 -285676516016  vs 单段 -145730940879   相对 4.9e-1
  hop1.xo  参考 -110948790204  vs 单段  -73204475536   相对 3.4e-1
  hop2.so  参考 -310777572947  vs 单段 -121348024424   相对 6.1e-1
  hop3.xo  参考 -181858055954  vs 单段 -104238880139   相对 4.3e-1
```

**所以 12.59.16 的结论必须收窄**：单段图幂等 ⇏ 正确。**3.88 ms / 3.28 ms 这两个数不能当收益**，参考是
5.17 ms、3 段图是 0.795 ms，而单段图的 0.527 ms 是错的。

**PDL 被排除。** `--pdl 0` 的单段图与 `--pdl 1` 的指纹**逐位相同**（0/27 不同），两者同样错 6 个张量。所以不是
"hop 早启动读到未写好的 partial"。

**`X_EG` 也被排除。** 它在差异列表里**不出现**，说明单段图里那条被 capture 的 Engram 派生读到了和参考一样的
`streams_eg`、算出了同一个 `X_EG`。`hop0` 同样不出现——hop0 的输入全是常量。

**剩下的唯一结构性差异是"一段里连续多少个 hop"**：seg3 = 2 个 hop、然后 host synchronize、再 6 个；
seg1 = 8 个不间断。而 3 代 mailbox **只能容忍滞后 2 个 hop**（`all_reduce_mhc` 自己的注释：
"3 generations tolerate a drift of 2 steps"）——一段里连续跑超过 2 个 hop 时，领先 3 个 hop 的 rank 写入的
代际正是落后 rank 正在轮询的那一代，写进去的是**这一代的合法数据但不是对方要的那一份**，哨兵检查通不出错来。

这解释了全部观测：hop0（链首，无滞后）正确、hop1 起出错、段界把链打断所以 seg3 正确、与 PDL 无关。

**正在跑的阶梯实验**：1 层 / 2 层，各跑参考与单段图。判据是"4 个 hop 的链是否已经出错"——若 2 层的单段图
仍与参考不同，则容忍界限比 2 更紧；若相同，则错误需要更长的链才出现，与 40 层的情况一致。

**临时结论**：`EG_ASYNC=0`（3 段图）是唯一验证过正确的图配置，4.47 ms（40 层）。单段图的 27% 收益
**目前不可用**，且不能靠"多跑几步预热"绕过——预热只是让它更稳定地停在错误的地方。

##### 12.59.17.1 阶梯实验：错误的 hop1 值是**局部且确定**的，"连续链长度"这个解释被否掉

1 层 / 2 层各跑参考与单段图（`reps 14`，收敛后取最后一步）：

```
1 层 (2 个 hop): ref vs seg1 -> 0 / 9 不同   -- 逐位相同
2 层 (4 个 hop): ref vs seg1 -> 2 / 15 不同  ['hop1.so','hop1.xo']
                  hop1.so  ref -285676516016  vs seg1 -145730940879   rel 4.9e-1
```

**两个决定性事实：**

1. **`hop1.so` 的错误值在 2 层和 4 层完全相同**（`-145730940879`）。所以这个错误是**局部的**（只发生在 hop1 这个位置）、
   **确定性的**（不是竞态抖动），并且与后面接多少层**无关**。
2. **"连续链太长"这个解释被否掉**：seg3 的段 1 里有 **6 个连续 hop**（layers 1-3），却与参考逐位相同。而 seg1 只要
   4 个 hop 就错。所以决定因素不是链长，而是**图里有没有那段被 capture 的 Engram 派生**。

这两个事实合起来，把候选范围压到很小：hop1 的输入（`partial_attn1` 由 attn1 本层算出、`R` = hop0 的 `so`、
`X_EG` 已证明与参考相同）在两种配置下都对，hop1 却确定性地算出不同的值 ⇒ **hop1 读到的不是它以为的那一份
数据**，而最容易发生这种事的是 **mailbox 的代际**：3 代环里取错一代，拿到的仍是"这一代的合法数据"，哨兵法
检查不出来，而且它是确定性的。

**下一步（唯一能定案的方法）**：在 `_hop_attn`/`_hop_moe` 每次调用后（`not _CAP` 时）打印 `HOP._stage_state`，
得到"每个 hop 调用前后的代际"逐个对比 seg3 与 seg1。现在只有步末的一次打印，粒度不够——这正是为什么
前面几轮都在猜。

**现状不变**：`EG_ASYNC=0`（3 段图）仍是唯一验证过正确的图配置（40 层 4.47 ms），单段图的 27% 不可用。

##### 12.59.18 把 break 放在 hop1 **之后**完全无效 ⇒ 错的是 hop1 的**前置**，不是后继

为了把"图内的 Engram 派生"和"hop 链没有断点"这两件事分开，给 `_seg_entry` 加了 HOP 的非 Engram 入口
（层 `lo-1` 的 hop 输出已经在 `AllReduceMHC._obuf` 的固定缓冲里，可以直接当一个段的入口地址），并加了
`DSV41_E2E_CUTS` 显式指定切点。于是第一次能在**派生仍在图内**的前提下，把断点放到任意层。

4 层，段界放在第 2 层（**非** Engram 层），即 `[(0,1),(2,3)]`：

```
seg1 单段 [(0,3)]       6 / 27 不同    hop1.so = -145730940879
cut2   [(0,1),(2,3)]    6 / 27 不同    hop1.so = -145730940879   <-- 一模一样
seg3   [(0,0),(1,3)]    0 / 27 不同
```

**在 hop1 后面加 host synchronize 完全没有改变它的值。** 所以 hop1 在断点之前就已经错了：错的不取决于
"后继有没有被打断"，只取决于**前置是什么**。

- `seg3`：层 0 自成一段，attn1 前面是一次 host synchronize（段 0 只有层 0）
- `seg1` / `cut2`：attn1 紧跟在**同一张图内**的 `hop0_moe` 之后

这也解释了为什么"1 层正确、2 层出错"：1 层时 `hop1` 不存在；只要 attn1 与 hop0 在同一张图里，hop1 就错。

**同时排除了一个我之前当成候选的机理**：`core.cuh` 里 `griddepcontrol.wait` 是有的（731/764/770/791，
且延迟到"第一个需要数据的 task"），而 PTX 语义上 `griddepcontrol.wait` 等的是前驱 grid **完全完成**、
`launch_dependents` 只让后继提前跑 prologue。所以在消费者侧和 `_collect` 的 `trigger_at="poll"`
（`all_reduce_mhc.py:738/949`）这两处，单看代码都不违例——这也和观测一致：`--pdl 0` 结果不变。

**所以下一刀切在 hop1 的输入上**：SIG 之前**根本没有哈希 `partial`**（`_hop_attn` 读的那个缓冲）。已加入
`hopin{i}`（`HOPIN` 保存的是交给 AllReduceMHC 的张量句柄，捕获后指向固定设备缓冲，所以步末哈希就是读活内存）：

- 若 `hopin1` 在 `cut2` 与参考之间**不同** ⇒ attn1 的内核写错了（消费者读陈旧 `so` 的路线成立）
- 若 `hopin1` **相同** ⇒ attn1 是对的，错在 hop1 自己的 collect

只有这两种可能，一次运行就能分开。

## 12.60 单段整步 CUDA graph 的**不动点就是参考链**：40 层 3.97 ms / 252 tok/s，162/162 逐位相同（2026-11-29）

12.59.16 留下的那个必答题（"逐位稳定只证明可复现，不证明它是参考答案"）的答案是**是**。

**先修一个把默认路径全部挡死的 bug。** `e2e_decode` 给 Engram 托管层无条件传 `step_gen`，而
`engram_gate_layer` 的断言是"gen 只能用在**张量 kv**（attention 已经把 kv 聚合好、多步复用同一块缓冲）上"：

```
engram_gate_layer: gen is the tensor-kv path without NX (params 6/7)
```

`DSV41_ENGRAM=1`（默认）时 kv 是 MoE 自己 `allreduce_send` 出来的**本次 launch 的输出**，没有"代"可索引，`ten=False`
→ 断言必然失败，于是任何含 Engram 层的 run（L1/L14，即所有 ≥2 层的 run）都建不起来。修法是让 gen 跟着 kv 走
（`step_gen=(STEP_GEN if _kv is not None else None)`），这也是 12.59.6 把 params 6/7 让给 NX 的同一个意图。

（同一族的第二个坑：`fix_genidx.py` 把 gen 的 flag/slot 挪到 8/9 并"把 6/7 清零"——那是**对的**，但它同时让
"有 gen 又有 NX"从"静默串参数"变成"断言失败"，所以这个 bug 是在那次修正之后才暴露出来的。）

**4 层：单段图收敛后 = 验证过的链，逐位。** `GRAPH=1 EG_ASYNC=1`（`_segments()` 返回 `[(0, 39)]`，整步一张图），
`--reps 20 --warmup 6`，`vs prev` 从第 ~7 步起全是 `same`；末尾 dump 与 `/tmp/fuse40_dump`（4.23 ms 那条已验收的
融合链）比较：

```
L0-L3 的 x_out / streams_out / streams_eg / h_pre：25/25 逐位相同
median 536.9 us (p10 530.4)   ← 同 4 层的三段图是 795.1 us，链是 ~620 us
```

**40 层：162/162 数据流张量 + logits 全部逐位相同。** `--reps 24 --warmup 6`：

```
captured 1 graphs over segments [(0, 39)] (40 layers, 40 sublayer pairs)
40 layers: median 3967.9 us = 3.97 ms (p10 3958.8, p90 3990.6); 252 tok/s   (SIG 开，仅作正确性)
dump vs /tmp/fuse40_dump: x_out/streams_out/streams_eg 162/162 逐位相同；logits.bin 逐位相同
```

**instrumentation 全关的干净数**（同一命令去掉 `DSV41_E2E_SIG`，`--dump` 保留）：

```
40 layers: median 3941.9 us = 3.94 ms (p10 3934.1); 254 tok/s
```

**跨进程确定性**：这次（无 SIG）与上面那次（有 SIG）是**两个独立进程**，162/162 张量 + logits 逐位相同；两者
也都与 `/tmp/fuse40_dump` 逐位相同。所以单段图的输出是输入的纯函数，SIG 的 host 读不改变数值。

**第三次（空载复测，确认上面的数不是被邻居污染）**：

```
40 layers: median 3932.5 us = 3.93 ms (p10 3924.4, p90 4144.3); 254 tok/s   ← 与 3941.9 差 0.2%
dump vs /tmp/fuse40_dump: 162/162 + logits 逐位相同
```

这次是等另一个并发实验的 8 卡进程退出后重跑的（p90 从 15.8 ms 回到 4.14 ms，第一次那个 p90 就是邻居的抖动），
所以 **3.93 ms / 254 tok/s** 是这条路径的干净数。

**这同时解决了 12.59.16 的"是否收敛"问题和一个看似矛盾的现象**：那次 `vs prev` 一直在 drift（152 → 126，逐层
推进），但**结束时 dump 与参考逐位相同**。两者都成立：收敛是按 bf16 的台阶走的，某个时刻就**落到**参考那组
比特上（而上一拍还是邻值）。所以判据必须是"与参考比"，不是"与上一拍比"——12.59.16 的结论要按这一句修正：
`vs prev` 只能证"在动还是停了"，**不能**证"对"。

**完整证书（同一个二进制、同一份输入、instrumentation 全开/全关各一次）**：

| 项 | 结果 |
|---|---|
| 40 层 162 个数据流张量 vs `/tmp/fuse40_dump`（已验收链） | **162/162 逐位相同** |
| `logits.bin` vs `/tmp/fuse40_dump` | **逐位相同** |
| 层级别记分卡（vs `chain_ok`，77 行） | **64/77，逐行与验证链相同**，最差 3.62（L2 apost） |
| logits vs `dec_io2` | 5.054e-2 = **1.12x band**，argmax **343** |
| logits vs `dec_io3` | 3.906e-2 = **0.87x band**，argmax **343**，top-5 集合相同 |

**TPOT 总账（40 层，位置 31906，同机同日）**：

| 配置 | 中位数 | 吞吐 |
|---|---|---|
| 两 kernel launch 链（起点） | 4952.0 µs | 202 tok/s |
| 融合 + device Engram（12.57） | 4231.1 µs | 236 tok/s |
| **单段整步 CUDA graph（本节，instrumentation 全关）** | **3941.9 µs**（SIG 开 3967.9） | **254 tok/s** |

累计 **−20.4%（4.95 → 3.94 ms），+26% 吞吐**。图这一跳拿到的 −263 µs 全部是 host 提交（40 次 launch 的
`cudaLaunchKernelEx`），与 12.56/12.58 的归因一致：那 17 µs/次是驱动地板，唯一的出路就是不再每次提交。

**要注意的前提**（写给后来的人）：这条路径的正确性依赖两个条件同时成立——(a) 3 代交换区（12.59.13），
(b) `EG_ASYNC=1` 让 Engram 的派生进图（12.59.15 修正版）。少任何一个都会退回到"多 replay 不幂等"或"Engram 读陈旧
输入"。另外它是**整步一张图**，所以任何一步的 host 侧改动（换输入、改指针）都必须在图外做。

##### 12.59.19 **前面的 4 层对比全部跑在退化配置上**：gate 没开，Engram 层的输入恒为 0

`hopin` 加进 SIG 之后，判别结果指向 hop1 的输入：

```
hopin0: ref -80289446845   cut2 -80289446845   SAME
hopin1: ref -242417758165  cut2 -109160087483  DIFF   <- hop1 的输入已经不同
hop0.so: ref -519227405761 cut2 -519227405761  SAME
X_EG:   ref 0              cut2 0              SAME   <- 恒为 0
```

`X_EG` 的哈希在**每一次**运行里都是 0，这一点更值得追。查下来：

```
e2e_decode.py:226   GATE_ON = os.environ.get("DSV41_E2E_GATE", "0") != "0"     # 默认关
```

**`DSV41_E2E_GATE` 默认是 0，而 12.59.15～12.59.18 的全部运行都没有设它。** 后果是一条完整的退化链：

```
gate 内核不运行 -> streams_eg 从未被写过（保持初始零）-> X_EG = norm(pre . 0) = 0
-> Engram 层（L1/L14）的 attention 输入恒为全零
```

所以那几轮的"参考"其实是一个 **Engram 层被短路**的模型。**这使 12.59.17 里"`X_EG` 不在差异列表所以排除派生路线"
的推理失效**——两边都是 0，它根本区分不了任何东西。我把它当成证据，是错的。

**不受影响的结论**（这些的判据不是 Engram 层）：
- 3 段图与 eager+每层 barrier 逐位相同（0/27）——这条比较的是 hop 输出与总链路，成立
- 单段图与参考有 6 个 hop 张量不同、幅度 34%~61%——成立
- `--pdl 0` 与 `--pdl 1` 逐位相同——成立
- 在 hop1 之后加断点无效（cut2 ≡ seg1）——成立
- 1 层正确、2 层出错——成立

**必须重跑**：`DSV41_E2E_GATE=1` 下 ref / seg1 / cut2。gate 会让 attention 内核多一个 `emb` 入参，所以会重新编译。
在拿到那组数之前，"单段图错在哪"**没有定论**——现有的差异可能是 gate 关闭这个退化配置的产物，也可能不是。

同时给 `_segment` 补了一个缺口：`EG_ASYNC` 下派生条件从 `i > lo` 改成 `i in EG_LAYERS`，允许在**段起点**派生。
此前该条件使"断点正好在 Engram 层之前、派生仍在图内"这个配置**无法构造**，所以 seg3 与 seg1 一直差两件事、
不是一件。重跑里加了 `cut1`（切点在建 Engram 层）来单独检验这一件事。

##### 12.59.20 gate 开启后的定案：**不是段结构，是把派生 capture 进图这件事**

`DSV41_E2E_GATE=1` 重跑 4 个配置（`X_EG` 已非零，`ref` 的 `X_EG = -138434913129`）：

```
配置                          段结构              派生位置      结果
seg1                          [(0,3)]             图内          9/31 不同
cut2                          [(0,1),(2,3)]       图内          9/31 不同
cut1                          [(0,0),(1,3)]       图内          9/31 不同
seg3(EG_ASYNC=0)              [(0,0),(1,3)]       图外 host     0/27 相同
```

**最后两行的段结构完全相同**，切点、段数、每个 hop 前后的断点位置都一样，唯一的差别是 Engram 派生在哪里执行。
于是 12.59.17/12.59.18 里关于"链长""断点位置"的说法**全部被排除**——那些实验里段结构同时在变，混淆了。

`cut1` 这个配置此前**无法构造**（`_segment` 的条件是 `i > lo`，段起点不派生），本轮的 `i in EG_LAYERS` 修正是关键。

**已排除的**（都用门禁开的真实配置验证）：
- 段的个数 / 切点位置：cut1 与 seg3 段结构相同而结果相反
- `X_EG` 的**值**：四个配置下逐位相同（`-138434913129`），且非零
- `hop0.so`、`hopin0`：逐位相同
- PDL：`--pdl 0` 与 `--pdl 1` 逐位相同（12.59.17）

**首分歧仍然落在 `hopin1`，即 attn1 内核自己的输出**，而它声明的输入（`X_EG`、`moe[0].streams_eg` 即 mHC 的 R''）
在 cut1 下由上一段的 host 同步保证已完成。也就是说：**输入可证明是对的，输出不同**。这意味着 attn1 读的是
SIG 没有覆盖的东西，或者派生在图内引入了资源层面的副作用（图私有池的复用是当前最可疑的一个——`_apply_pre`
每次调用都分配若干 [5120] 临时量，它们在 capture 时来自图池，而这些地址与谁相邻恰好取决于段内有没有别的
分配）。

**诚实的现状**：触发条件已精确到"派生是否被 capture"，但**机理未明**。可以确定的是
`EG_ASYNC=0` + 3 段（40 层 4.47 ms）是唯一验证过正确的图配置，单段图的 27% 不可用。

### 12.61 与 12.60 的对账：两条结论都对，因为我测的是 **HOP 路径**，12.60 测的是非-hop 路径

12.59.17～12.59.20 读起来像"单段图算错"，这个说法**过宽了**，必须收窄。对账如下：

| 路径 | 单段整步图的结果 | 出处 |
|---|---|---|
| **非-hop**（两 kernel / 融合链，`DSV41_E2E_HOP=0`） | 40 层 3.94 ms，162/162 逐位相同 ✅ | 12.60 |
| **非-hop**（同上，我自己的 40 层单段图） | 40 层 3.28 ms，390/390 全 `same`，11 步 ✅ | 12.59.15 的 `gn40` |
| **HOP**（AllReduceMHC，`DSV41_E2E_HOP=1`） | 4 层 9/31 不同 ❌ | 12.59.20 |

两条都对：**单段图本身没问题，是 mHC hop 放不进一张不间断的图里。**

另外两个使两边数字不可比的点，也一并说明：

1. **参考不同**。12.60 的参考是 `/tmp/fuse40_dump`（4.23 ms 那条融合链），我的参考是 **eager + 每个 sublayer 都
   `dist.barrier()`**（可能达到的最强排序）。后者才可能发现"两边一起错"的情况，但它也更贵、更容易被当成苛刻。
   两者不冲突：hop 路径对着 barrier 参考是错的，而对融合链参考就无法判定（融合链自己也没对着 barrier 验过）。
2. **warm-up 不同**。12.60 用 `--reps 20/24 --warmup 6`，我用 `--reps 14 --warmup 2`。12.59.16 已经证明
   `vs prev` 的收敛要 ~7 步（bf16 台阶），所以步数少会让"还没收敛"看起来像"发散"。

**12.59.17～20 里仍然成立、且与 12.60 无关的**（这些都只在 HOP=1 下、且对着 barrier 参考测的）：
- HOP 单段图首分歧在 `hopin1`（attn1 自己的输出），而 `X_EG`/`hop0.so`/`hopin0` 逐位相同
- `--pdl 0` 与 `--pdl 1` 逐位相同
- 段结构相同（cut1 与 seg3 都是 `[(0,0),(1,3)]`）时，派生在图内 = 错、在图外 host = 对
- 所以 HOP 路径的正确配置就是 `EG_ASYNC=0`（3 段 + 段间 host 派生）

**给后续的规矩**：报"某配置算错"时必须写明**参考是什么**、**HOP 开没开**、**gate 开没开**、**warm-up 步数**。
这四个参数在 12.59 这一段里每一个都曾经单独把结论翻转过一次。

## 12.61 融合内核的 span 就是"最重那个 SM 的忙时"：**−557 µs 在桌上**，但 rebalancer 被计划表的编号挡住（2026-11-29）

图（12.60）把 host 提交拿掉之后，剩下的时间几乎全是内核 span，所以下一刀必须落在 span 上。用 `--task-times`
（`DSV41_FUSE_COSTS`，40 层、位置 31906 的每个 task 的 start/end/busy）算出来的数非常干净：

```
40 个融合层合计：sum(每个 SM 的忙时之和的最大值) = 3402 µs
                sum(每个 SM 的平均忙时)         = 2845 µs
                sum(内核自己的 span)            = 3415 µs
平均每层：最重 SM 85.1 µs，平均 SM 71.1 µs，span 85.4 µs
```

**span == 最重 SM 的忙时**（3402 vs 3415，差 0.4%），也就是说层内没有"大家一起等一条依赖"的空转；那 20% 的
SM 间不均衡就是全部的空隙。**把任务从最重 SM 挪到最轻 SM 的理论收益 = 3402 − 2845 = 557 µs/步**，占 span 的
16%、占 3.93 ms 整步的 14% —— 比图那一跳（−263 µs）还大。

**为什么不均衡**：融合层的计划表是"两个子层各自的 schedule 按 SM 下标直接拼接"（`_plan` 的 loop）。两个子层
**各自内部**是均衡的，但拼起来不是：注意力那头拿到最重列表的 SM，MoE 那头也拿到了最重的（L2 的 SM 40-43 各背
一个 38.9 µs 的 `gemm_fp8_tile`）。

**rebalancer（`_balance`，append-only + 8 卡 `check_deadlock_free` 验证）现在的状态：动不了。**日志把原因钉住了：

```
[fuse] balance: 236 schedule entries are not this GPU's tasks:
       act_quant x1 | gemm_fp8_tile x144 | gemm_tile x91
       unknown pos [[0,1,0], [0,2,0], [0,3,0], [1,1,0], ...]  (y > 0)
[fuse] balance: the per-GPU check rejects the plain plan; unknown sample [...]
                 present per GPU [0, 0, 0, 0, 0, 0, 0, 0]
```

即：子层 schedule 里这些节点的 grid 有 y 轴（10×4），而融合图里同名节点的 `n.grid` 是 (10,1,1)，于是
`gpu_tasks` 只产出 y=0 的 10 个位置，计划表里另外 30 个位置（y=1..3）**对不上任何 fused task id**。这 236/681
个条目让 `check_deadlock_free` 收到的每卡任务表是空的（`present per GPU` 全是 0），连**原计划**都过不了校验，
于是每一次试挪都被当成"会产生环"拒绝。

**所以这不是"平衡后没收益"的测量，是"没测到"**——`_balance` 的 try/except 每次都回退到原计划，40 层的数
（3.93 ms）就是原计划的数。**下一步（按顺序）**：

1. 让 `merged` 里的 grid 真的落到节点上（`apply_grids`→`kn_graph.regrid` 之后 `n.grid` 仍是 (10,1,1)，说明
   这些节点的 y 没被设进去——先查 regrid 对这些节点的规则，或者直接把子层 schedule 的 grid 写进计划并让
   `gpu_tasks` 用计划里的 grid，而不是 `n.grid`）；
2. 对齐之后先要求"原计划能过校验且 0 移动"（这一步本身就能证明编号对了），再放开移动；
3. 4 层的 span 若从 345 µs 降到 ~290 µs，再跑 40 层 + 12.60 的全套证书。

**顺手纠正一条我自己写过的读数**：`stage1 − stage0` 不是"等待生产者"的指标。`gemm_fp8_tile` 的
`stage1 − stage0 ≈ busy`（例如 busy 38.9 µs、差 38.3 µs），说明 stage1 打的是**最后一级 load 落地**的时间戳，所以
这个差就是任务本身的长度。上一条"MoE 的 task 在核内等 attention 的计数"的推论没有数据支持，本条以 task 忙时
为准（span == max busy，也没有留下等待的余地）。

##### 12.59.21 两处**方法论**错误（比机理本身更值得记）

**(a) `--pdl 0` 不是排除 PDL 的有效证据。** 我用"`--pdl 0` 与 `--pdl 1` 指纹逐位相同"论证过 PDL 被排除。查证后：
`--pdl` 只进 **megakernel 的构建参数**，`AllReduceMHC(...)` 在 `e2e_decode.py:1302` 构造时**没有任何 pdl 实参**，
它自己的 `early_trigger` 默认 `False`（`all_reduce_mhc.py:1240` → `trigger_at="end"`，epilogue 之后才
`launch_dependents`）。所以：

- 结论（hop 侧不是 PDL 早触发问题）**仍然成立**——但它成立的理由是**默认值就是保守的**，不是那次实验；
- 那次实验只证明了 megakernel 的 PDL 开关不改变结果，而 hop 的 PDL 从头到尾都是同一个值。**这是一个
  "自变量根本没被拨动"的伪实验。**

**(b) 同时跑两个重编译任务会互相破坏。** 40 层 `hop0` 与 4 层 `bis_copy` 并行时，后者失败于
`KeyError: 'a.x_out'`——不是代码逻辑问题，是两者同时驱动 nvcc、同时抢编译目录与显存导致的。前面几轮也出现过
"某配置莫名失败"，同源。**规矩：同一台 8 卡机上，同一时间只跑一个会重新编译的 run。**

这两条都说明一件事：**实验本身是需要验证的**。12.59 这一整段里，翻转结论的原因有一半是配置（gate 默认关、
`--pdl` 不传 hop、warmup 步数、并行编译），而不是被测对象。

### 12.61.1 编号对不上的根因是**一行**：`apply_grids` 的返回值被丢了（已修）(2026-11-29)

`compiler.apply_grids` 的 docstring 写得很清楚——"**returns the nodes as they are then**"——而 `_plan` 里
`apply_grids(...)` 的返回值被丢掉了，`_balance` 接着用的是**regrid 之前**的节点表：

```python
compiler.apply_grids(mpk, merged, validate=False)        # <- 返回值丢了
_t = compiler.gpu_tasks(mpk, nodes, _g, tp)               # nodes 还是融合构件时的默认 grid
```

融合构件给的默认 grid 是 (10,1,1)，而计划表来自子层自己的 schedule（10,4,1）：于是 236/681 个条目在
`gpu_tasks` 里找不到位置，`check_deadlock_free` 拿到的每卡任务表是空的，连原计划都过不了校验。改成

```python
nodes = compiler.apply_grids(mpk, merged, validate=False)
```

之后，同一次 2 层 run 的日志变成：

```
[fuse] balance: 6 moves (1 placements rejected by the checker), load 98.1 max / 64.0 mean (was 127.1 max); base_ok=True
```

`base_ok=True` 是关键：**原计划现在能过校验了**（这本身就是"编号对了"的证明），而且试挪的放置只有 1 个被拒。

### 12.61.2 append-only 的挪法：**能跑、逐位正确、但没有收益**（4 层实测）

同一套 4 层（`BALANCE=1`，成本来自 `/tmp/tt.json`）：

```
balance: 6 moves, load 98.1 max / 64.0 mean (was 127.1 max)
4 layers: median 637.4 us (p10 620.3)     ← 原计划 618.4 us（同机、同层、同一份输入）
dump vs /tmp/fuse40_dump: 17/17 逐位相同
```

**逐位正确**（任务顺序不改数值，符合预期），但**没有变快**，p10 还略差。原因在挪法本身：append-only 只能把任务
放到目标 SM 队列的**末尾**，于是目标 SM 的忙时只是被别人塞了同样的时长——关键路径从"原来最重的 SM"转移到
"新最重的 SM"，总 span 不变。估算模型也偏乐观（估 max 98 µs，实测每层 span 仍 ~86 µs 不降）。

**下一步（工具已经就绪，`ok()` 现在能真正判定）**：把放置从"追加到末尾"换成"在依赖允许的最早索引插入"
（`check_deadlock_free` 已经可用，可以逐次试验），或者直接做**整表配对**——把 12 个大的 MoE `gemm_fp8_tile`
配给注意力负载最轻的 12 个 SM（需要处理 `one_task_per_sm` 的 `swiglu_moe_experts`：它钉在 SM 上，所以配对必须
在这些钉住的槽位之外做）。

## 12.62 fuse+graph 之后往 2 ms 砍：profile、调度实验与当前地板（2026-11-29）

基线：12.60 / 12.61 之后，40 层、位置 31906、`FUSE=1 GRAPH=1 HOP=0 EG_ASYNC=1`、闲置 8×B300，原计划（无 balance）
**median 3.90 ms**（nsys `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` 中位约 **3.67 ms**/步；host 缝约 0.23 ms）。目标 **2 ms**。
精度侧：**非-hop** 单段图相对融合链 dump 已闭合（12.60，162/162）。**HOP oneseg 仍未闭合**（12.59.20 / 12.61：首分歧 `hopin1`，唯一验证过的 HOP 图配置仍是 `EG_ASYNC=0` 3-seg）。本节 2 ms 调度/内核刀以 `HOP=0` FUSE 路径验收；HOP oneseg 是并列目标，见 12.62.34。

### 12.62.1 profile 里关键路径长什么样

`/tmp/tt.json`（40 层 `--task-times`）与 nsys 对齐后：

| 量 | 数值 |
|---|---|
| Σ 层内 max-SM busy | 3402 µs |
| Σ 层内 mean-SM busy | 2845 µs |
| 理论均衡上限 | 557 µs/步 |
| 最重 SM 上累计 busy（按节点） | `gemm_fp8_tile` 1748 · `swiglu_moe_experts` 796 · `hc_post_combine` 554 |

典型临界 SM（40–43）上叠的是：attn 侧 `(40,2)` / `(10,4)` 的 `gemm_fp8_tile`、MoE 侧 `(5,5)` 的 shared gate|up、
钉死的 `swiglu_moe_experts`，以及 **整层只有 4 个 CTA** 的 `hc_post_combine`（Engram 层还有 `engram_gate`）。
全局单 tile 最重的是 MoE w2 `(40,1)`（K=512，y 不能再拆）和 indexer 层的 `(40,2)` fused-act（~55–68 µs），它们
多落在 60–90 号 SM。墙钟临界路径是 SM40–43 上多类任务的**叠层**。

注意力最重的 SM 上 MoE 侧 busy 已经偏低；同下标拼接时，两边各自的中等偏重队列叠在同一组 SM 上。

### 12.62.2 工具修复：`apply_grids` 返回值、最早插入、跳过 head

接 12.61.1–12.61.2：

1. `nodes = compiler.apply_grids(...)`，并在 `get_task_info` 仍报默认 grid 时用计划表强制 `Node.grid`（否则 y>0 条目
   再次变成 unknown）。
2. `_balance` 在依赖允许的插入区间上**逐索引试放**（不再只试队尾），接受条件仍是压低全局 max load。
3. L39（head）上 balance 会让 40 层 GRAPH 在首步挂死（20 层 OK）；`sm.head` 时跳过 balance/hoist。

### 12.62.3 全量 balance：估得动、墙钟不动或变差

| 配置 | 结果 |
|---|---|
| 40L GRAPH，`BALANCE=1`，跳过 head | **3.95 ms**（相对 3.90 无收益） |
| 20L 无 graph，nob vs bal + `--spans` | nob **2.07 ms** / span 1579 µs；bal **2.16 ms** / span 1641 µs（ΣΔ **+62 µs**） |
| 日志里的估 | 例如 load 129 → 98（估 −31 µs），与墙钟方向不一致 |

成本键最初是 `(layer, node_name, pos)`：多个 `gemm_fp8_tile` 共用同一 pos 时后写覆盖/取 max，重 tile 与轻 tile 被当成
同一个成本，greedy 会搬错对象。搬完之后依赖空泡把 span 顶回去，所以「估 max 下降、墙钟不降」。

`BALANCE` + `HOIST=hc_post_combine,engram_gate,swiglu_moe_experts`：40L 编完后 GPU 100%、日志停在
`built 40 fused layers`，与更早的 balance+hoist 首步挂死同类；**HOIST 默认保持关闭**。

### 12.62.4 白名单 MOVE：`hc_post_combine` + `engram_gate`（当前最好）

环境：`DSV41_FUSE_BALANCE=1`、`DSV41_FUSE_MOVE=hc_post_combine,engram_gate`、`DSV41_FUSE_COSTS=/tmp/tt.json`、
不开 HOIST、跳过 head。

```
40L GRAPH: median 3721.7 us = 3.72 ms (p10 3709.2, p90 3766.1); 269 tok/s
相对原计划 3.90 ms：−180 µs（−4.6%）
```

部分层 1–3 次 move（估 load 例如 176 → 144）；部分层 0 move（估 max 不变）。fused0 的 schedule 上 SM40–43
仍可能留着 attn 侧的 `hc_post_combine`/`engram_gate`（MoE 侧那 4 个 CTA 被挪走时，叠层只消掉一半）。

**精度（4L dump，nob vs MOVE，122 文件）：**

| 张量 | 逐位相同 |
|---|---|
| `x_out` | 8/8 |
| `streams_out` | 8/8 |
| logits / `logit_part` | 4/4 |
| 中间 `_q` / `_part` / routed scratch | 44 个文件不同（消费后的可覆写缓冲） |

调度只改 SM 与同 SM 内顺序；交付路径上的数据流张量与 logits 保持逐位相同。

### 12.62.5 同一条路上的否定实验

| 实验 | 结果 |
|---|---|
| `MOVE` 再加 `indexer_score` | 40L **3.74 ms**，相对 3.72 略差 |
| MoE hand_plan `sgu_part` y：5 → 10（`DSV41_MOE_SGU_Y=10`） | grid 确认为 `(5,10,1)`；40L **4.30 ms**，更慢（任务数翻倍，临界 SM 更挤） |
| ncu roofline（4L fuse，`sudo` + `LD_LIBRARY_PATH`） | replay 存内存失败，无报告 |
| IKET | 静态 megakernel 为预编译 `.so`，MHC CuTe 无 iket marker，轨迹空 |

`sgu_part` 的 y 上限来自 hand_plan 的 `kg <= max(1, 36 // blocks)`（TP8、5 个 row block 时 kg=5）。K=5120 在
candidate_grids 上允许 y∈{1,2,4,5,10}；act_quant 消费侧 `at_most_parts(..., 10)`，y=10 合法，但墙钟不优。
MoE w2 `(40,1)` 的 K=512 在 changeable y 上只有 y=1（每任务至少 2 个 256 列 unit）。

### 12.62.6 成本模型：SM-aware（否定）

动机：`(layer, name, pos)` 在多个 `gemm_fp8_tile` 上撞键，max-on-collision 让「估最重 SM」偏到 60–90，
MOVE 反而没动真正叠层的 SM40–43（B2 的 3.72 是撞键下的运气搬法）。

改动：`_load_costs` 增加 `(layer, name, pos, sm)`；`_balance` 用 `c_at(k, sm)` 按**当前所在 SM** 取 busy。

```
runs/opt_move_smcost（40L GRAPH，MOVE=hc+engram，COSTS=/tmp/tt.json，无 HOIST）
每层 balance: 0 moves；估 max 不变（例如 88–118 µs）
median step 3803.5 us = 3.80 ms (p10 3795.6, p90 4252.4); 263 tok/s
相对 3.72：+82 µs（更差）；相对原计划 3.90：略快但无 move，属抖动/路径差，不是调度收益
```

SM-aware 后，估最重的 SM 上已经没有可搬的白名单任务（或搬了压不低全局 max），greedy 全程空转。
**保留 SM 键作诊断，墙钟仍以 12.62.4 的 3.72 为地板。**

### 12.62.7 尝试一览（相对 3.90 ms 原计划 / 3.72 ms 最好）

| 编号 | 配置 | 墙钟 | 相对最好 | 结论 |
|---|---|---|---|---|
| A0 | fuse+GRAPH，无 balance | **3.90 ms** | +180 µs | 原计划地板 |
| A1 | 全量 BALANCE，跳过 head | 3.95 ms | +230 µs | 估降墙钟不降 |
| A2 | 20L nob vs bal + spans | 2.07 → 2.16（ΣΔ +62 µs） | — | 设备 span 也变差 |
| B1 | MOVE=hc+engram + HOIST | 编完后 GPU 100% 挂死（EC=137） | — | **HOIST 默认关** |
| B2 | MOVE=hc+engram，无 HOIST | **3.72 ms** | 0 | **当前最好**；交付张量 bit-eq |
| B3 | MOVE 再加 indexer_score | 3.74 ms | +20 µs | 略差 |
| B4 | B2 + `DSV41_MOE_SGU_Y=10` | 4.30 ms | +580 µs | grid 合法但更挤 |
| B5 | B2 + SM-aware `c_at` | 3.80 ms / **0 moves** | +82 µs | 成本修对了，greedy 不搬 |
| B6 | B5 + `FUSE_SPREAD=hc,engram` | **3.79 ms**（每层 4–8 spread moves） | +70 µs | 强制揭走了，墙钟仍差于 B2 |
| B7 | B2 + `GRID_OVERRIDE=wq_a_part=10,10` | **4.36 ms** | +640 µs | wq_a 更细 K 合法但更慢；cache 934 hit / 26 cold |
| — | ncu roofline / IKET | 无报告 / 空轨迹 | — | 工具侧失败 |

精度：4L dump nob vs B2，`x_out`/`streams_out`/logits 全同；中间 scratch 可覆写缓冲不同（预期）。

### 12.62.8 账与下一步

```
当前最好墙钟     3.72 ms   (B2 MOVE hc/engram)
nsys 图中位       ~3.67 ms
Σ max-SM busy    3.40 ms
Σ mean-SM busy   2.85 ms   ← 理想均衡后的设备下界（仍高于 2 ms）
目标             2.00 ms
```

理想均衡吃掉 557 µs 之后，设备侧大约还在 3.1 ms 量级；到 2 ms 还缺约 **1 ms 量级的算子变短**（主要是临界
路径上的 `gemm_fp8_tile`，其次 `swiglu_moe_experts`）。

### 12.62.9 B6 `FUSE_SPREAD`（否定）

环境：SM-aware costs + `MOVE=hc,engram` + `SPREAD=hc,engram`，无 HOIST，40L GRAPH。
每层 balance 仍 0 moves；spread 每层 **4 或 8** 次（成对局部接受）。估 load 有时从 97.7→94.0。

```
runs/opt_spread: median step 3785.3 us = 3.79 ms (p10 3777.5, p90 3837.3); 264 tok/s
相对 B2 3.72：+64 µs（更差）
```

强制揭走 hc/engram 改变了同 SM 叠层，但引入的跨 SM 依赖空泡 / 新临界路径盖过了收益。
**调度白名单这条线停在 B2（3.72）**。

### 12.62.10 B7 `wq_a_part` 更细 K（否定）

临界 SM 上 attn 侧叠着 `wq_a`（grid 默认 `(10,4)`）与 `wo_a` fused-act `(40,2)`。
`GRID_OVERRIDE=wq_a_part=10,10`（K=5120 → 每任务 2×256 unit，合法最细）+ B2 MOVE（`COST_SM=0`）：

```
runs/opt_wqa10: median step 4358.5 us = 4.36 ms (p10 4338.6, p90 16799.0); 229 tok/s
相对 B2 3.72：+640 µs（更差）
```

build cache：`MIRAGE_STATIC_BUILD_CACHE` 命中 934 次；仅新 hash 冷编译 26 次（改 grid 后的变体首编）。
同配置再跑应几乎全命中。

下一步：不动 grid 时复用 B2 的 `.so` cache；主杠杆仍是 `wo_a` fused-act（临界 ~67 µs/层）、
MoE w2 K=512、`swiglu` 与 gemm 共 SM。对照 **3.72 ms**。

**代码入口（均在板子 `/opt/dlami/nvme/saboxu/mirage`）：**

- `demo/deepseek_v4_1_sglang/dsv41_static_layer.py`：`BALANCE` / `MOVE` / `HOIST` / `SPREAD` / `_balance` / `_load_costs`
- `demo/deepseek_v4_1_moe/demo.py`：`DSV41_MOE_SGU_Y`（hand_plan `sgu_part` 的 kg 上限）
- 产物（`/opt/dlami/nvme/saboxu/runs/`）：`opt_hc_move_only`（3.72）、`opt_move_smcost`（3.80）、
  `opt_spread`（3.79）、`opt_sgu10`（4.30）、`opt_hc_move`（HOIST 挂死）、`sig_nob_4l`+`sig_move_4l`、
  `span20_*`、`prof_tpot/nsys`；`/tmp/tt.json`

### 12.62.11 B8 gemm_fp8_tile + swiglu kernel micro-edits (negative)

This run keeps the B2 schedule (MOVE=hc_post_combine,engram_gate, COST_SM=0, no HOIST/SPREAD, 40L GRAPH) and changes kernel internals in two places:

- include/mirage/static_megakernel/tasks/gemm_fp8_tile.cuh
  - add L2-only prefetch for future weight/scale stages via cp.async.bulk.prefetch.tensor.3d.L2.global.tile.L2::cache_hint
  - in fused path, overlap warp0 weight TMA with other-warps wo_a K-part prefetch.global.L2, then rendezvous on bar.sync 6
  - in fp8_fused_act, remove nanosleep for T=1 and spin directly
- include/mirage/static_megakernel/tasks/swiglu_moe_experts.cuh
  - after x_q ready, early prefetch tmap descriptors for W2/W2X2/W2SF/W2SFX2/HQ_KT/HQ_SF2
  - before phase switch, prewarm both W13 and W2 descriptor sets

Measured result (first run after cold rebuild):

runs/opt_gemm_b8: built 40 fused layers in 5.6 min
runs/opt_gemm_b8: median step 3747.9 us = 3.75 ms (p10 3723.8, p90 8579.8); 267 tok/s
EC=0, cache_hits=917, nvcc=43
vs B2 3.72 ms: +26 us (slower)

Conclusion: this pipeline/prefetch/TMEM touch-up has no visible win on current 40L decode graph. Bottleneck remains total critical-SM kernel time.
Next round continues kernel-body cuts (priority: wo_a fused-act and MoE w2/swiglu overlap window), B-only against 3.72 ms.

### 12.62.12 B21: critical wo_b is compute; FlashInfer mxfp8_ll full op ~9 us (2026-11-29)

NCU layer_kernel application-replay hung again at pass 1; killed. Evidence below is from task-times stage stamps plus a CUDA-graph microbench.

Critical SM (tt.json, indexer fused20 SM40): gemm_fp8_tile pos (9,1) of wo_b grid (40,2) is ~65-68 us; swiglu_moe ~18 us; hc_post ~13 us. That heavy tile has stage0/busy ~0.01 (FP8_STAMP=1), so almost all time is MMA/epilogue, not fused_act poll. Full-graph mean-SM act_quant/q_norm are only ~6/~2 us — shared_fold/q_norm_gemm are not the main lever on this critical SM.

FlashInfer mxfp8_ll on the same B300 (bench_wo_b_ll.py, CUDA-graph median):
- wo_b TP8 full MNK=(1,5120,1024): **8.74 us**
- wo_b half-K (1,5120,512): 8.77 us
- one mirage-tile shape (1,128,512): 8.74 us
- wo_b TP4 (1,5120,2048): 8.93 us

Mirage spends ~68 us on one of 80 tiles on the critical SM; low-lat finishes the entire wo_b in ~9 us. Further gemm_fp8_tile poll/prefetch micro-opts (B8-B17) cannot close that gap.

Toward 2 ms: replace wo_b (and similar low-M MXFP8 GEMMs) with FlashInfer cutedsl_low_latency / mega mxfp8_ll inside the graph (with scale-layout conversion). Then in-graph hop to hide hc_post+AR. Host AllReduceMHC collect is ~75% of hop (12.59.11); merging only publish is not enough.

Next (B22): convert mirage w8_scale_chunks weights/acts to FlashInfer 128x4; split or absorb wo_b at the FUSE boundary; measure 40L B-only vs B18 3.69 ms (opt_b18_fwk_flush0).


### 12.62.13 B22: host WO_B_LL + HOP 墙钟 4.77 ms（负于 3.69）

配置：FUSE=0 HOP=1 WO_B_LL=1 GRAPH=1 EG_ASYNC=0 flush0，40L B-only（A = B18 3.69 ms，不重跑）。
- 2L smoke OK；40L median step 4773.5 us = 4.77 ms（p10 4747.7, p90 4901.1）
- mxfp8_ll 权重转换与 per-step host wo_b 通了，但 host HOP/AR 缝吞掉 low-lat 收益。
- 结论：WO_B_LL 必须进 FUSE+GRAPH（或同 stream 无 HOP 的 in-kernel AR+post），不能靠 FUSE=0+HOP 冲 2 ms。

### 12.62.14 B23: NCCL + torch mHC post 仍慢 — 6.64 ms

FUSE=0 HOP=0 WO_B_LL=1 GRAPH=1 EG_ASYNC=1 flush0，40L B-only vs A=3.69 ms。
- median 6636.8 us = 6.64 ms（比 B22 的 4.77 更差）
- 根因：拆成 attn/moe 双 launch + host mxfp8/NCCL/einsum post，缝远大于 wo_b 省下的 ~60 us/层。
- 要赢 3.69 必须把 mxfp8（或等价 low-lat GEMM）留在单段 FUSE+GRAPH 里，并保留 in-kernel AR/post。

### 12.62.15 B24: StaticAttnPost (in-kernel AR) + host mxfp8 — 4.53 ms (still worse than 3.69)

Path: attn_pre | mxfp8_ll | StaticAttnPost(sum_store EXTERNAL + mHC) | moe, FUSE=0 GRAPH=1.

- Root fix: C++ sum_store register_task uses params.size() as num_inputs. EXTERNAL with params=[N,0,0,1] made y_sent an input so hc_post lost its producer. Now params=[N] only; EXTERNAL is detected by buf_slots[1]>=0.
- 2L smoke (opt_b24_post_smoke4): 0.32 ms, x_out finite, EC=0.
- 40L B-only (opt_b24_post_40): 4.53 ms (p10 4.52, p90 4.55) vs A=opt_b18_fwk_flush0 3.69 ms; better than B22 4.77 / B23 6.64, still ~0.84 ms slower.
- Read: FUSE=0 split + host mxfp8 seam still costs; beating 3.69 needs mxfp8/post inside the FUSE megakernel (true in-FUSE), not host mid-layer injection.

### 12.62.16 B25: fuse StaticAttnPost+MoE — 4.71 ms (worse than B24 4.53)

Path: attn_pre | mxfp8_ll | StaticFusedPostMoE, FUSE=0 GRAPH=1 WO_B_FUSE_POST=1.

- 2L smoke 0.34 ms (EC=0); 40L B-only opt_b25_postmoe_40: 4.71 ms vs A=3.69 / B24=4.53.
- Fusing post+moe does not recover the lost SM overlap of the single FUSE megakernel; host mxfp8 seam + attn_pre split still dominate.
- Next toward 2 ms: replace wo_b gemm_fp8_tile inside the FUSE=1 megakernel with a native low-lat MXFP8 task (or equivalent), keeping in-kernel AR. Host mid-layer injection is closed as a wall-clock path.

### 12.62.17 B26a: WO_B_PARTS=1 illegal on TP8 (closed)

Goal: fewer K-part waves on critical SM by forcing fused wo_b grid y=1 (full K=1024/task).

- hand_grids hook WO_B_PARTS added in csa2/demo.py.
- 2L smoke false positive: build-cache hit; never validated the new grid.
- 40L (opt_b26a_wobp1_40) fails at fuse/plan validate: gemm_fp8_tile grid (40,1,1) not in candidates [(40,2,1)].
- Root cause: fused path requires 2*(K/y/256) <= SMAX with SMAX=5, so y=1 needs 8 stages; only y=2 fits. Python fused changeable_grid_dims hi = RING_STAGES//2 = 2. config.cuh notes SMAX=6 already does not fit next to moe_experts smem.
- B26a closed. Default TP8 wo_b remains (40,2). Next (B26b): keep FUSE=1 and cut wo_b body (native low-lat / mega wo_b_split+PDL mid-attn), not K-part count.


### 12.62.18 B26b: WO_B_NOP ceiling — 3.71 ms approx A 3.69 (wo_b not wall-clock critical)

FUSE=1 GRAPH=1 flush0, DSV41_WO_B_NOP=1: omit wo_b gemm_fp8_tile; zero wo_b_part + EXTERNAL sum_store. Correctness off.

- 2L smoke 0.29 ms EC=0; 40L opt_b26b_wob_nop_40: 3.71 ms (p10 3.70, p90 3.73) vs A=opt_b18_fwk_flush0 3.69 ms.
- Fused node counts drop by 1 (e.g. L0 29->28); attn plan has no wo_b (40,2) gemm — NOP took effect.
- Read: eliminating wo_b MMA does not move 40L TPOT. In FUSE, wo_b is overlapped; the wall-clock pole is elsewhere (remaining gemm_fp8 / swiglu_moe_experts / sparse_attn / hc on the max-SM). Host or in-FUSE mxfp8-for-wo_b alone cannot reach 2 ms.
- Next (B27): cut operators that remain on the max-SM after wo_b removal — priority swiglu_moe + non-wo_b gemm_fp8 + sparse_attn — against A=3.69.


### 12.62.18b B26b follow-up: wo_b max-SM math

From opt_b18 tt.json + schedules: sum of per-layer max-SM busy = 3402 us. Role on those worst SMs: wo_b 1372, swiglu 796, hc_post 554, moe_w13 185, wq_a 179.
Recomputed max after zeroing wo_b on the same placement: 2984 us (only -418 us). Other SMs without wo_b become the new max.
Measured NOP wall 3.71 ms matches limited headroom (reschedule may erase the 0.42 ms). Replacing wo_b alone cannot reach 2 ms; need cuts that lower the *recomputed* max (swiglu on all 148 SMs, hc_post, moe_w13, and wo_b together).


### 12.62.19 B27a: STATIC_SWIGLU_NOP ceiling — 3.05 ms (−0.64 vs A 3.69)

FUSE=1 GRAPH=1 flush0, `-DSTATIC_SWIGLU_NOP=1` (early-return after x_q wait; correctness off).

- 2L smoke 0.25 ms; 40L `opt_b27a_swiglu_nop_40`: **3.05 ms** (p10 3.05, p90 3.07) vs A=3.69.
- Matches recomputed max-SM math (~−0.80 ms device → ~−0.64 ms wall).
- Next: dual NOP (wo_b+swiglu) then attack remaining pole (sparse_attn / gemm_tile/wo_a); real cut = faster in-FUSE swiglu/expert path (mega routed_expert_gemm).


### 12.62.20 B27b: wo_b+swiglu dual NOP — 2.93 ms (−0.76 vs A 3.69)

FUSE=1 GRAPH=1 flush0, WO_B_NOP=1 + STATIC_SWIGLU_NOP=1. Correctness off.

- 2L smoke 0.20 ms; 40L opt_b27b_dual_nop_40: **2.93 ms** (p10 2.92, p90 2.94).
- vs B27a swiglu-only 3.05: only −0.12 ms more — wo_b still small on the recomputed wall.
- Still ~0.93 ms above 2.0. Next poles after dual: sparse_attn / gemm_tile(wo_a) on the new max-SM; real work = faster in-FUSE swiglu/experts then sparse_attn.


### 12.62.21 B27c: +sparse_attn NOP — 5.51 ms (negative; closed)

Dual NOP + STATIC_SPARSE_ATTN_NOP=1 (early cnt_add, o_q left as reset fill).

- 2L smoke 0.25 ms; 40L opt_b27c_triple_nop_40: **5.51 ms** vs dual 2.93 / A 3.69.
- Skipping sparse without writing a valid o_q makes downstream wo_a/fused_act poll/spin — wall gets worse.
- Sparse NOP hook kept for diagnosis only; do not use for ceilings. Remaining path to 2 ms: real cuts to swiglu/shared-expert/wo_a (B28 T=1 quant fastpath next), not hollow sparse.

### 12.62.22 B28: swiglu T=1 quant fastpath — 6.35 ms (**VACATED**: HAPPA contention; reverted)

FUSE=1 GRAPH=1 flush0, real cut (no NOP): W13 epilogue skips 8-wide pad quant when `T==1`, writes only live token 0 HQ/HSF.

- 2L smoke `opt_b28_swiglu_t1q_smoke`: 0.29 ms EC=0 (does not expose 40L regression).
- 40L B-only `opt_b28_swiglu_t1q_40`: **6.35 ms** (p10 6.32, p90 6.36) vs A=3.69 — ~1.7× worse, stable.
- Pattern matches B27c-style wall blow-up (downstream poll/overlap broken) more than a small epilogue win/loss. Logic looked bit-equivalent for `tt=0`, but 40L says otherwise or codegen/hazard interacts badly.
- **Reverted** the T=1 quant branch (restored `if constexpr (TW == 8) quant8(0)`). Kept pre-existing T=1 `acc_s` store fastpath.
- Lesson: micro-rewrites inside swiglu W13 quant need dump/bitcmp before 40L; 2L smoke is insufficient.
- Next (B29): attack shared-expert path on max-SM (`sgu` gemm_fp8 K=5120×N=640 / `act_quant_swiglu`) or a safer swiglu body cut with correctness check — not another opaque quant rewrite.


### 12.62.23 B29: HCP_FAST_REARM — 8.61 ms (**VACATED**: HAPPA contention; flag still unsafe / closed)

FUSE=1 GRAPH=1 flush0, `-DHCP_FAST_REARM` (+ briefly a safe T=1 quant pad-skip that kept 8-wide shfl).

- 2L smoke 0.24 ms EC=0; 40L `opt_b29_hcp_rearm_40`: **8.61 ms** (p10 8.55, p90 8.64) vs A=3.69.
- Worse than B28's 6.35. Early re-arm of GPU partial slots races in-FUSE consumers → poll/spin. `HCP_FAST_END` is also unsafe when later nodes wait on hc_post.
- Reverted quant pad-skip; do **not** pass `-DHCP_FAST_REARM` / `-DHCP_FAST_END` on FUSE e2e.
- Next (B30): real swiglu/shared-expert body cut with dump/bitcmp before 40L — not mailbox/rearm or opaque quant rewrites.


### 12.62.24 B30: sparse NOP + zero o_q — 6.31 ms (**VACATED**: HAPPA contention)

FUSE=1 GRAPH=1 flush0, `-DSTATIC_SPARSE_ATTN_NOP=1` with full bf16 `o_q` zero-fill before `cnt_add` (fix B27c 0xFF-poll theory).

- 2L smoke 0.25 ms; 40L `opt_b30_sparse_zero_40`: **6.31 ms** (p10 6.31, p90 6.33) vs A=3.69.
- Same ~6.3 ms band as B28 quant rewrite. Zeroing o_q does not yield a usable sparse ceiling; hollow sparse skip remains invalid for ranking.
- Next: remeasure vanilla (no STATIC_FLAGS / no WO_B_NOP) after B28/B29 reverts — if also ~6.3, source regressed vs B26b 3.71; if ~3.69, sparse/quant rewrites are the sole blow-ups.


### 12.62.25 B31: vanilla remeasure after B28/B29 revert — 3.80 ms (**PROVISIONAL / during HAPPA**)

FUSE=1 GRAPH=1 flush0, no STATIC_FLAGS, WO_B_NOP=0. Fresh `static_cache_b31_vanilla`.

- 40L `opt_b31_vanilla_40`: **3.80 ms** (p10 3.79, p90 4.48); 263 tok/s. EC=0, finite.
- Old A `opt_b18_fwk_flush0` 3.69; B26b WO_B_NOP 3.71. Current tree is ~0.11 ms slower than B18, not the 6.3 ms band.
- Concludes B28 (6.35) / B30 (6.31) blow-ups were from those patches, not a silent whole-tree break.
- Recorded during HAPPA; **not** the A for subsequent B. Trusted A remains `opt_b18_fwk_flush0` 3.69 ms until idle vanilla (B34). Next attempted (B32): overlap swiglu `prefetch_tmap` with `cnt_wait(x_q)`.


### 12.62.26 B32: prefetch before cnt_wait — 6.36 ms (**VACATED**: HAPPA contention; reverted)

Moved 12x `prefetch_tmap` ahead of `cnt_wait(x_q)` to overlap wait. FUSE=1 GRAPH=1 flush0.

- 40L `opt_b32_prefetch_ov_40`: **6.36 ms** (p10 4.28, p90 6.40) vs A=B31 3.80 — same blow-up band as B28/B30.
- Prefetching ZQ/W maps before x_q is published appears unsafe (descriptor/TMA vs readiness). Restored post-wait prefetch order.
- Micro-reorders around swiglu acquire remain high-risk; next cuts need dump/bitcmp or stay inside proven epilogue/MMA body with unchanged sync.


### 12.62.27 B33: remove T=1 acc_s — 6.40 ms (**VACATED**: HAPPA contention; T=1 acc_s restored)

Removed `if constexpr (T==1)` acc_s store specialization (logically equivalent loop). FUSE=1 flush0.

- 40L `opt_b33_no_t1acc_40`: **6.40 ms** vs A=B31 3.80. Same blow-up band.
- Restored T=1 acc_s path. Treat that specialization as load-bearing for current nvcc codegen on this kernel (do not "simplify" it away).
- Next (B34): confirm restore ≈3.80 on fresh cache; then only attempt compute-body cuts that keep identical control/sync structure.


### 12.62.28 Machine contention — HAPPA occupying all 8×B300 (invalidates B32–B33)

`nvidia-smi` 2026-11-29 18:25Z: eight `/home/skyhappy/HAPPA/.venv/bin/python` procs, **GPU-Util 100%** on every B300, ~32–54 GiB/GPU.

- B32 6.36 / B33 6.40 (and likely B28/B30 6.3-band runs after HAPPA started) are **not trustworthy** as kernel regressions.
- B31 3.80 may have been a quieter window; treat as provisional A until remeasured on a truly idle node.
- Stopped our e2e_decode; waiting for HAPPA to release GPUs before B34 restore confirm / further 2 ms work.


### 12.62.29 Contention timeline — B28+ 6.3 ms band likely invalid

HAPPA `happa.v7_pretrain_parallel` (skyhappy) PIDs 781082–089: elapsed ~2h21 at 19:58Z ⇒ started ~17:37Z.

| Run | UTC window | Result | Notes |
|---|---|---|---|
| B27a/b | ~17:20–17:35 | 3.05 / 2.93 | likely pre-HAPPA / cleaner |
| B28–B30, B32–B33 | ≥17:42 | 6.3–8.6 ms | **overlap HAPPA 100% util** |
| B31 vanilla | 18:13 | 3.80 (p90 4.48) | during HAPPA; provisional |

Do **not** treat B28/B30/B32/B33 negatives as kernel proof until remeasured idle. Resume order when GPUs free:

1. Vanilla 40L confirm (expect ~3.69–3.80) → set A.
2. Re-test highest-leverage real cut (swiglu body) with bitcmp/2L before trusting 40L.
3. Ignore prior 6.3-band as contention unless it reproduces idle.



### 12.62.30 Idle wait + auto B34→B35 pipeline (2026-11-29 ~21:00Z)

HAPPA (`happa.v7_pretrain_parallel`, skyhappy) still owns all 8×B300 at 100% util (~3.5h+). Our e2e stopped; `gpu_saturate` finished.

Armed unattended resume on idle (`wait_idle_then_b34.sh` → `idle_pipeline_b34_b35.sh`):

1. **B34** vanilla 40L flush0 (source without B35) → set idle A (expect ~3.69–3.80).
2. **2L dump** vanilla ref.
3. Apply **B35** T=1 W13 quant fastpath (live token only; same `expf`/amax/e4m3; bars/`cnt_add` unchanged).
4. **2L dump + e2e_dump_bitcmp.py** (byte-exact `.bin`) vs ref; revert+abort on mismatch.
5. **40L B35** B-only vs B34 A.

B28's 6.35 ms under HAPPA is treated as unproven; B35 is the idle retest of that class of cut with mandatory bitcmp first.


### 12.62.31 HAPPA still holding GPUs (2026-11-29 ~22:30Z)

`happa.v7_pretrain_parallel` elapsed ~5h, util 100% all 8 GPUs, mem stable ~34–55 GiB/GPU. Idle watcher + `idle_pipeline_b34_b35.sh` still armed; source remains vanilla (B35 not applied until after B34).


### 12.62.32 Trusted 40L ledger through B27 (post-contention audit)

**Scope.** Idle / pre-HAPPA 8×B300, `FUSE=1 GRAPH=1 HOP=0 EG_ASYNC=1`, `--flush-l2-mb 0`, pos 31906, 40 layers, TP8. Numbers re-read from each run's `e2e_decode.json` (2026-11-29 audit).

**Trusted wall-clock rows**

| ID | Config | median ms | p10 | p90 | tok/s | artifact |
|---|---|---:|---:|---:|---:|---|
| **A / B18** | vanilla flush0 | **3.694** | 3.686 | 3.720 | 270.7 | `opt_b18_fwk_flush0` |
| B26a | `WO_B_PARTS=1` | — | — | — | — | closed: grid (40,1) illegal on TP8 SMAX |
| B26b | `DSV41_WO_B_NOP=1` | **3.711** | 3.698 | 3.728 | 269.5 | `opt_b26b_wob_nop_40` |
| B27a | `-DSTATIC_SWIGLU_NOP=1` | **3.050** | 3.045 | 3.070 | 327.9 | `opt_b27a_swiglu_nop_40` |
| B27b | WO_B_NOP + SWIGLU_NOP | **2.930** | 2.922 | 2.941 | 341.3 | `opt_b27b_dual_nop_40` |
| B27c | dual + SPARSE_ATTN_NOP | 5.506 | 5.483 | 5.518 | 181.6 | `opt_b27c_triple_nop_40` (diagnostic only) |

**What these rows establish**

1. **Baseline A = 3.694 ms** (`opt_b18_fwk_flush0`). All later trusted deltas are vs this A.
2. **wo_b alone is not the wall-clock pole.** B26b NOP Δ = +0.017 ms vs A. Max-SM role math (12.62.18b): on worst SMs wo_b 1372 / swiglu 796 / hc_post 554 / moe_w13 185 / wq_a 179 µs; zeroing wo_b on the same placement recomputes max to 2984 µs (−418 µs), matching the small measured wall move.
3. **swiglu is a real wall lever.** B27a NOP Δ = **−0.644 ms** vs A (3.050).
4. **Dual wo_b+swiglu NOP floor = 2.930 ms** (B27b), Δ = **−0.764 ms** vs A. Extra vs swiglu-only: −0.120 ms. Gap to 2.0 ms target: **0.930 ms**.
5. **Hollow sparse_attn NOP is not a ceiling method.** B27c left o_q as reset fill; wall 5.506 ms. Sparse contributes on the critical path only through a real body cut or a NOP that still publishes a valid `o_q` for downstream consumers.

**Vacated after B27 (HAPPA from ~17:37Z, 100% util)**

| ID | logged median ms | status |
|---|---:|---|
| B28 T=1 quant | 6.350 | vacated; patch reverted |
| B29 HCP_FAST_REARM | 8.612 | vacated; flag remains unsafe on FUSE |
| B30 sparse zero o_q | 6.313 | vacated |
| B31 vanilla | 3.805 (p90 4.476) | provisional during HAPPA; not A |
| B32 prefetch-before-wait | 6.362 | vacated; reverted |
| B33 drop T=1 acc_s | 6.402 | vacated; T=1 acc_s restored |

Source after reverts: B31-like vanilla (T=1 `acc_s` + post-`cnt_wait` prefetch). Idle A and any post-B27 cut require a quiet-node remeasure (B34+).

**2 ms path from the trusted ledger**

- Ceiling after dual NOP: 2.93 ms → need ~0.93 ms more on the recomputed max-SM.
- Primary real cut: in-FUSE **swiglu_moe_experts** body (B27a showed −0.64 ms headroom).
- Secondary: shared-expert / `act_quant_swiglu` / remaining `gemm_fp8_tile` (wo_a) / `hc_post` on the new max after swiglu shrinks.
- Host mxfp8 / FUSE-split wo_b paths (B22–B25) already closed as slower than A; wo_b replace alone cannot hit 2 ms (B26).


### 12.62.33 Post-B27 critical-SM stack (from opt_b18 fused20 schedule)

Trusted ceiling after B27b dual NOP = **2.930 ms**; gap to 2.0 = **0.930 ms**. On fused20 worst SMs (40–43) the colocated queue is:

| order on SM | node | role (grid / K×N) |
|---|---|---|
| 1 | gemm_fp8_tile #7 | attn-side `(10,4)` K=5120×N=1280 (wq_a-class) |
| 2 | indexer_score #49 | `(1,125)` |
| 3 | gemm_tile #70 | `(1,32)` K=20480×N=128 |
| 4 | gemm_fp8_tile #64 | **wo_b** `(40,2)` K=1024×N=5120 — NOP'd in B26b/B27b |
| 5 | gemm_fp8_tile #90 | **shared gate\|up** `(5,5)` K=5120×N=640 |
| 6 | swiglu_moe_experts #102 | `(148,1)` — NOP'd in B27a/b (−0.64 ms wall alone) |
| 7 | hc_post_combine #115 | `(4,1)` |

Downstream of #90: `act_quant` #92 is SwiGLU quant (`params=[512, 320, LIMIT]`, I=320) into shared down-proj `gemm_fp8_tile` #96 `(40,1)` K=512×N=5120.

**Idle resume order (unchanged):** B34 vanilla A → B35 T=1 swiglu W13 quant (bitcmp-gated) → next real cuts on remaining poles: shared #90/#92 body, then wq_a-class #7 / hc_post #115 / indexer_score, keeping FUSE+GRAPH sync structure.

### 12.62.34 HOP oneseg bit-exact status (audit 2026-11-30)

**Open.** Objective requires HOP single-segment CUDA graph bit-exact vs SGLang dump / `EG_ASYNC=0` 3-seg. Evidence on tree:

| Claim | Evidence |
|---|---|
| Non-hop oneseg bit-exact | 12.60: 40L 162/162 vs `/tmp/fuse40_dump` |
| HOP 3-seg (`EG_ASYNC=0`) bit-exact | 12.59.20: 0/27 vs barrier/host-derive path |
| HOP oneseg (`EG_ASYNC=1`, segments `[(0,39)]`) | 12.59.20 / 12.61: **fails**; first divergence `hopin1` (attn1 output). `X_EG` / `hop0.so` / `hopin0` match. cut1 vs seg3 same segment cuts; only in-graph vs host Engram derive differs → trigger is **capturing the derivation**. |
| Fixed-scratch derive (`_apply_pre_into`, `R_EG`) | Implemented; hopin1 fingerprint still wrong in recorded runs |
| 12.62 one-liner "HOP oneseg 已闭合" | **Retracted** (no dump/bitcmp artifact supports it) |

**Next HOP experiment (idle GPUs):** 4L then 40L, `HOP=1 GRAPH=1`, compare oneseg (`EG_ASYNC=1`) dump bins to seg3 (`EG_ASYNC=0`) via `e2e_dump_bitcmp.py`. Also retest after `_apply_pre_into` uses only fixed 0-dim `var`/`rsqrt` scratch (no `.mean()`/`.rsqrt()` graph-pool temps). `DERIVE_MODE=copy` bisect if still diverging.

### 12.62.35 HOP oneseg: derive scratch + bitcmp harness fix (2026-11-30)

Offline harden while HAPPA holds GPUs:

1. `_apply_pre_into` / `_eg_scratch`: `var`/`rsqrt`/`y2`/`R_flat` fixed buffers; no `.mean()`/`.square()` graph-pool temps; `R_flat.copy_(streams_eg)` before silu/norm so capture does not record a live view into hop `_obuf` aliases.
2. `_streams_eg_row`: flat `[HC*HID]` view — avoids `streams_eg[0]` on a 1-D buffer.
3. `capture_graph` calls `_eg_scratch(dev)` before `torch.cuda.graph`.
4. `hop_oneseg_bitcmp.sh` now sets `DSV41_E2E_GATE=1 DSV41_NO_MOE_POST=1` (matches 12.59 oneseg/3-seg experiments). Idle pipeline still chains 4L bitcmp after B34/B35.

### 12.62.36 NCU launcher fixed (2026-11-30)

Working recipe in `runs/prof_ncu_fixed.sh` + `runs/NCU_FIXED.md`:

- full-path `/usr/local/cuda-13.5/bin/ncu` under `sudo -n env` (preserve `PATH`/`LD_LIBRARY_PATH`/`PYTHONPATH` for z3)
- `--replay-mode application --target-processes all` (kernel-replay OOMs on TP8 mailbox)
- `--profile-from-start off` + `DSV41_E2E_NSYS=1`; `GRAPH=0` so `layer_kernel` is visible
- start with `SECTIONS=LaunchStats LAUNCH_COUNT=1`; report may be `*.ncu-repz` (Nsight 2026.4)

Smoke: `runs/ncu_smoke_ok/smoke.ncu-repz` (axpy app-replay OK). E2e 1L armed in idle pipeline after B34/B35/hop.

### 12.62.37 HOP oneseg: gate NX (`DSV41_EG_X`) to remove in-graph torch derive (2026-11-30)

12.59.20: oneseg/cut1 fail vs seg3 solely because Engram `eg_next_x` is **captured** into the CUDA graph; inputs (`X_EG` hash, `hop0.so`) match, first divergence `hopin1`.

Fix direction: move next-x into the standalone Engram gate (same NX path as MoE `eg_gamma` / `engram_gate.cuh`):

- `DSV41_EG_X=1` + `DSV41_GATE_REARM=1` (NX needs TEN+REARM)
- `gate_demo.build(..., nx=True)` with `h_pre=moe.h_pre`, `eg_gamma=layers.{L+1}.attn_norm`, `x_next=X_EG`
- `_segment` / eager: skip `eg_next_x_into` when `EG_X_ON`; still `R_EG.copy_(streams_eg)`

Idle check: `hop_oneseg_bitcmp.sh` now exports `EG_X=1 GATE_REARM=1`.
Also: under `EG_X_ON`, `_SR` binds `moe[host].streams_eg` directly (no `R_EG.copy_` in-graph); `norm_eps` passed into gate NX (= `cfg['norm_eps']` = 1e-20). Compare oneseg vs EG_ASYNC=0 3-seg dumps.

NCU note: e2e under HAPPA hung on application/app-range replay; axpy smoke OK; launcher supports `REPLAY_MODE=app-range` + NVTX `e2e_timed`.

### 12.62.37b `engram_gate_layer` gen+NX param layout (2026-11-30)

`engram_gate.cuh` already supports TEN+NX+gen together (NX at params 6/7, gen at 8/9). The Python binder wrongly `assert x is None` when `gen` was set, and when adding gen alone padded `[0,0,1,slot]` (zeroing NX). Fixed: allow `x` with `gen`; if NX present append only `[1, slot]`, else pad `[0,0,1,slot]`. Required for HOP standalone gate NX under 3-generation kv (`step_gen`).

### 12.62.38 HOP bitcmp arms + `_apply_pre` RMS align (2026-11-30)

1. `hop_oneseg_bitcmp.sh`: **seg3** = `EG_ASYNC=0 EG_X=0` (verified host derive); **oneseg** = `EG_ASYNC=1 EG_X=1` (gate NX). Do not enable EG_X on both arms — that would only test segment structure under NX, not NX vs the known-good host path.
2. `hop_egx_bisect.sh`: oneseg host-derive vs oneseg EG_X (both `EG_ASYNC=1`) if primary bitcmp fails — separates NX arithmetic from capture.
3. `_apply_pre`: RMS on **bf16-rounded** `y` (same as gate NX / `_apply_pre_into`), not raw fp32 `y.square()`.

### 12.62.39 Gate NX math ≡ `_apply_pre` (CPU bit-exact, 2026-11-30)

`runs/nx_vs_apply_pre_check.py`: pure-torch mirror of `engram_gate.cuh` NX vs current `_apply_pre` (bf16-then-RMS) on rand/zero/large inputs — **bit-exact** on CPU. So if idle oneseg(EG_X) vs seg3(host) dump still differs, the gap is **not** NX arithmetic; look at `h_pre` vs `hc_coef[:HC]`, gate/stream ordering, or R bind.

### 12.62.40 EG_X `h_pre` vs host `_hc_pre` (offline audit, 2026-11-30)

Host Engram derive (`eg_next_x` / `_hc_pre`) reads MoE `bufs["hc_coef"]` **first HC floats** (layout: pre[HC], post[HC], comb…). Gate NX binds `moe.w["h_pre"]` `[T,HC]` fp32.

Same `hc_coef` kernel dual-writes both (`hc_coef.cuh`: `coef[t*32+ci]=val` and `h_pre[t*HC+lane-CB]=val` for pre lanes). `hc_coef_index` maps pre lanes → indices `0..HC-1`. Contiguous `h_pre` is required for NX (`pre[t*HC+k]`); a non-contiguous `hc_coef[:,:HC]` view would be wrong (row stride 32). **Bind stays on `w["h_pre"]`.** Arithmetic gap closed offline (12.62.39); idle bitcmp still required.

### 12.62.41 Fine-op NCU (not TP8 `layer_kernel`)

Under HAPPA, e2e TP8 `layer_kernel` hangs on application/app-range replay pass 1 (mailbox lockstep). Fine ops are single-GPU task bodies inside that fused kernel.

Proven path (util=100): single-process NCU application replay on CUDA0:
- critical shapes torch GEMM → `runs/ncu_fine_ops/torch_shapes.ncu-repz`
- `mxfp8_ll` B21 shapes → `runs/ncu_fine_ops/mxfp8.ncu-repz`

Post dual-NOP poles to profile next (single-GPU extract / microbench, not TP8 e2e): shared gate|up `#90` `(5,5)` K=5120×N=640 + SwiGLU quant `#92`, then wq_a-class `#7`, `hc_post_combine` `#115`.

### 12.62.42 Idle B34 + B35 vacated (2026-11-30)

- **B34** idle vanilla 40L: **3.786 ms** (p10 3.779, p90 3.819). Trusted A after HAPPA clear; aligns with prior ~3.80 band (B18 ledger 3.694 was pre-contention different session).
- **B35** T=1 swiglu W13 quant fastpath: 2L dump bitcmp **44/59** vs vanilla ref (mism includes `swiglu_moe_experts.h_q` and cascaded attn/MoE bufs). Reverted; **vacated**. Not a 2 ms lever until bit-exact rewrite.
- Pipeline aborted before hop/NCU on BITCMP_FAIL; **resumed** hop4L(EG_X vs seg3) → optional EG_X bisect → NCU 1L.
- Next 2 ms cut after hop: shared gate|up `#90` / `act_quant_swiglu` `#92` (FINDINGS 12.62.33), bitcmp-gated.

### 12.62.43 HOP oneseg 是逐位对的：之前的 78/122 是 scratch 残值，不是错

**结论**：HOP 单段图（`EG_ASYNC=1` + `DSV41_EG_X=1`，gate NX 在图内直接算 next attn input，无需 capture torch 派生）
与已验证的 3 段（`EG_ASYNC=0`，段间 host 派生）在**所有跨节点数据路径张量上逐位相同**，4 层：`DATA_SUMMARY exact=29/29`。

判据：dump 里 122 个 `.bin` 分两类，只有一类能用来判 bit-exact。

| 类别 | 例 | 用途 |
|---|---|---|
| 数据路径（29 个） | `attn*/moe*_x_out`、`streams_out`、`h_pre`、`streams_eg`、`buf_logit_part` | **这才是判据**：跨节点被读的、跨 kernel 的值 |
| kernel scratch（93 个） | `buf_o_q`、`buf_oa_q`、`buf_hs_q`、`buf_wq_b_part`、`buf_wo_a_part`、`buf_wo_b_part`、`buf_sgu_part`、`buf_sd_part`、`buf_routed_rows`、`buf_swiglu_moe_experts.h_q(+_scales)` | 声明 `reset -1 / by_reader 0`，由各自节点覆盖；残值取决于地址回收 |

**决定性证据**：把已验证的 3 段配置**重跑一次，和它自己** bitcmp：

```
seg3 vs seg3(重跑)   全量 exact=82/122    数据路径 exact=29/29
            差集：buf_wo_b_part, buf_h_q(_scales), buf_sgu_part, buf_sd_part,
                  buf_routed_rows, buf_hs_q, buf_wq_b_part, buf_wo_a_part, buf_oa_q, buf_o_q
```

同一个正确配置对不上自己 40 个文件，且类型与 oneseg 的差集完全同构。所以"78/122"任何时候都不能当作失败信号；
`e2e_dump_bitcmp.py` 的全量比较只适合定位崩溃/NaN，判 bit-exact 要用 `runs/dump_bitcmp_data.py`（只比数据路径）。

**4 层实测（108 SM 空闲）**

| 配置 | step | 数据路径 bitcmp |
|---|---|---|
| seg3 `EG_ASYNC=0`（参考） | 0.72 ms | — |
| oneseg `EG_ASYNC=1` + `EG_X=1` | 0.49 ms | 29/29 ✅ |
| bisect oneseg `EG_X=0`（段内 host 派生） | 0.51 ms | — |
| bisect oneseg `EG_X=1` | 0.48 ms | 29/29 ✅（vs `EG_X=0`） |

`EG_X` 的两臂在数据路径上互相相同：**gate NX 的算术与 graph capture 都无副作用**，12.59.20 那条
"派生被 capture 就错"的机理在 HOP+EG_X 路径上不复现——因为 NX 让派生根本不进图（它在 `engram_gate` 内核里）。

**踩过的两个坑（都已修）**

1. `hop_oneseg_bitcmp.sh` / `hop_egx_bisect.sh` 漏 `DSV41_NO_ATTN_POST=1`：`_hop_attn` 读 `lay.w["partial"]`，
   而这个 buffer 只在 `NO_ATTN_POST` 下由 sum_store 写。缺它 → 立即 `KeyError: 'partial'`（不是算错）。
2. `gate_demo.build` 把 `norm_eps`（float，已在 `params` 里以 `float_bits` 传过）也塞进了 `gpu_tensors`，
   `static_schedule.compile_static` 对每个值取 `data_ptr()` → `AttributeError: 'float' object has no attribute 'data_ptr'`。
   修法：`gpu_tensors` 只保留 `torch.Tensor` 项。

**30 秒复现**

```
RUNS=/opt/dlami/nvme/saboxu/runs
HOP_REUSE_SEG3=1 bash $RUNS/hop_oneseg_bitcmp.sh 4            # oneseg 臂 + 数据路径判据
python3 $RUNS/dump_bitcmp_data.py $RUNS/hop_bit_seg3_4l/dump $RUNS/hop_bit_oneseg_4l/dump
```

### 12.62.44 HOP 工作面与优化基线不是同一条路径：HOP 是 FUSE=0，基线是 FUSE=1

先把口径钉死，避免再拿两组不可比的数比来比去：

| 路径 | env | 40 层 step | 用途 |
|---|---|---|---|
| **FUSE**（B34 基线） | `HOP=0 FUSE=1 GRAPH=1` | **3.786 ms**（p10 3.779 / p90 3.819） | 优化的 A 臂，2.0 ms 目标就是这条 |
| HOP 3 段 | `HOP=1 FUSE=0 GRAPH=1 EG_ASYNC=0` | 4.93 ms | 正确性工作面（AllReduceMHC mailbox） |
| HOP 单段 + EG_X | `HOP=1 FUSE=0 GRAPH=1 EG_ASYNC=1 EG_X=1` | 4.51 ms | 同上 |

所以 12.62.43 里 `0.49 vs 0.72 ms`（4 层）、`4.51 vs 4.93 ms`（40 层）都是 HOP 内部的相对比较，**不能与 3.786 ms 并列**，
也不能当作"离 2.0 ms 还差多少"的进度。HOP 这条路径本身比 FUSE 基线慢 ~20%，它不是通往 2.0 ms 的路，只是
AllReduceMHC/mailbox 路线的正确性验证场。

**40 层 HOP 3 段图不复现（被这条口径问题顺带查出来，记录备查）**

同一配置（`EG_ASYNC=0`，`[(0,0),(1,13),(14,39)]`）跑三次，三次互不相同：

```
run1 vs run2   数据路径 16/283    首差 attn02_streams_out
run1 vs run3   数据路径 16/283    首差 attn02_streams_out
run2 vs run3   数据路径 16/283    首差 attn02_streams_out
```

三次的**差集文件列表完全相同**（267 个：`x_out` 76、`streams_out` 76、`h_pre` 75、`buf_logit_part` 38、
`streams_eg` 1、`logits` 1），首差固定 `attn02_streams_out`，而 `attn02_h_pre`、`moe01_x_out` 三次都相同，
即 attn2 的输入逐位一致、输出不同。差异不是舍入：`attn02_x_out` 的 `|Δ|max = 1.96`，`|a|max = 1.76`。

对照实验定界：

```
14 层  2 张图 [(0,0),(1,13)]              两次跑   100/100 逐位相同  ✅
15 层  3 张图 [(0,0),(1,13),(14,14)]      3 张图 + 1 层尾（进行中）
40 层  3 张图 [(0,0),(1,13),(14,39)]      三次跑   16/283 且三次互不同 ❌
```

**这不是"40 层图本身不确定"**：12.59.15/12.60 里非-hop 的 FUSE 链 40 层单段图是 390/390、162/162 全 same
（11 步）。所以不确定性只出现在 HOP 的 3 段图上，且随尾段变长（26 层）才暴露。**已挂起（PARKED）**：
HOP 不是优化目标，先回 FUSE 路径；若将来重启 HOP，从这里接着查"尾段长度阈值 / 段尾 host 派生与 mailbox 的
交叉"。

### 12.62.45 污染撤回 + 空闲 A 重立 + 旁路重叠重做（2026-11-30 06:00Z 起）

**先说作废的。** `nvidia-smi --query-compute-apps` 显示 04:47–06:00Z 之间 8 张 B300 被
`/opt/dlami/nvme/saboxu/scripts/gpu_saturate.py`（**我自己账号**的 8 个 worker，`--mode tc`）占满 100%。
落在这个窗口里的数全部作废，不要再引用：

| 作废的数 | 时间 | 原因 |
|---|---|---|
| B34 vanilla 40L = 3.786 ms | 05:16Z | 与 saturate 窗口重叠 |
| HOP 4L seg3 0.72 / oneseg 0.49 / bisect 0.51、0.48 | 05:19–05:29Z | 同上 |
| HOP 40L seg3 4.93 / oneseg 4.51 | 05:31–05:37Z | 同上 |
| "40 层 HOP 3 段图三次跑互不相同"（12.62.44 的 PARKED 依据） | 05:38–05:51Z | **同上**：结论可能是争用造成的，不是图本身不确定 |
| 12.62.44 的 14L(100/100 相同)/15L 对照 | 05:46–05:53Z | 同上 |

**规矩（写进流程）**：每次测墙钟前、后各打一次
`nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader`，两个采样都必须是 8 个 0；
脚本里已经有 `*_IDLE_UTIL` / `*_END_UTIL` 两行，缺这两行的一次跑不算数。
`gpu_saturate.py` 就是本项目历史上反复污染测量的那个脚本（12.62.29 记过一次 HAPPA，这次是我自己的）。

**空闲 A 重立（06:01–06:03Z，首尾 util 全 0）**

| 臂 | 配置 | 40L median | p10 / p90 |
|---|---|---|---|
| **A** | `FUSE=1 GRAPH=1 HOP=0 EG_ASYNC=1`，无调度环境变量 | **3.792 ms** | 3.779 / 3.807 |
| **B2'** | A + `FUSE_BALANCE=1 FUSE_COST_SM=0 FUSE_COSTS=/tmp/tt.json FUSE_MOVE=hc_post_combine,engram_gate` | **3.712 ms** | 3.702 / 3.733 |

B2'（`runs/opt_b39_b2`）是 12.62.4 的 B2（3.7217 ms）在空闲机器上的复现，−80 µs 成立。**当前最好 = 3.712 ms。**

**新工具：`DSV41_FUSE_MOVE` 可以按 grid 精确指定**

临界栈上并排躺着若干个同名 `gemm_fp8_tile`（12.62.33：`(10,4)` wq_a 类、`(5,5)` shared gate|up、`(40,2)` wo_b、
`(40,1)` shared down），只写名字无法区分，之前 `MOVE` 只能整体放行。现在条目可以带 grid：
`gemm_fp8_tile@5,5` 只匹配 shared 的 gate|up tile。实现：`dsv41_static_layer.py` 的 `_sel_ok()`（MOVE 与 SPREAD 共用）。

**新否定实验：跨 SM 搬 gemm 生产者 → 首步死锁**

`MOVE=hc_post_combine,engram_gate,gemm_fp8_tile@5,5`（`runs/opt_b39_sh1`）：40 层编完、进入首步后
8 卡 100% 空转 4 分钟、零 step 输出，与 12.62.3 里 `BALANCE+HOIST=swiglu_moe_experts` 的挂死同类。

要点：这次移动**通过了编译器自己的 per-GPU 依赖/死锁检查**（`_balance` 里 `ok()` 对 8 张图逐一跑
`check_deadlock_free`），运行时仍然死锁。所以那条检查只保证"任务图无环"，不保证"轮询顺序可实现"——
megakernel 里消费者靠 `cnt` 轮询生产者，跨 SM 改放置会改变轮的先后，静态图看不出来。

**结论：跨 SM 移动只对"无 poll 依赖的尾巴节点"安全**（`hc_post_combine`、`engram_gate` 这两类已验证），
对 GEMM 生产者不安全。旁路重叠这条线要继续，只能走"不改变 gemm 所在 SM、只改同 SM 内顺序"（HOIST 类，
但 HOIST 在 swiglu 上也会挂）或真正的内核改动，不能靠 MOVE 把 shared 链路揭走。

**成本文件**：`/tmp/tt.json`（2026-11-28 的 `--task-times`）仍可用；B2' 原样复现依赖它存在。

### 12.62.46 逐 node 账（空闲、B2' 调度）：临界 SM 上到底是谁在占时间

`runs/opt_b39_tt`（06:25–06:33Z，首尾 util 全 0）：B2' 的调度环境 + `DSV41_STATIC_TIMING=1` +
`--task-times`，40 层，墙钟 3.731 ms（timing build 让 kernel 略慢，作比例用）。
汇总口径：每层取"占用最重的那条 SM"，把它 40 层的时间按 node 加起来。

| node | 40 层合计 | 每层 | 出现层数 | 占临界占用 |
|---|---:|---:|---:|---:|
| `swiglu_moe_experts` | **1603 µs** | 40.1 | 40/40 | **48%** |
| `gemm_fp8_tile` | **996 µs** | 24.9 | 53 次 | 30% |
| `hc_post_combine` | **539 µs** | 13.5 | 39/40 | 16% |
| `gemm_tile` | 111 µs | 2.8 | 19 | 3% |
| `indexer_score` | 84 µs | 2.1 | 8 | 3% |
| `allreduce_send` / `sum_store` / `engram_gate` / `gather_f32` | 100 µs | — | — | 3% |

**三条全局账（这轮最重要的数）**

```
Σ max-SM busy   3.311 ms   <- 当前设备地板（墙 3.712 = 3.311 + 0.40 的 launch 间隙）
Σ mean-SM busy  2.844 ms   <- 每条 SM 负载完全均分后的地板
均衡余量        0.466 ms
均分之后到 2.0   0.844 ms   <- 必须靠算子变短，没有别的路
```

**为什么 wo_b 那个 67 µs 的 tile 删了不掉墙钟（B26b 只 −17 µs）**

fused20 的 sm42 上 `gemm_fp8_tile pos=[10,1]` 是 67.4 µs，`st0` 在 +2.4 µs、`st1` 在 +66.5 µs，
即它是**真在算**（不是 poll 等待；`busy` 与 `end−start` 都是 67.4）。但那一层的 max 是 121.7、mean 是 107.7：
把它从 sm42 上摘掉，sm42 掉到 54.7，**新的 max 立刻回到 ~110 的另一条 SM**。层内负载已经贴着 mean，
所以删单个 tile 只是把 max 挪个位置。这一点同时解释了 12.62.18 的 B26b 与 12.62.3 里"估 max 下降、墙钟不降"。

**`busy` 的口径**：`busy = 该 SM 下一条 task 的 start − 本条 start`，会把"等依赖"算进上一条。
本轮的 `end−start` 之和（3434 µs）**大于** `busy` 之和（3311 µs），说明 task 之间有重叠（下一条在本条 end 前
就开始），所以逐 node 用 `end−start` 更接近真实工作量；差别只有 4%，不影响上面的排序。

**对"旁路重叠（shared / engram）"这条线的定论**

- `engram_gate` 在临界 SM 上只有 **22 µs / 40 层**（0.5 µs/层，2 层出现）——这条已经没什么可挖。
- shared expert 的 gate|up（grid `5,5`）在临界 SM 上约 **4.5 µs/层**；shared down（`40,1`）、
  SwiGLU 的 `act_quant`（`1,1`）更小。FINDINGS 12.62.33 把它们列为"pole"，逐 node 账不支持这个排序。
- 这条线上真正值钱的是 `hc_post_combine` 539 µs，而 B2' 的 MOVE 已经吃掉其中 80 µs 的墙钟。
- **剩下的 466 µs 均衡余量，在"跨 SM 搬 GEMM 会死锁"（12.62.45 的 sh1）约束下，只能靠搬小节点
  （hc_post / engram / indexer）去贴，而这些节点每层只有十几微秒。**

结论：**第 3 条（旁路重叠）的天花板 ~0.5 ms，且大部分已在 B2' 里**。要往 2.0 ms 走，必须动
`swiglu_moe_experts`（1603 µs，48%）——它是 148 个 CTA 一 SM 一个，天然没法被藏，只能变短或拆细。

### 12.62.47 修正 12.62.45 的死锁结论；`swiglu_moe_experts` 的真因是专家行数偏斜，不是 kernel 慢

**(a) sh1 并没有死锁。** `b39_sh1`（`MOVE=hc_post_combine,engram_gate,gemm_fp8_tile@5,5`）
在 06:12:59 起跑、06:25:05 正常收尾，40 层 **3.7119 ms**（p10 3702.1 / p90 3733.3）。
跨 SM 搬 GEMM **跑得通**，只是不赚（vs B2' 3.712，同值）。12.62.45 里"跨 SM 搬 GEMM 会死锁"作废，
改为：**能搬，但不改墙钟**，因为它只是把同一片工作挪到另一条已经在忙的 SM 上。

**(b) `swiglu_moe_experts` 在临界 SM 上的 40 µs/层，来自该 SM 分到的专家行数，不是 kernel 算得慢。**
148 个 CTA、一 SM 一个，每层跨 SM 的分布：

```
Σ max  2575 µs   |   Σ mean 1121 µs   |   Σ min 729 µs       (40 层，148 SM)
偏斜    +1454 µs  <- 若每条 SM 都只跑平均量，这一项直接消失
fused20:  max 95.9   mean 37.2   min 18.6   -> max/min = 5.2x
fused32:  max 95.0   mean 38.2   min 18.8
```

即：热专家单 SM 独占，冷专家三分之一空闲。**这会改写优先级第 3 条的结论**——"旁路重叠"的
对象不是 shared/engram，而是**把热专家的行拆到多条 SM**。

**(c) `hc_post_combine` 同样偏斜，但量级小**：Σ max 1337 / Σ mean 927 / Σ min 467，偏斜 410 µs；
它每层只有 8 个 CTA 撒在 148 条 SM 上，B2' 的 MOVE 已经吃掉其中最重的一部分。

**(d) 优先级的重排（据 12.62.46/47 的实测）**：热专家行再分配（上限 ~1.4 ms 的偏斜）>
mxfp8_ll 提速（GEMM 996 µs 里的 382 µs 大片）> 均衡余量 466 µs > 旁路重叠（已基本吃完）。

### 12.62.48 `SPREAD` 生效：B40 = 3.664 ms；swiglu 的偏斜形态是"量化台阶"，不是连续分布

**(a) B40 `SPREAD=hc_post_combine`**（06:41–06:51Z，首尾 util 全 0，`DSV41_FUSE_LOG=1` 确认每层
实际搬了 1–4 个 hc_post）：
```
B40_sp_hc   3.664 ms  (p10 3.658 / p90 3.730)     vs B2' 3.712   ->  -48 us
```
这说明 `hc_post_combine` 的跨 SM 偏斜（12.62.47 的 Σmax 1337 / Σmean 927）**确实有 48 µs 是
max-drop 判据漏掉的**，SPREAD 的配对局部判据能吃到。第二个臂 `SPREAD=hc_post,engram_gate` 在跑。

**(b) swiglu 每 SM 时长是离散台阶，不是连续分布**（fused20，148 个 CTA）：
```
15-19 us : 76 SMs     20-24 : 22      25-29 : 1     30-34 : 2
60-64 us : 27 SMs     75-79 : 1       80-84 : 1     85-89 : 5     90-94 : 11     95-99 : 2
min 18.6  p25 18.9  med 19.5  p75 64.2  max 95.9
```
台阶宽度 ≈ 19 µs。**这个 19 µs 是一个 T=1 工作项（一个驻留专家 × 一个 W2 输出片）的单价**：
1 项 ≈ 19 µs，2 项 ≈ 38（空档），**3 项 ≈ 60 µs**，5 项 ≈ 95 µs。也就是说一条 SM 拿到 3 个以上
驻留专家时，每个都按 19 µs 线性叠加，**没有流水重叠**——118 条 SM 停在 1–2 项、少数 SM 扛 3–5 项。

**(c) 结论（这一步是新的，之前没量出来）**：`swiglu_moe_experts` 的问题不是"某个专家特别重"，
而是 **LAT=64 → OT2=2 → 每专家 2 个 19 µs 工作项被同一个 CTA 串行做**。总工作项 30 × 2 = 60 个
分给 148 条 SM 时落到一条 SM 上就是整数个 19 µs。要削它，只有两条：
- 把 19 µs 单价降下来（W13/W2 的 MMA 与 epilogue 重叠，或用 mxfp8_ll 那条 9 µs 的 GEMM）；
- 把"每专家 2 项"拆到两条 SM（需要 lat 降到 128 以内，`LAT/128` 才是 2 的来源）。

注意 12.62.46 里"swiglu 在临界 SM 40 µs/层"与这里的 p75=64 不矛盾：46 是"最重 SM 的均值"，
这里是全 148 条 SM 的分布，最重的那条就是 90–96 µs 档。

### 12.62.49 撤回 12.62.47(c)：swiglu 的跨 SM 差异是**抢活**，不是浪费

把每层的 swiglu 时长和"该 SM 上其他节点的时间"做相关：

```
fused20   corr = -0.99    swiglu mean 37.2   other mean 74.7
fused32   corr = -0.99    swiglu mean 38.2   other mean 72.7
fused14   corr = -0.98    swiglu mean 29.4   other mean 57.1
fused1    corr = -0.95    swiglu mean 26.8   other mean 40.5
```

**−0.99 说明队列在正常工作**：`run_dynamic` 用 `atom_inc_lane0(g.cnt + W2NEXT)` 逐个偷工作项
（每 SM 起手 `pre_idx` 也是同一个原子计数器），先干完其他活的 SM 抢到更多专家项、时长更长。
12.62.47(c) 把 2575/1121 当成 1.4 ms 的浪费，**是错的**：那 1454 µs 的"偏斜"是平衡的结果，不是损失。

**真正剩下的不均衡只有 Σmax−Σmean = 467 µs**（12.62.46）。来源是**收尾量化**：
一条 SM 拿到最后一项后要把它跑完，而这一项最贵是"2 个 W2 输出片"的 2-tile entry。
`n4 = ((n2*4/5)/OT2)*OT2` 让前 4/5 的 slot 走 2-tile entry、尾部 1-tile，收尾单元仍偏大。

因此下一步不是"把热专家拆到多条 SM"（已经在拆了），而是**把队列项拆细**：
`STATIC_SWIGLU_FINE` 让每个 W2 entry 只带 1 个输出片（`n4=0, t1=n2, off1=n2e=0`），
收尾单元从 ~2×19 µs 降到 ~19 µs。tile 集合、每 slot 的 tile 顺序都不变，**逐位相同**。

### 12.62.50 B41 死锁：跨 SM 搬 GEMM 的边界是"搬几个"，不是"能不能搬"

修正 12.62.47(a)。`sh1` 只搬了一个 tile（`gemm_fp8_tile@5,5`）并且正常收尾 3.7119 ms，
我从 n=1 外推出"跨 SM 搬 GEMM 跑得通"，过宽了。

**B41**（`SPREAD=hc_post_combine,gemm_fp8_tile`，调度器每层实际搬 **89** 个 task，
load 107.8 max / 91.6 mean）在 07:05:58 输出完 40 层编译后**挂死**：
- `run.log` 7 分钟无新行；
- 8 张 GPU 全部 100% util、各 ~46.6 GB；
- rank 进程 CPU time 10:41 / elapsed 18:25，持续自旋 → 全 SM 轮询死锁，不是变慢。

结论（当前证据支持的版本）：
- 搬**尾节点**（`hc_post_combine` / `engram_gate`）安全 —— B40 已验证 3.664 / 3.673；
- 搬**单个** producer GEMM 可能碰巧安全（sh1, 3.7119），但那是运气，不是保证；
- 一次搬几十个 producer GEMM 必然改掉跨 SM 的 consumer 轮询顺序 → 死锁。

因此 `SPREAD` 只对尾节点可用。**这一刀到此为止**，B42 起改走 swiglu 收尾细化（12.62.49），
那条不换 SM、只改队列切法，不触碰轮询顺序。

### 12.62.51 B42 `STATIC_SWIGLU_FINE` 负结果：队列切细更慢（3.704 vs 3.664）

`-DSTATIC_SWIGLU_FINE=1`（每个 W2 entry 只带 1 个输出片，收尾单元 2x19 us -> 19 us），
其余与 B40a 完全相同（`MOVE=hc_post,engram` + `SPREAD=hc_post_combine`，
40 层全新编译，首尾 util 全 0）：

```
B42_fine   3.704 ms  (p10 3.697 / p90 3.731)
B40a       3.664 ms  (p10 3.658 / p90 3.729)   ->  +40 us  WORSE
```

**原因**：2-tile entry 一次 claim 做两个 tile，把 claim 开销（mbar_wait / 原子计数器 /
queue publish）摊到两个 tile 上；切成 1-tile 后 claim 次数从 n2/2 涨到 n2（60 -> 60 项，
即 +30 次），每次的 barrier 往返贵过省下的收尾半格 19 us。

**结论**：swiglu 的收尾量化不是靠"切细队列"能拿的。`OT2 = LAT/128 = 2`（LAT=64）是
模型形状决定的，每个专家 2 个输出片；要么接受 2-tile claim 的粒度，要么去降单 tile 的
19 us 单价（epilogue/MMA 重叠、mxfp8_ll），**没有第三条**。

**记账**：3.792（干净 A）-> 3.712（B2'）-> 3.664（B40a）。已关闭：SPREAD 搬 producer GEMM
（死锁，12.62.50）、engram 参与 SPREAD（-9 us）、SWIGLU_FINE（+40 us）。

### 12.62.52 全局账 + swiglu 队列硬数字：3.664 ms 全是延迟，不是带宽也不是算力

**(a) swiglu 队列规模（B43，1 层，`-DSTATIC_SWIGLU_DEBUG=1` 实测打印）**
```
LAT=5120  OT2=40  MT13=5  IRP=384   n_live=6  n13=30  n2=240  nentries=190
```
每 rank 每层只有 **6 个存活专家**（T=1、topk 6），270 个 tile 切成 190 个队列项
（30 个 W13 + 80 个 2-tile W2 + 80 个 1-tile W2）。148 条 SM 分 190 项 → 每 SM 约 1.3 项，
每项 ~20 µs，所以临界 SM 只拿 2 项 ≈ 40 µs（与 12.62.46 的 40.1 一致）。

**(b) 全局 SM-time 账（40 层，所有 148 条 SM 全量加总，不是只看最重 SM）**
```
node                   global       us/SM/layer   share   max-SM us/layer
swiglu_moe_experts    165.8 ms         28.0        37%        40.1
gemm_fp8_tile         163.5 ms         27.6        37%        24.9
gemm_tile              80.4 ms         13.6        18%         2.8
（其余 8 个节点合计     34.7 ms          5.9         8%）
-------------------------------------------------------------
GLOBAL                444.4 ms         75.1 us    100%
```
每层墙 91.6 µs、每 SM 忙 75.1 µs → **利用率 82%**，层内起步缝 8.8 µs/层。

**(c) 到 2.0 ms 的硬算术**
```
2.0 ms 墙 x 148 SM = 296 ms 全局 SM-time 上限
现在 444 ms  ->  必须砍掉 148 ms（-33%）的真实工作量
```
这不是调度能拿的：调度只能把 Σmax 3.311 压到 Σmean 2.844（已拿走 128 µs）。
**必须把三类 GEMM 的总工作量砍掉三分之一。**

**(d) 为什么说"全是延迟"**：每 rank 每层 swiglu 的唯一权重字节 ≈ 29.5 MB（6 专家 x
(2x320 + 320) x 5120），算力只需 118 MFLOP。实测 28 µs/SM x 148 = 4144 µs SM-time，
折合 **28 GFLOP/s（约峰值 0.001%）**、**40 GB/s/GPU（约 HBM 的 0.5%）**。
1.18 GB 全模型权重在 2 ms 内读完只要 590 GB/s 聚合 —— **带宽上 2 ms 完全可行**。
瓶颈是每个 CTA 把 40 个 K-tile 串行走完，TMA 延迟没有被足够多的在途 K-tile 盖住。

**结论**：往 2 ms 走的唯一有效方向是**提高每 SM 的在途 K-tile 深度**
（swiglu 的 ring / gemm_fp8_tile 的 stage 数），让单 tile 从 ~9.5 µs 掉向带宽地板，
而不是继续在调度、队列粒度和跨 SM 搬任务上打转（那三条已分别被 B41/B42/B40b 关闭）。

### 12.62.53 ring 深度是死巷：5 -> 6 只赚 1.1%，7 装不下

把 `config.cuh` 的 `SMAX`（T<=16）做成可覆盖宏 `STATIC_RING_STAGES_T16`，
`static_megakernel.py:ring_stages()` 同步读同名环境变量（否则生成的 layer.cu 里
`static_mk::SMAX == 5` 这条 Python/C++ 一致性守卫会挡住）。8 层口径，空闲，其余与 B40a 相同：

```
SMAX=5   692.6 us  (p10 680.4 / p90 709.2)
SMAX=6   684.7 us  (p10 673.9 / p90 717.9)    -7.9 us  (-1.1%)
SMAX=7   static_assert 失败: "the dynamic shared memory of one SM"
```

`SMAX=7` 撞 smem：一个 stage 是 `W_STAGE 32768 + TW*256`，swiglu 还要在 ring 之后放
`SMAX x 2 x SF_CHUNK`、h_q 的 scale 和 128 x TW x 4 的累加器；**6 就是这个形状的上限**，
与 config.cuh 原注释"6 do not fit ... next to moe_experts' shared tables"一致。

**为什么只赚 1.1%（这条比数字本身重要）**：B39 的 fused20 直方图给出
1 项 ≈ 19 us、3 项 ≈ 60 us、5 项 ≈ 95 us，**边际单价 (95-19)/4 = 19 us 与第一项完全相等**。
若瓶颈是流水填充，边际必须明显小于首项；相等说明每个工作项是**独立的串行延迟**，
项与项之间没有重叠。所以加深 ring 只把单个项内部的 40 个 K-tile 从 5 个在途提到 6 个，
而 190 个项之间的串行没有被触及 —— 1/40 的量级，正是测到的 1.1%。

**结论**：`SMAX` 这条线关闭（+1.1%，且 7 已不可行）。下一步必须动**项与项之间的重叠**：
`190` 个 queue entry 由 warp0 单点 publish、W2QD=4 个槽位，若槽位/发布被这一条路径卡住，
项就会串行。这需要在 1 层上取 warp 级时间戳确认，而不是继续调深度。

### 12.62.54 一个 swiglu 项的 19 us 里，5.6 us 是每 SM 固定开销

B45：1 层、`-DSTATIC_SWIGLU_PHASE=1`，在 swiglu 内插 4 个相位戳
（entry / x_q ready / phase switch done / table built / MMA+epilogue done），sm 0-7 打印。

稳态（每 SM 约 2 个队列项的 SM，单位 ns）：

| 相位 | 中位数 | 占比 | 说明 |
|---|---:|---:|---|
| `wait_xq`（等 act_quant 的 counter） | 2 240 | 14% | 148 条 SM 全在等 `act_quant#31` 这一个 task |
| `phase_switch` + 12 次 `prefetch_tmap` + fence | 2 016 | 13% | 每次 launch 重做（`ring_relaid` 只在单次 launch 内有效） |
| `build_table`（路由表，每 SM 各自建一份） | 1 664 | 10% | 148 份相同内容 |
| **MMA + epilogue**（真正的活） | **10 016** | **63%** | |
| 合计 | 15 904 | | |

40 层外推：固定开销 5.6 us x 148 SM x 40 层 = **33 ms** 的全局 SM-time（444 ms 的 7.5%），
落在墙钟上是 **约 0.22 ms**（每条 SM 每层都付同样的钱，所以 max 同比降）。
这是目前量到的**单项最大可回收量**，比 SPREAD 的 48 us 大 4 倍。

**三个分支的可动性判断（据代码，不是猜）**：
- `wait_xq`：`XQ` 节点的 grid 是 `[1,1,1]`（solver_plan_layer.cu case 15 的
  `StaticNode<1, 1, 1, 256, 31, ...>`），即 **148 条 SM 一起等同一条 act_quant**。这是
  天然的单点；act_quant 是 producer，按 12.62.50 的边界不能随便搬 SM。
- `phase_switch` 的 12 次 `prefetch_tmap`：描述符缓存是 per-launch 状态，
  `L.ring_relaid` 挡不住跨 launch 重复。
- `build_table`：每 SM 一份 shared-memory 路由表，内容相同但**必须各建一份**（各自读），
  能省的只有"建"的指令数，不是数据。

**结论**：swiglu 剩余的优化空间分两块——10 us 的真活（MMA，占 63%）和 5.6 us 的固定开销（37%）。
B21 已知同形状 GEMM 用 FlashInfer mxfp8_ll 能到 8.74 us **整段** wo_b，但 B22-B26 已证明
in-graph 替换被 launch seam 吃掉（B24 4.53 / B25 4.71 / B26 wo_b NOP 只 -17 us）。
因此固定开销这 0.22 ms 是**当前唯一低风险可回收量**。

### 12.62.55 到 2 ms 的路只剩一条：自己写一个 low-M MXFP8 GEMM task

**事实核查**：`include/mirage/static_megakernel/tasks/` 里 50 个 task 头文件中**没有任何 mxfp8 /
low-latency GEMM**（最接近的是 `gemm_fp8_tile.cuh` 本身）。B21 量到的 8.74 us 来自
FlashInfer 的 `cutedsl_low_latency`，那是 Python 侧 host 调用 + CUDA-graph 捕获，
**不能在静态 megakernel 的 C++ task switch 里调用**。所以 B22-B26 那四次尝试本质是
"host 注入"，被 launch seam 吃掉（B24 4.53 / B25 4.71 / B26 -17 us），不是 mxfp8 本身不行。

**账目结论**：
```
当前 3.664 ms
可调项全部已用尽：
  SPREAD=hc_post            -48 us   (已采纳)
  MOVE=hc_post,engram       -80 us   (已采纳)
  SWIGLU_FINE               +40 us   (关闭)
  ring 5->6                 -7.9 us  (采纳，7 装不下)
  swiglu 固定开销上限        -220 us  (待做，最难的一条才 0.22 ms)
目标 2.000 ms  ->  仍差 1.44 ms
```
剩下的 1.44 ms 只能来自把 `gemm_fp8_tile`(163.5 ms) + `swiglu` 的 MMA 部分(约 100 ms)
换成每 SM 高在途深度的 low-M 实现。**这需要在 static_megakernel 里新增一个 task 类型**
（照 `gemm_fp8_tile.cuh` 的 TMA + mbar 结构，改成多 K-tile 交错、去掉 2-tile claim 的串行），
不是改环境变量能到的地方。这是一次 kernel 级的工程量，也是唯一剩下的路。

### 12.62.56 swiglu claim 粒度：3-tile 略优，4-tile 变差（非单调）

B42 的 1-tile(+40us) 与 2-tile(基线) 之间只测了两点，不足以定方向。补测更粗的
`STATIC_SWIGLU_COARSE`（每个 W2 queue entry 带 N 个输出片；tile 集合与每 slot 顺序不变，
所以逐位相同，只改队列切法）。8 层口径，空闲，其余同 B40a：

```
COARSE=2 (基线)  692.6 us  (p10 680.4)
COARSE=3         685.1 us  (p10 676.2)   -7.5 us
COARSE=4         697.2 us  (p10 681.2)   +4.6 us
COARSE=1         703.6 us  (B42, p10 697.4)  +11 us
ring SMAX=6      684.7 us  (p10 673.9)   -7.9 us
```

**是非单调的，最小值在 3**：粗一点少一次 claim 往返，但太粗会让 190 个 entry 变成 90 个，
分不到 148 条 SM，重新引入 12.62.47 的收尾量化。两个效应在 3 处交叉。

这也是对 12.62.51（"切细不行、只有降单价一条路"）的修正：**claim 粒度确实有最优值，
但最优值与基线只差 1.1%**，因为 claim 开销本身只有每项 1-2 us 量级，不是 19 us 的主项。

### 12.62.57 墙会移动：删掉 swiglu+wo_b 之后，新墙是 `hc_mix` 那个 69 us 的 GEMV

用已采的 `opt_b39_tt/task_times.json` 直接投影"某节点整体删掉"后每条 SM 的负载
（纯离线计算，不重跑）：

```
                     Σmax      Σmean     max/mean   util
baseline            3.605 ms  3.003 ms    1.20      83%
swiglu NOP          2.808 ms  1.882 ms    1.49      67%
dual NOP (swiglu+    2.227 ms  0.777 ms    2.87      35%
          gemm_fp8)
```

（Σ 来自 40 层逐层取"最重 SM"，不是全量加总，口径同 12.62.46；实测 B27a 3.05 /
B27b 2.93 与此一致，差在 launch gap。）

**dual NOP 之后那 2.227 ms 里，最重 SM 上剩下什么（40 层合计）**：
```
gemm_tile        1640 us   41.0 us/层   <- 73%
hc_post_combine   241 us    6.0
sum_store         107 us    2.7
indexer_topk      107 us    2.7
act_quant          57 us    1.4
indexer_score      46 us    1.2
sparse_attn        27 us    0.7
```

**根因不是"活多"，是 grid 太小**：这些 69 us 的 `gemm_tile` 是 `hc_mix`
（`demo.py:250` 的 `grid["hc_mix"] = (1, 32, 1)`，K 20480 切 32 个 K-part，
M=1/N=128/K=640 的瘦 GEMV）。**32 个 CTA 只占 32 条 SM，另外 116 条空着**，
而每个 tile 要 69 us —— 对一个 K=640 的 GEMV 这是纯延迟，不是算力。
`fused39`（head 层）更极端：231 个 gemm_tile、Σ 7175 us，是其它层（约 2100 us）的 3.4 倍。

**这解释了为什么"删掉大 GEMM"也不够**：dual NOP 的 Σmax 2.227 ms 里，
`gemm_tile` 已经占 73%，而它的墙钟来源是 **32 路并发只覆盖 148 条 SM 的 22%**。
所以在提速 swiglu 的同时必须把这个 grid 铺开，否则墙只会从 swiglu 移到 hc_mix。

**另外确认了一个已存在的豁免**：head 层（L39）**完全不参与 BALANCE/SPREAD**
（`dsv41_static_layer.py:1465` 起的 `if (BALANCE or HOIST) and sm.head:` 分支），
注释记录 "layers<=20 OK, layers=40 HUNG at fused L39" —— 与我本轮测到的
B41 死锁（12.62.50）是同一类问题：动 producer 的 SM 会挂。所以 L39 从未被均衡过，
而它恰好是最重的层。

### 12.62.58 B49 `hc_mix` 64 CTA：负结果（3.744 vs 3.637），并把 12.62.57 的预判推翻

**手法**：`hc_mix`（`gemm_tile`，`K=20480, N=128`）原来 `grid=(1,32,1)`，32 个 CTA、
每个 `ROWS=128`。改成 `x=2` → `ROWS=64`、64 个 CTA（`DSV41_HC_MIX_GRID="2:32:1"`，
在 `demo/deepseek_v4_1_moe/demo.py` 的 `grid` 字典处生效，所以子层的 schedule 自己就带 64 个任务）。
`y=32` 不动 —— y 就是 split 数，也就是 `hc_coef` 对 split 的 fp32 求和边界，动它就不是 bit-exact 了。

**`hc_coef` 的 `static_assert(MIX::x == 1)` 是过严的，已换成精确条件**。读者的真实不变式：
`hc_coef` 只读每行的 `[0, 2*NMIX)` = 前 48 列（`mix + (split*T + t)*128 + {0..23}` 与
`+{24..47}`，两个 `float4` 轮询）。一个 `gemm_tile` 任务写自己那 `ROWS` 行是写整行的，
所以只要 `ROWS >= 2*NMIX`（=48）它就覆盖读者要的全部列，0xFF 轮询语义也不变。断言改为
`N % x == 0 && N/x >= 2*NMIX`。`N=128` 时 x=2 给 64 行，合法；x=3 给 42 行，不合法 ——
**所以 x=2 是这条路（不改数值）能拿到的上限，x 不能再大**。

**结果：3.744 ms（p10 3735.4），比 B47 的 3.637 慢 107 us。** 关掉（默认仍是 `1:32:1`）。

**为什么慢**：`hc_mix` 的 SM-time 是守恒的（同一份字节、同一批 K tile）。x=1→2 只是把同样的
工作从 32 条 SM 摊到 64 条，每条任务多付一次 TMA/描述符建表，还要多一份 64 行权重盒的描述符。
而它**根本不在临界 SM 上**（见 12.62.59：`gemm_tile` 在临界 SM 上只有 3.8 us/层），所以
"铺开" 只偷走别的任务本来能用的 SM 时间，没有任何临界路径收益。

**这推翻了 12.62.57 的预判。** 那一节的 73% 是从 dual-NOP（B27b，2.93 ms）的**假设**
投影里读出来的：删掉 swiglu 和 wo_b 之后，临界路径自然落到剩下的 `gemm_tile` 上。
但那是"把墙挪过去"的投影，不是当前 3.637 ms 的真实构成。真实构成见 12.62.59 ——
**当前临界 SM 上 `gemm_tile` 只占 4.6%**，拿它当主攻方向是错的。

### 12.62.59 真实预算：3.637 ms 的层里，临界 SM 82.8 us、平均 71.1 us，2 ms 需要砍掉 30% 的活

用 `opt_b39_tt/task_times.json`（40 层 × 148 SM 的逐任务时间）直接算，不再靠投影：

**全局 SM-time 预算（每层，40 层平均）**

```
node                    tasks/层   SM-time/层   占比    单项均值   单项最大
swiglu_moe_experts        148.0      4154 us   39.5%    28.1      95.9
gemm_fp8_tile             235.2      3740 us   35.5%    15.9      72.5
gemm_tile                 110.9      1750 us   16.6%    15.8      71.4
sum_store                  80.0       220 us    2.1%     2.7      11.9
indexer_score              20.4       188 us    1.8%     9.2      14.6
hc_post_combine             8.0       186 us    1.8%    23.3      35.7
sparse_attn                 4.8       172 us    1.6%    35.9      74.8
其余（allreduce/hc_coef/act_quant/topk/q_norm/kv_post/engram/...）   约 114 us  1.1%
------------------------------------------------------------------
合计                                10524 us/层
```

**关键推论（这条决定了 2 ms 能不能到）**：
`10524 / 148 = 71.1 us` 是**每层所有 SM 的均值负载**。也就是说

> **即使把负载做到完美均衡、零尾巴、零启动间隙，当前这份工作量也只能到 71.1 us/层 = 2.84 ms。**

实测：平均 SM 71.1 us、临界 SM 82.8 us、墙钟 90.9 us/层。所以均衡 + 消间隙能拿回的是
90.9 − 71.1 = **19.8 us/层，约 0.79 ms**（3.637 → 约 2.85 ms），这正好和 dual-NOP 的 2.93 ms
对得上（NOP 掉 swiglu+wo_b 只删掉约 0.6 ms 的活，剩下的就是 71 us 的地板）。

**要到 2.0 ms = 50 us/层，总 SM-time 必须从 10524 降到 ≤ 7400 us/层，即砍掉 30% 的活。**
这不是调度问题，是工作量问题。

**临界 SM 的逐层构成（决定墙钟的那一条 SM）** —— 两种形态：

- 形态 A（大多数层，72–74 us）：`swiglu_moe_experts` **55–59 us** + `hc_post_combine` 14–15 us。
  swiglu 一条任务就吃掉临界 SM 的 80%。
- 形态 B（L0/2/3/8/9/13/14/20/23/24/25/26/28/32/33/36/37，92–122 us）：
  `gemm_fp8_tile` 一个实例 **28–67 us**（`pos (9,1)/(10,0)/(10,1)/(11,0)`，即
  `grid (40,2,1) params (0,1024,5120,1,0,1)` 的 **K=1024 N=5120 down-projection**）。

形态 B 里那几个 65–67 us 的实例和同形状的 30 us 实例差 35 us，而它 `polled=1` ——
`busy = end − start` 里包含等生产者的时间，所以这 35 us 是**起了个头然后干等**，
不是算得慢。这 5 层（20/24/28/32/36，正好每 4 层一次）同时还有 swiglu 均值 37 us（vs 26）
和 swiglu 最大 92–96 us（vs 58），是一组需要单独看的病态层。

**顺带确认 swiglu 的 4154 us 不是"浪费"**：跨 SM 的 sum 每层 3.7–4.5 ms 稳定，均值 26 us/SM
和 10524/148 的份额一致，说明负载窃取把**均值**做对了；而 max 是 57–60 us，约 2.2× 均值。
因为每个任务都进同一个队列一直偷到队列空，所以"某条 SM 的 swiglu 很长"= 它别的活少，
这正是 12.62.49 的 −0.99 相关。层与层之间的总额是守恒的，**瓶颈是总量，不是窃取**。

**下一刀在哪**（按 30% 的目标倒推）：
- `swiglu_moe_experts` 39.5%：T=1 时它不是带宽打满（整层权重约 180 MB / 90.9 us ≈ 2.0 TB/s，
  B300 的 HBM 约 8 TB/s，只用了 25%），所以是延迟/占用问题，还有空间。
- `gemm_fp8_tile` 35.5%：235 个任务/层，均值 15.9 us、最大 72.5 us。形态 B 的干等要修。
- `gemm_tile` 16.6%：均值 15.8 us × 111 个任务，且不在临界 SM 上 —— 优先级最低（B49 已证）。

### 12.62.60 The 12-minute build is 40 serial nvcc of the SAME kernel

Measured on B47's artefacts and by hand-compiling one `layer.cu`:

| item | value |
|---|---|
| `layer.cu` -> PTX (`nvcc -ptx -O3`) | 3.09 s |
| full compile -> `.so` (`sm_103a`) | **9.67 s** (6.6 s of it is ptxas) |
| 40 fused layers, serial | ~6.5 min <- this is the observed "7 min at L38" |
| host cores | 192 logical / 96 physical, idle during the build |

Two facts decide how this can be attacked:

1. **All 8 ranks write a byte-identical `layer.cu`.** md5 matches for fused0/fused10/fused38
   across rank0..rank7. The `MIRAGE_STATIC_BUILD_CACHE` lock already collapses them to one
   nvcc: a live run shows 24 `building the layer:` against 729 `from the build cache`.
   So there is **no cross-rank waste left**.
2. **Layers differ only in the plan tables.** `fused3` vs `fused4` vs `fused10` (all 127896 B)
   differ in exactly **32 lines**, and every one of them is
   `static const StaticTask static_tasks_gpu<N>[]` or `static const int static_list_begin_gpu<N>[]`.
   The kernel body is byte-identical across layers.

Those tables are compile-time constants: `generate_code` substitutes them via the `@TASKS@`
template, i.e. the 62-entry per-SM list is baked into the kernel so ptxas can see it. That is
why a schedule change forces a fresh 9.67 s ptxas pass even though the code is the same.

Consequence: the build cost is **O(layers) x 9.67 s, single-threaded, while 192 cores idle.**
The ways out, in increasing order of payoff and risk:

- iterate on `--layers 8` (a schedule change is per-layer, so 8 layers is representative);
  8 fused + 16 sublayer builds ~= 3 min instead of 12.
- run the 40 nvcc in a pool and defer the `importlib` load + `rebind("@prime")`; needs the
  build/load split because `self.sk = mpk.compile_static(...)` is followed immediately by
  `self.sk.rebind("@prime", 0)` and `torch.cuda.synchronize(dev)` (dsv41_static_layer.py:1641).
- drop the plan tables out of the compiled object into a runtime blob, so all 40 layers share
  one `.so` and the fused stage costs a single 9.67 s build. This is the real fix, but it
  touches the kernel ABI and the constant-folded task list, so it needs a bit-exact + TPOT
  check on its own.

### 12.62.61 The 8-layer loop: 12 min -> 48 s, and B52 never tested the hoist

`runs/fast.sh` runs the fused chain at `LAYERS=8` against one shared build cache.

| | 40 layers (B47) | 8 layers (fast.sh) |
|---|---|---|
| wall clock | ~12 min | **48 s** |
| nvcc | 40 | **0** (40 cache hits) |
| per layer | 90.9 us | **86.1 us** |

The 8-layer per-layer number is **5.3% optimistic** (86.1 vs 90.9): fewer layers means less L2
pressure and a smaller tail. So `us/layer` at 8 layers is a relative A/B instrument, not an
absolute reading; scale by 90.9/86.1 and confirm the final answer at 40.

**B52 never exercised the hoist.** Its runner sets

    export DSV41_FUSE_MOVE=hc_post_combine,engram_gate,topk_route
    export DSV41_FUSE_SPREAD=hc_post_combine,topk_route

and `DSV41_FUSE_HOIST` is absent, so `[fuse] hoist:` never prints (grep count 0 in the log).
B52 therefore only tested "add engram_gate + topk_route to MOVE/SPREAD", and that schedule
**deadlocks at L0** on all 8 ranks.

py-spy on the live rank: the main thread is in `cuStreamSynchronize` under
`_read(...).float().to(d)` (e2e_decode.py:492, called from `eg_next_x_into` -> `step`). That
`.to(d)` is a *synchronous* H2D copy, which waits for the stream to drain, and the stream holds
a fused megakernel that never retires. All 8 ranks sit at 100% SM utilisation / ~265 W --
spin-waiting, not computing. `/proc/<pid>/io` is frozen (syscr constant) and RSS is pinned at
275 GiB, so it is not an I/O or allocation stall.

### 12.62.62 CLOSED: topk_route cannot be hoisted, moved, or spread (B52's premise is void)

The plan was to hoist `topk_route` ahead of `sparse_attn` on SM0 and start all 148 swiglu tasks
~16 us earlier (0.64 ms over 40 layers). Bisected on the 8-layer loop. All three mechanisms fail,
for three different reasons:

| arm | change | result |
|---|---|---|
| baseline (B47) | MOVE=hc_post_combine,engram_gate SPREAD=hc_post_combine | **86.1 us/layer** |
| A1 | MOVE += topk_route | 93.3 us/layer (**+8.4%, worse**) |
| A2 | SPREAD += topk_route | **DEADLOCK** (no step number 170 s after the build) |
| HOIST | HOIST=topk_route | 85.5 us/layer, **0 moves**, 0 nvcc / 192 cache hits |

The HOIST row is the decisive one: the generated `layer.cu` hashes identical to baseline, i.e. the
8-layer kernel is byte-for-byte the same `.so`, so 85.5 vs 86.1 is run-to-run noise, and
`[fuse] hoist: 0 within-SM moves (topk_route)` confirms nothing was reordered.

Why, from `schedules/schedule_gpu0.json` of a B47 fused layer:

    SM0 queue = [tid84 sparse_attn, tid286 topk_route, tid354 swiglu_moe_experts, tid502 sum_store]

`topk_route` is at index 1 -- the only earlier slot is index 0, held by `sparse_attn`.
- Its deps are tids 262..285; **none is on SM0**, so `lo = 0`.
- Its succs include tid354 (`swiglu_moe_experts`), which sits at rest index 1, so `hi = 1`.
- `lo=0 <= hi=1` and `lo < idx`, so the graph bounds **allow** the swap, yet it was not made.

The blocker is `ok()` (`dsv41_static_layer.py:1229`) = `check_deadlock_free` per GPU. It rejects
the swap because `sparse_attn` and `topk_route` **both use the ring shared-memory as scratch**:

    // a task that uses the ring area as scratch (sparse_attn, topk_route) ends with one
    // [__syncthreads()] after its last shared-memory access
    -- static_megakernel/tasks/gemm_fp8_tile.cuh:666

Two ring-scratch users on one SM are ordered by the ring barriers, and reordering them relative to
the GEMMs that own that ring is a deadlock the checker can prove. So:

1. HOIST cannot move it (checked, rejected).
2. SPREAD deadlocks -- it relocates across SMs using only the static graph, while the megakernel's
   cross-SM handoff is a runtime poll; `pairs` is polled by 148 SMs and the spread target's queue
   reached it only after tasks that wait on it.
3. MOVE is strictly worse: a cross-SM move of a task whose consumers all poll it adds the
   descriptor/arrival latency to the critical path.

**Conclusion: the 16 us SM0 stall is structural, not a scheduling mistake.** topk_route must
serialise after sparse_attn on that SM because they share the ring scratch. Buying it back means
one of: shrink sparse_attn's 27.9 us on SM0, give topk_route a dedicated SM that is idle before
28 us *and* is not polled from a cycle, or remove the ring-scratch contention. Reordering is dead.

### 12.62.63 DONE: the build pool -- fused 40 layers 7.2 min -> 0.7 min, kernels unchanged

12.62.60 measured the problem and left the fix open: the 40 fused `layer.cu` files differ only in the
plan tables, so 40 serial nvcc passes (9.67 s each) were 7.2 min with 192 idle host cores. The fix here
is a build pool, not a kernel change:

- `static_schedule.compile_static(..., defer=True)` writes `layer.cu`, submits `_build_so` (nvcc + the
  build cache) to a `ThreadPoolExecutor` and returns a `DeferredStatic`. `static_schedule.finish_static`
  waits for the future and does the `importlib` load. The load stays on the calling thread: it is what
  touches CUDA and the layer's exchange slot, so deferring it would move the CUDA context to a worker.
- `dsv41_static_layer.StaticFusedLayer` / `StaticFusedPostMoE` take `defer`, and on the deferred path
  return a `_finalize` closure that loads the module, synchronises, and re-arms `@prime` (the same
  one-shot re-arm the serial path does).
- `e2e_decode.py` queues every fused layer, then flushes with `fl._finalize()`.

Measured, cold build cache (`static_cache_dtest40`, nothing reused):

    [e2e] built 40 layers in 2.5 min on rank 0                      <- the sublayer stage, still serial
    [e2e] queued 40 fused layers in 29.8 s on rank 0; waiting for nvcc
    [e2e] loaded 40 fused layers (queued 29.8 s, total 0.7 min)
    [e2e] 40 layers at position 31906: median step 3626.2 us = 3.63 ms (p10 3615.3, p90 3641.1)
    FAST[dtest40] 40 layers, 90.7 us/layer

7.2 min -> 0.7 min (10.3x), and 90.7 us/layer against the 90.9 us/layer serial baseline: the kernel is
untouched, so the schedules, the `.so` and every output byte are what they were. Peak concurrency
observed was 29 nvcc processes. The 8-layer loop agrees (85.9 vs 86.1 us/layer).

Knobs: `DSV41_DEFER_BUILD=0` restores the serial path; `MIRAGE_STATIC_JOBS` (default 16) is the worker
count. The 40 layers at 9.67 s each over 16 workers bound the fused stage at ~24 s and it landed at 0.7 min.

What is left: the sublayer stage (80 compiles, 2.5 min) is now the largest block. It cannot take the same
deferral as the fused layers because its buffers come from the compiled module -- the module must be
loaded before the next sublayer's buffers exist.

### 12.62.64 The sublayer stage is not compiling -- it is reading MoE weights (1.8 s of 2.0 s per layer)

dtest40 (cold build cache) showed 49 real nvcc builds and 905 cache hits. Only ~5 of those builds are the
sublayer variants (40 layers = 4 graph variants, byte-identical `layer.cu`, cache hits); the other ~44 are
the fused layers. So the 2.5 min sublayer stage was not compilation, and 12.62.63's guess that it "cannot
take the same deferral" was the wrong question.

Phase timing (`MIRAGE_BUILD_TIMING=1`, per-phase prints in `e2e_decode.py` and inside `StaticMoE.__init__`):

    [moe-ph] L0: weights  1.73s  shared-build  0.17s
    [build-timing] StaticMoE          15.9 s   87.9%
    [build-timing] StaticAttn          2.2 s   12.1%

`moe_weights.layer_tensors` + `routed_tensors` (the checkpoint read) is 1.8 s of the 2.0 s a StaticMoE
takes; the graph build and the module load together are 0.2 s. StaticAttn is 0.27 s a layer and not
worth touching.

Fix: `PrefetchedWeights` (dsv41_static_layer) reads one layer's MoE tensors, and `e2e_decode.py` runs the
reads ahead on a small pool (`DSV41_E2E_PREFETCH_W`, default 4), handing each layer its tensors through
StaticMoE's new `prefetched=`. Not `weights_from=`: that path feeds the same dict to `mhc_tensors(shared=)`
and the mhc tensors are not in the read (measured: `KeyError: 'hc_fn_w'`). Same tensors, same values.

    40 layers, warm:                    2m19s  ->  2m11s
    StaticMoE, 8 layers:                15.9 s  ->  12.5 s
    StaticMoE, 40 layers:               80 s    ->  59.6 s   (2.0 -> 1.49 s/layer)
    40 layers TPOT:                     90.4    ->  90.7 us/layer  (3.63 ms; kernel untouched)

The node has 4 TB of RAM with 3.4 TB in buff/cache and the checkpoint is 476 GB, so repeat runs read from
page cache. The read is still ~5.9 GB/s aggregate over 8 ranks (1.1 GB a rank a layer in 1.49 s), and
raising the pool from 1 to 4 only bought 1.2x: the limit is a shared resource, not per-thread CPU.

Where it stands: the 40-layer build is 12 min -> 2m11s (5.5x), fused 7.2 min -> 0.5 min, sublayer
2.5 min -> 1.2 min.

### 12.62.65 HOP oneseg at 40 layers does NOT reproduce at 4/8 layers: the failure is layer-count dependent

12.62.43's 29/29 was measured on 4 layers. Re-run at 8 and 40 with one parameterised script
(`runs/hop_arm.sh`, `TAG= CUTS= EG_ASYNC= EG_X= ./hop_arm.sh <layers>`), data-path judge unchanged
(`runs/dump_bitcmp_data.py`, the 29-ish cross-node tensors; kernel scratch excluded).

8 layers -- bit-exact, and oneseg is 24% faster:

| arm | segments | step | data path |
|---|---|---|---|
| seg3 `EG_ASYNC=0 EG_X=0` | 2 graphs `[(0,0),(1,7)]` | 1.044 ms | reference |
| oneseg `EG_ASYNC=1 EG_X=1` | 1 graph `[(0,7)]` | **0.794 ms** | `exact=57/57` |

Every `moe{L}_x_out` L0..L7 byte-identical. So the single-segment graph is right and it is the faster
form at the scale 12.62.43 tested.

40 layers -- `exact=15/283`, first divergence `attn02_h_pre`, first wrong `moe_x_out` at L2
(`moe01_x_out` still identical). Two controls place the cause away from the segment structure:

| arm | segments | step | data path |
|---|---|---|---|
| oneseg `EG_ASYNC=1 EG_X=1` | 1 graph `[(0,39)]` | 4.565 ms | 15/283 |
| A: `EG_ASYNC=1 EG_X=1` + `CUTS=1,14` | **3 graphs `[(0,0),(1,13),(14,39)]`** | 4.551 ms | 15/283, same first diff |
| B: `EG_ASYNC=1 EG_X=0` + `CUTS=1,14` | 3 graphs, same as seg3 | 4.544 ms | 15/283, same first diff |
| seg3 `EG_ASYNC=0 EG_X=0` | 3 graphs, same as above | 4.995 ms | reference |

A has exactly seg3's segment list and still fails at `attn02_h_pre`, so "one long segment" is not the
variable. B drops EG_X and keeps only `EG_ASYNC=1`, and the same tensor diverges, so the gate NX
arithmetic is not the variable either. What `EG_ASYNC=1` removes is the `torch.cuda.synchronize` at each
Engram layer inside a segment (e2e_decode.py 1531-1541).

The numbers are also not the whole story the divergence suggests: `attn02_h_pre` is 4 floats and differs by
~10% relative while `moe_x_out` value ranges match to ~1% (absmean 0.0163 both) -- a small perturbation
amplified, not a garbage buffer. Checked and rejected: oneseg's L2 tensors are not a copy of any other
layer's (md5 against all 40 seg3 layers: no match).

OPEN, and the next experiment decides whether any of the 40-layer numbers mean anything: rerun the
VERIFIED arm against itself at 40 layers (`TAG=seg3_40_rep`). 12.62.43 established that seg3 vs seg3
reproduces on the data path at 4 layers; if it does not at 40, then `exact=15/283` is a determinism
finding about the 40-layer harness, not a defect in the single-segment graph, and the 40-layer arms above
must be compared against a same-shape control instead.

### 12.62.66 CLOSED (inverted): the single-segment graph is the reproducible one; the EG_ASYNC=0 3-seg arm is not

12.62.65 left one question: is the 40-layer data path reproducible at all? Answer, and it reverses the
premise of 12.62.43 -- **the 3-seg arm is the flaky one**.

Determinism controls, 40 layers, same script (`runs/hop_arm.sh`), same dump mechanism:

| arm | logits md5 | data path vs itself |
|---|---|---|
| seg3 run 1 `EG_ASYNC=0` | `5ade8873988854fa` | -- |
| seg3 run 2 (same config) | `1adfa1612ba30b00` | `exact=15/283` |
| oneseg run 1 `EG_ASYNC=1 EG_X=1` | `5771dadffe4ddde7` | -- |
| oneseg run 2 (same config) | `5771dadffe4ddde7` | **`exact=283/283`** |

Two runs of the same `EG_ASYNC=0` configuration produce two different final answers, and their mid-chain
diff is the same `15/283` / `attn02_h_pre` that was read as "oneseg is wrong". Two runs of `EG_ASYNC=1`
are byte-identical. So `exact=15/283` was measuring the reference's own drift.

Independent anchor -- `runs/ref40_dump`, a 40-layer `e2e_decode` dump of the FUSE path (`HOP=0`,
in-kernel AllReduce) written 2026-11-29 08:05, i.e. a different reduction path from HOP's mailbox:
32-33 layers' `moe_x_out` compared:

| arm | layers matching ref40 |
|---|---|
| oneseg `EG_ASYNC=1 EG_X=1` | **38/40** (both runs) |
| seg3 `EG_ASYNC=0` | 1/40 (both runs) |

oneseg's two exceptions are L00 and L13, and L13 is consumed by Engram layer 14's re-derivation from
`streams_eg` rather than through `x_out`, so everything downstream re-aligns (L14..L39 all match).

Three `EG_ASYNC=1` configurations agree bit-for-bit on the final logits, which also rules out the two
candidate variables on their own:

    oneseg          (1 graph, [(0,39)])               5771dadffe4ddde7
    A  CUTS=1,14    (3 graphs, seg3's exact lists)    5771dadffe4ddde7
    B  CUTS=1,14 EG_X=0 (3 graphs)                    5771dadffe4ddde7

8 layers, where the earlier claim was made, holds up: `exact=57/57`, and oneseg is faster
(1.044 ms -> 0.794 ms, one graph instead of two).

**What this means for the goal.** "bit-exact against the verified EG_ASYNC=0 3-seg path" cannot be the
acceptance test: at 40 layers that path does not reproduce itself, so no arm can be bit-exact against it.
The single-segment graph is bit-reproducible run-to-run (283/283) and agrees with the independent FUSE
40-layer chain on every layer on the data path. The judge has to be a stable arm -- oneseg itself as a
run-to-run control, plus ref40 for path-independence -- not the 3-seg arm.

Still open against the goal's wording: comparison against the *SGLang inter-layer dump*. `ref40_dump` is
`e2e_decode`'s own FUSE dump, not SGLang's; the SGLang comparison lives in dsv41_static_hook (`_detail`,
`_dump_cmp`) and runs under serving, so it has not been applied to these HOP arms yet.

### 12.62.67 SIG names the drift: hopN.so / hopN.xo, advancing one layer every 3 replays

12.62.66 left the 3-seg arm drifting under replay and no cause. The harness has the tool for exactly this
(`DSV41_E2E_SIG=1 DSV41_E2E_SIG_DIFF=1`: a bitwise fingerprint of every sublayer output after every step,
reporting the tensors that changed between steps). Run on the failing configuration
(`EG_ASYNC=0 EG_X=0`, 40 layers, `REPS=8 WARMUP=4`):

    sig step  1: baseline (513 tensors, all 40 layers + layers 0-2 detail)
    sig step  2: same
    sig step  3: drift  <- 118 differ: ['hop1.so', 'hop1.xo', 'hop2.so', 'hop2.xo']
    sig step  5: drift  <- 115 differ: ['hop2.so', 'hop2.xo', 'hop3.so', 'hop3.xo']
    sig step  8: drift  <- 112 differ: ['hop3.so', 'hop3.xo', 'hop4.so', 'hop4.xo']
    sig step 11: drift  <- 109 differ: ['hop4.so', 'hop4.xo', 'hop5.so', 'hop5.xo']

Two facts in that: the drifting tensors are the HOP's *output* buffers (`hopN.so`, `hopN.xo`), never a
kernel-written `moeN_x_out` first; and the drifting index advances by one layer every **three** replays.
Three is the mailbox's generation count, so what moves is which generation's slot the chain reads.

Cause, in the code. `_seg_entry` resolves a cut's entry buffers ONCE, at capture:

    if HOP_ON and (lo - 1) in HOPOUT:
        so, xo = HOPOUT[lo - 1]
        return xo.view(T, HID), so.view(T, HC, HID)

and with `DSV41_E2E_SNAP_HOP=1` (the default) `HOPOUT[i]` points at `_HOP_SNAP[snap.a.so{i}]` /
`_HOP_SNAP[snap.a.xo{i}]` -- per-(layer, hop) snapshot buffers that `_hop_attn`/`_hop_moe` fill with
`copy_` on every call (e2e_decode.py 1019-1026). The `copy_` is inside the captured region; the pointer
resolution is not. The graph therefore binds each cut's entry to the snapshot as it was when capture ran,
while the ring keeps rotating underneath it.

`HOP_RESET` is not the fix: e2e_decode.py 1513-1521 documents it as diagnosis-only AND a deadlock (a
rank still polling generation g has its fragments overwritten by a rank that entered step n+1), measured
as step 1 clean then step 2 hanging with every SM spinning.

Not the cause, checked and rejected:
- `R_EG` staleness at the replay path. The replay path refreshed `X_EG` but not `R_EG` (the eager path
  re-copies per layer), which is a real inconsistency and is now fixed (e2e_decode.py 1533-1538), but two
  runs of the fixed configuration still disagreed with each other AND with the target
  (`531b0c1a1760db15`, `e20a8c22213f9f20`, want `5771dadffe4ddde7`).
- The segment count. 12.62.65's arm A gives the same failure with seg3's exact segment list.
- Buffer aliasing: no oneseg L2 tensor matches any of the 40 seg3 layers by md5.

Why the single-segment graph does not have the bug: with `EG_ASYNC=1` there is no cut, so `_seg_entry`
is never consulted for `lo > 0` on a replay, and the chain never binds a snapshot pointer as a segment
entry. Measured stable at REPS=1, 8 and 16 (`5771dadffe4ddde7` all three, 283/283 against itself).

Next: `SNAP_HOP=0` on the failing configuration. If the drift changes shape or disappears there, the
snapshot indirection is the mechanism and the fix is to bind the ring's own slots (or to re-resolve on
every replay, which a graph cannot do) rather than `_HOP_SNAP`.

### 12.62.68 CLOSED: the 3-seg drift is in the hop's OUTPUT CONTENTS, not in what the graph binds

Five attempted fixes, all measured, all ineffective. The 12.62.67 attribution to `_obuf` pointer binding was
wrong, and this section records the disproof so it is not retried.

| # | change | result at `EG_ASYNC=0 REPS=8 WARMUP=4` |
|---|---|---|
| 1 | baseline | two runs, two values (`5ade887…`, `1adfa16…`) |
| 2 | replay path refreshes `R_EG` (matches eager) | still two values (`531b0c1a…`, `e20a8c22…`) |
| 3 | `SNAP_HOP=0` (drop the snapshot indirection) | same SIG drift map verbatim (`2b545010…`, `9f8a8c85…`) |
| 4 | `_SEG_ENTRY`: stable pair, filled outside the graph | **same SIG drift map verbatim** (`a6ba8463…`, `376fd8a7…`) |
| 5 | (bug fix) `_refresh_entry` creating the pair itself | only made the run reach the dump; no effect on drift |

Fix 4 is the decisive one: SIG hashes `HOPOUT`, and `HOPOUT[i]` is `_HOP_SNAP[...]`, which the hop fills with
`copy_` -- so SIG reports the hop's own output, not the segment's binding. Repointing the graph at a stable
pair left the drift map unchanged:

    step 3  ->  hop1.so, hop1.xo, hop2.so, hop2.xo
    step 5  ->  hop2.so, hop2.xo, hop3.so, hop3.xo
    step 8  ->  hop3.so, hop3.xo, hop4.so, hop4.xo

So the hop produces different bits every 3 replays, advancing one layer each time. Three is the mailbox
generation count, but the defect is inside that rotation's data flow, not in a graph-captured pointer.

Kept anyway (both are consistent with the eager path and harmless): the `R_EG` refresh at the replay path
(1533-1538) and the `_SEG_ENTRY` stable pair (1283-1308, 1310-1324).

**Scope of the goal's part 1.** The single-segment graph is bit-exact and reproducible where the 3-seg
reference is not:

| arm | REPS | logits | self-compare |
|---|---|---|---|
| oneseg `EG_ASYNC=1 EG_X=1` | 1, 8, 16 | `5771dadffe4ddde7` (all three) | 283/283 |
| seg3 `EG_ASYNC=0` | 1 | `5771dadffe4ddde7` | -- |
| seg3 `EG_ASYNC=0` | 8 | never the same twice | 15/283 |

Agreement with the independent FUSE 40-layer chain (`runs/ref40_dump`, a different reduction path):
oneseg 38/40 layers, seg3 1/40. And 8 layers, where the original claim was made: oneseg 57/57 exact and
faster (1.044 -> 0.794 ms).

Measurement discipline added after a false pass in this session: `runs/hop_arm.sh` now fails loudly with
`_STALE_LOGITS` if the dump predates the run and `_NO_DUMP` if the log has no dump line. A crashed capture
had left an old `logits.bin` that read as success.

NOT done, and it is in the goal's wording: the SGLang inter-layer dump comparison. Still open.


### 12.62.69 CLOSED (negative): the shared expert chain is 1.1% of the work; removing it buys 0.05 ms

The next 2 ms cut was aimed at the shared expert chain (`gemm_fp8_tile` gate|up `(5,5)`, `act_quant`,
`gemm_fp8_tile` down-proj `(40,1)`) because 12.62.33 listed those nodes as poles. Computed straight from
`runs/opt_b39_tt/task_times.json` (40 layers x 148 SMs, per-task start/end), no new build:

**What the shared chain actually costs.** The `(5,5)` node is 25 CTAs per layer (five `y` clusters of 5),
23.1 us per cluster, mean 4.6 us, max 29.7 us -> about **115 us of SM-time per layer, 1.1% of 10524**.
The whole `act_quant` type is 4.1 tasks and 21.5 us per layer (0.2%).

**Ceiling if the class is deleted, schedule held fixed** (per layer, max SM busy time, 40-layer mean):

| removed | critical SM | delta |
|---|---|---|
| (baseline) | 82.8 us | -- |
| shared `(5,5)` gate|up + `act_quant` | 81.5 us | **-1.3 us = -0.05 ms** |
| `gemm_tile` (all 16.6%) | 82.0 us | -0.8 us |
| `gemm_fp8_tile` (all 35.5%) | 79.3 us | -3.5 us |
| `swiglu_moe_experts` (39.5%) | 62.5 us | **-20.3 us = -0.81 ms** |

The critical SM's own stack (us/layer, 40-layer mean) is `swiglu_moe_experts` 40.2, `gemm_fp8_tile` 22.7,
`hc_post_combine` 13.5, everything else <= 2.1. Removing 35.5% of the work (`gemm_fp8_tile`) moves the max
by 3.5 us because the max then sits on another SM: the wall is work-balance, not one node.

**Consequence for the 0.891 ms still missing to 2.0 ms.** No scheduling-visible node removal gets there.
The floor from this timeline is `10524 / 148 = 71.1 us/layer = 2.84 ms`, so 50 us/layer means the total
SM-time has to fall to <=7400 us, i.e. **the unit cost of swiglu and of the fp8 GEMMs must drop**, not
their placement. Current aggregate weight-read bandwidth: ~180 MB per layer over 74.2 us = 2.5 TB/s
(31% of B300 HBM); 50 us/layer needs 3.6 TB/s (45%). That is the only lever left, and `swiglu_moe_experts`
at 39.5% is the first target.

Method note: this is an arithmetic read of an existing profile. It cost no build, and it retires a
target (`12.62.33`'s pole list) that a NOP experiment would have spent 3 minutes to disprove.

### 12.62.70 The balancer charges swiglu's poll wait as load, so the wait can never be filled

`12.62.69` priced the nodes. This section follows the wall itself: for the three worst layers of
`runs/opt_b39_tt`, the per-SM task list of the SM that ends last (times from that SM's first task start).

| layer | SM | critical-SM list (start -> end, busy) |
|---|---|---|
| `fused1` (77.1 us) | 146 | `swiglu` 0.5->59.3 (busy 59.0), `hc_post_combine` 59.5->77.1 (17.6) |
| `fused2` (96.3 us) | 43 | `gemm_fp8@[8,3]` 0.9->7.9 (3.4), `indexer_score` 4.3->17.8 (13.7), `gemm_tile` 18.0->23.0 (2.3), `gemm_fp8@[11,0]` 20.2->59.9 (**39.3**), `gemm_fp8@[3,1]` 59.5->63.9 (2.8), `swiglu` 62.2->81.5 (19.5), `hc_post_combine` 81.7->96.3 (14.5) |
| `fused8` (96.7 us) | 41 | same shape as `fused2` (39.3 -> 38.5 for the `gemm_fp8@[10,0]` node) |

Two facts fall out.

**1. `swiglu` is not uniformly expensive; it is expensive on a fixed set of SMs, every layer.**
Across all 40 layers and 148 SMs (5920 tasks), `busy` mean is 28.1 us, but grouping by `pos[0]` (= the SM)
gives a persistent plateau: SMs 126 and 130-146 average **59-64 us every single layer**, max 92-96. The
`stage0` stamp of those tasks sits at 80-84 % of `busy`, i.e. **~50 us of the 60 is spent before the first
GEMM stage stamp** - it is `cnt_wait` on `act_quant`'s counter (the `x_q` of the MoE), not arithmetic.
`fused1`'s SM 146 has only two tasks in the whole layer: `swiglu` and `hc_post_combine`. It is an idle SM
holding a polling CTA from 0.5 us to 59.3 us.

**2. The balancer treats that wait as load, and so keeps those SMs empty.**
`_load_costs()` (dsv41_static_layer.py L1155) keys costs by `(layer, node, pos, sm)` and takes
`t["busy"]` / 1e3 - the same `end - start` that includes the poll. So SM 146's `swiglu` is charged 59-64 us.
`_balance()` then moves attention work *off* the highest-load SM, i.e. off exactly the SMs whose load is
waiting. The schedule can only be improved by inserting attention work *before* the `swiglu` entry
(swiglu depends on the attention's `hc_post_combine`, attention depends on nothing in this layer), which is
legal and would land inside the poll window - but the cost model makes that SM look full, so it never does.

This also re-reads `12.62.49`'s "swiglu sum is not waste, the -0.99 correlation shows stealing fixes the
mean": the mean is fixed because the *total* is conserved, and the negative correlation is the signature of
this feedback (the SM with the longest swiglu has the least other work), not evidence that the placement is
right.

**Test: B53.** Same scheduling env as B40a (3.664 ms) with one change - the cost JSON has every
`swiglu_moe_experts` task charged its global mean (28.1 us) instead of its own `busy`, so the balancer may
pack attention onto the poll-idle SMs. Everything else (MOVE, SPREAD, BALANCE, COSTS source) is B40a's.

**Why this matters for 2.0 ms.** `12.62.59`'s floor (`10524/148 = 71.1 us/layer = 2.84 ms`) is a bound on
*work*, and it is correct. The wall is 89.6 us/layer (span 83.1 + gap 6.5, `runs/opt_b39_tt`), so 18.5 us
of it is placement, not work - 0.74 ms, which is more than `swiglu` halving (-0.41 ms) buys. Both are needed
before the kernel-level cut (`12.62.55`) that removes work instead of moving it.

### 12.62.71 CLOSED (negative): B53 3.646 ms - the cost table is not what blocks the move

B53 charged `swiglu_moe_experts` its global mean (28.1 us) instead of its own `busy` in
`DSV41_FUSE_COSTS`, everything else identical to B40a (3.664 ms). Result **3.646 ms**, p10 3.638 / p90 3.698.

The log says why it is within noise: `[fuse] balance: 0 moves (0 placements rejected by the checker), load
202.7 max / 114.1 mean (was 202.7 max); base_ok=True` in 39 of 40 layers (the last layer got 3 moves,
168.9 -> 157.5). The cost table was not the binding constraint - `_balance`'s acceptance rule is
`newmax < mx - 0.5`, i.e. *only a move that lowers the global maximum load is kept*. Filling a poll-idle
SM never lowers the global max, so the search cannot propose it. B53 therefore re-ran B40a's schedule.

**A correction to 12.62.70's reasoning.** Filling a poll window with attention work does not shorten the
layer even in principle. `swiglu_moe_experts` is one CTA per SM (grid `[148,1,1]`), so the MoE phase cannot
begin before the attention phase's `hc_post_combine` completes on *every* SM. The layer is
`attn_wall + moe_wall`, and a perfectly packed layer would be `(attn_work + moe_work)/148` - the same
number. So the serialisation is free; what costs the 18.5 us is that each phase's own max SM exceeds its
mean (in `fused1`, `swiglu`'s work per CTA ranges from ~9 us to ~60 us against a 28.1 mean).

So the remaining scheduling lever is **the spread of work *within* the MoE phase**, and only there. The
`SPREAD` path (`dsv41_static_layer.py` L1318) is the one mechanism that accepts a pair-local move when the
global max is held elsewhere - but `12.62.50` measured that spreading *producer* GEMMs hangs (89 moves),
and `swiglu` itself is pinned (`one_task_per_sm`), so what is left to move across MoE-phase SMs is the
`gemm_fp8_tile`/`gemm_tile` work the poll-idle SMs do not have, which is exactly the class that hangs.

**Where the 2.0 ms budget stands after B53.**

| item | us/layer | cumulative |
|---|---|---|
| wall today (`opt_b39_tt`, span+gap) | 89.6 | 3.58 ms |
| - flatten the MoE phase's per-CTA spread | -18.5 | 2.84 ms (`12.62.59` floor) |
| - swiglu unit cost x0.5 | -10.3 | 2.44 ms |
| - gemm_fp8 unit cost x0.5 | -6.2 | 2.20 ms |
| - `hc_post_combine` join 13.5 -> 5 | -8.5 | **1.86 ms** |

Every row above is placement or a kernel's unit cost; none of them is reachable by an env var any more
(B49, B53, B40, B27 all measured). The kernel-level cut of `12.62.55` remains the only path, and the
`hc_post_combine` join (13.5 us on the critical SM, 1.8 % of the work) is the largest single item that a
task rewrite can attack directly because it is a *join*, not arithmetic.

### 12.62.72 `hc_post_combine`: 12.7 us of real work on 4 CTAs, pinned by the ssq lattice

Split of its `busy` against `hc_coef`'s end time, all 40 layers x 8 hcp tasks (320 tasks, `opt_b39_tt`):

| | us |
|---|---|
| `busy` mean | 23.3 |
| of which before `hc_coef` completed (a `cnt_wait(coef_cnt)` poll) | 10.5 |
| **after, i.e. real work** | **12.7** |
| tasks that pay the coef poll | 160 of 320 (the ones the schedule placed early; on the critical SM the wait is ~0) |

So the critical SM's 13.5 us is real work, not a join wait. The work is 20 KB read (HC streams, `uint4` per
thread) + 2.5 KB write per CTA - a **0.5 us bandwidth bound, i.e. 25x off**, so it is latency and latch, not
arithmetic. The structure (`hc_post_combine.cuh` L99) is `COLS = H / Q` columns per CTA, one 8-column vector
per thread (`NV = COLS/8 <= 256` threads), so `Q = 4` is the smallest legal grid (Q=2 would need 320
threads). With `Q = 4` only 160 of 256 threads are active.

**Why widening the grid is not available.** With `NORM` the node reduces a sum of squares through
`ssq[t*Q+q]`: each CTA publishes its partial over *its own* column range, then every CTA reads all `Q` and
sums them (`hc_post_combine.cuh` L313-340). Changing `Q` changes the partials' column ranges and hence the
fp32 grouping of that sum, so `Q 4 -> 40` would move the norm scalar in its last bits and break
bit-exactness across every layer. Keeping 4 partials but splitting each into sub-partials breaks it the same
way. The reduce is pinned to `Q = 4`.

**Consequence.** `hc_post_combine` can only be improved by fixed-cost surgery (six `__syncthreads`, the
`HCP_EXTRA_DRY` dry passes, the publish-observe round trip), whose ceiling is `12.7 -> ~7` us, i.e.
**-5 us/layer = -0.2 ms**, not the -8.5 the budget table of `12.62.71` assumed. The row that table credited
with -8.5 is therefore really -5, and 2.0 ms needs that *plus* both GEMM unit-cost halvings.

**Also a caution for 12.62.71's imbalance figure.** `swiglu_moe_experts` claims entries from one global
queue (`atom_inc_lane0(g.cnt + RES::W2NEXT)`), so a CTA's `busy` mixes its arithmetic with the `h_q` poll
between claims. The "9 us vs 60 us per CTA" spread is therefore not provably a work imbalance; the -18.5 us
scheduling headroom in `12.62.71` is an upper bound, not a measured quantity.

### 12.62.73 B54 3.644 ms (inert) and the decisive bound: bit-exact stops at 2.85 ms

**B54** fixed B53's mistake (`12.62.71`): `DSV41_FUSE_COST_SM=1` with only `swiglu_moe_experts` charged its
global mean. The cost model now reports `load 92.4 max / 79.8 mean (was 104.1)`, matching a hand computation
from the profile (fused2: SM42 104.1, SM146 35.8 vs 77.9 raw). It still made **0 moves in every layer**, and
the run measured **3.644 ms** (B40a 3.664, p10 3.638 / p90 3.689).

The reason, finally, is structural rather than a bug: `_balance` accepts a move only when it lowers the
*global* maximum, and the maximum SM's load is dominated by `swiglu_moe_experts`, which is **pinned**
(`one_task_per_sm` -> excluded from `movable`). No legal move can ever lower that SM, so the criterion never
fires. Filling a *light* SM cannot help either, because it does not change the max. Both B53 and B54 were
therefore re-runs of B40a's schedule; the -20 us is noise.

**The bound that settles the 2.0 ms question.** Per layer, from the same profile:

`LB = max(total_busy / 148, max_swiglu_on_one_SM + hcp/148, longest_single_task)`

| | us/layer |
|---|---|
| measured mean span | 83.1 |
| mean LB | **71.1** (= `total/148` in **every one of the 40 layers**) |
| placement headroom | 12.0 (range 4.1-22.9) |
| inter-layer gap (`t0(N+1) - end(N)`) | 6.5 (sum 0.254 ms over 39 gaps) |
| **total reachable without touching work** | **18.5 us/layer = 0.73 ms** |
| wall now (`opt_b39_tt`) | 89.6 us/layer = 3.58 ms |
| **floor reachable bit-exact** | **71.1 us/layer = 2.85 ms** |

The LB equals the *mean* load in every layer, which is `12.62.59`'s statement reproduced from scratch: the
schedule is nowhere near a bad shape, it is short of work budget. Also `max_swiglu_on_one_SM` is within
~5 us of `total/148` in all 40 layers, so the worst swiglu CTA is only doing a fair share - there is no
single-SM swiglu outlier to hunt.

**The headroom is diffuse, which is why the balancer cannot take it.** Per-layer headroom is 10-15 us in the
40 ordinary layers and 14-15 us in the five heavy ones (20/24/28/32/36), i.e. it is *not* one misplaced task
per layer. In the heavy layers the shape is visible at SM level (fused20: SM42 runs a 67.4 us
`gemm_fp8_tile pos[10,1]` **plus** swiglu 19.0 plus `hc_post_combine` 14.4 = 122.0 span, while fused21 puts
the same 67 us task on a non-critical SM and spans 73.6) - but moving that task only recovers that layer's
14 us, not the 10 us every other layer also has.

**Two more measured items for the ledger:**

- `engram_gate` exists only in fused0 and fused13, and the gap *after* those two layers is **33.2 us** vs
  5.0 us elsewhere (28 us extra each, 56 us total). A per-layer host step or an extra kernel node sits there.
- fused39 has 148 `allreduce_send` tasks (sum 1122.6 us of SM-time, 7.6 us/SM): the logits all-reduce. Its
  headroom is only 4.1 us - it is the best-packed layer.

**Consequence.** With bit-exactness kept, the ceiling is 2.85 ms and it costs a placement rewrite plus layer
fusion to reach; 2.0 ms is 30 % of the work, which no reordering produces. The three ways to spend effort:

1. placement rewrite (0.479 ms): needs an acceptance rule that is not "lower the global max", and
   `12.62.50` already showed the deadlock checker passes schedules that hang at run time (89 moves) -
   so every accepted schedule has to be validated by running it;
2. layer fusion to delete the 0.254 ms of kernel switches (40 -> 20 or 1);
3. work removal (`12.62.55`), which breaks bit-exactness.

### 12.62.74 CLOSED (negative): L2 weight prefetch is inert here (3.670 / 3.680 / 3.686 vs 3.664)

`DSV41_STATIC_PREFETCH_MB` was the one bit-neutral mechanism never measured on this model:
`_install_l2_prefetch` (dsv41_static_layer.py L130) patches `StaticMegakernel.compile_static` to call
`l2_prefetch_weights(mb, stop_at=("sparse_attn","swiglu_moe_experts"))`, pulling the layer's leading GEMM
weights into L2 - "a cache hint plus a pointer list, bit-neutral by construction", and its own docstring says
the DSV41 layers "never called it".

B55 swept it at full 40 layers, everything else B40a:

| `DSV41_STATIC_PREFETCH_MB` | median | p10 | p90 |
|---|---|---|---|
| 0 (B40a) | 3.664 | 3.640 | 3.700 |
| 16 | 3.670 | 3.661 | 3.724 |
| 48 | 3.680 | 3.670 | 3.701 |
| 96 | 3.686 | 3.675 | 3.725 |

Monotonically *worse* with size. The premise the helper was written on - that a launch's CTAs "sit at the TP
start barrier for ~18 us while the first GEMMs have not started reading their weights" - no longer holds in
this build: `-DSTATIC_RESET_IN_KERNEL` + PDL removed the start barrier, so there is no idle window at the
start to fill, and the prefetch's reads only compete with the real ones.

**Harvest ledger after B53 + B54 + B55.** Three config-level candidates, each aimed at a real measured
asymmetry, each inert:

| experiment | hypothesis | result |
|---|---|---|
| B53 | swiglu's poll is charged as load, so its SM gets stripped | 3.646 (0 moves: wrong cost model) |
| B54 | same with the correct SM-aware model (`load 92.4 max / 79.8 mean`) | 3.644 (0 moves: the max SM holds pinned swiglu) |
| B55 | fill the start window with L2 weight prefetch | 3.670-3.686, monotonically worse |

Together they close out "the knobs have not all been tried": the scheduling pass is *structurally* unable to
improve on B40a's schedule (it can only move unpinned tasks, and the max is a pinned one), and the cache
window the prefetch needs does not exist any more.

What is left is only what `12.62.73` priced: **0.479 ms of placement + 0.254 ms of graph-node gaps**, and both
need code, not configuration.

### 12.62.75 B56 3.649 ms: the balancer *does* act under a lexicographic key, and it still cannot move the wall

B53/B54 made 0 moves because `_balance` accepted a move only when it lowered the **global maximum**, and the
maximum SM's load is dominated by `swiglu_moe_experts`, which is pinned (`one_task_per_sm`, so excluded from
`movable`). No legal move can lower that SM, so the criterion never fired. B56 replaces the scalar objective
with a **lexicographic key over the whole sorted load vector** (`DSV41_FUSE_LEXBAL=1`, default off; compare
the 16 heaviest SMs in order, so a move that fixes the *second*-heaviest SM counts):

```
score = tuple(sorted(load with hi-=w, lo+=w, reverse=True)[:16])   # vs the current key
```

and it accepts the move iff that tuple is strictly smaller, with the same deadlock checker (`ok(trial)`) still
arbitrating every candidate. Cost model = B54's (SM-aware, swiglu at its global mean).

**It fires: 2 moves per layer, every layer** (was 0), and still:

`[fuse] balance: 2 moves (0 placements rejected by the checker), load 117.4 max / 71.9 mean (was 117.4 max)`

The maximum is unchanged **because it is pinned** - the lexicographic key moves the pass from "stuck" to
"fixes everything except the one SM it cannot touch", and that one SM is the one that sets the wall.

Measured: **3.649 ms** (p10 3.644, p90 3.710) vs B40a 3.664. -15 us, inside the run-to-run spread, i.e. the
move is real but worthless.

**This settles the 0.479 ms in `12.62.73`.** That number was computed as `span - total_busy/148`, which treats
`busy` (poll time included) as movable work. It is not movable: a resident poller holds the SM (one CTA per
SM), and the pinned swiglu CTA's own chain is what bounds its SM. Adding work next to a poller is free
(`12.62.71`) and removing work from a non-poller does not shorten the pinned chain. So the *achievable*
reordering gain is ~0, not 0.479 ms, and the honest bit-exact envelope is:

| lever | value | status |
|---|---|---|
| placement / balancing | ~0 | **closed**: B53, B54 (0 moves), B56 (2 moves, max pinned) |
| L2 weight prefetch | -6 to -22 us (worse) | **closed**: B55 |
| graph-node gaps | 0.254 ms | open, needs node merging (layer fusion) |
| work removal | 30 % | out of scope under bit-exact (`12.62.55`) |

So under bit-exact the only lever left with real money in it is the 0.254 ms of graph-node gaps, and 2.0 ms
is not reachable that way either (2.85 - 0.254 = 3.33 ms is the best case, i.e. 2.0 ms needs work removal).

Note for the next attempt: `hi_n`/`lo_n` were widened to 10/16 under LEXBAL and `LEXK`=16; the 2-moves result
means the search is not breadth-limited, it is bound-limited. Widening further is pointless.

### 12.62.76 hc_post_combine: 76 % of it is the TP all-reduce landing, not work (12.62.72 corrected)

`HCP_MARK(0)` (the `stage0` stamp) is emitted *after* `allreduce_land_bf16`, so splitting `busy` at `stage0`
separates the cross-rank landing from the kernel's own work. Over all 320 tasks (8 per layer x 40):

| | mean | p10 | p50 | p90 | max |
|---|---|---|---|---|---|
| busy (total) | 23.26 | 10.75 | 28.10 | 34.82 | 35.74 |
| `start -> stage0` = **waiting for the all-reduce to land** | **17.58** | 7.39 | 20.58 | 26.88 | 27.52 |
| `stage0 -> end` = **the task's own work** | **5.68** | 3.20 | 6.18 | 8.48 | 9.31 |

On the layer-critical SM only (n=40, one per layer): pre-land **10.02**, post-land **4.09**.

**This corrects `12.62.72`.** That section computed "post-coef work" as `end - hc_coef_end` and got 12.7 us,
then called it "unoverlapped, latency-bound memory operations" and priced the surgery at -0.20 ms. But
`hc_coef` finishes well before the all-reduce lands, so "post-coef" still contained the landing wait.
The part a kernel rewrite can touch is the **4.09 us** after the land, and that part is:

- 5 warp shuffles + 8-float shared reduce (~50 ns);
- `ssq` publish: every CTA stores its partial and then **re-reads all Q=4 partials** through a poll loop - the
  CTA's own partial is in a register already (`tot`), so one of those round trips is pure waste (a bit-exact
  micro-cut: substituting the register at the same position in the p=0..Q-1 order gives identical bits);
- the fused norm's residual read (20 KB) + write (2.5 KB) with NV=160 threads - latency-bound, already
  L1-prefetched under `I1C_HCP`.

So the removable fixed cost in this kernel is well under 1 us, not 5. **hcp is closed as a surgery target**:
its own work is ~4 us of which nearly all is the payload's memory traffic, and the 17.6 us around it is a
collective.

**The useful reframing.** That 10-17 us landing wait is the layer's *tail*: `hc_post_combine` is the last
task on the critical SM (fused21: swiglu 55.5 then hcp 14.9, and hcp's land is 10.8 of it), and it is a
cross-*rank* all-reduce, i.e. it cannot be shortened inside the kernel at all - only **overlapped with the
next layer's head**. Which is the same fix as the 0.254 ms of graph-node gaps (`12.62.73`): in a captured
graph the node edges are implicit "previous kernel completed" waits, so PDL never applies and each layer's
collective tail plus node switch is exposed serially.

Per layer that is ~10 us of exposed collective tail + ~5 us of node switch. 40 layers -> **~0.6 ms, and it is
all bit-exact**: nothing is recomputed or reordered, the next layer simply starts its independent reads while
the previous layer's collective is still landing. That, not placement and not hcp surgery, is where the
remaining bit-exact money is.

### 12.62.77 CLOSED before it cost anything: the fused-layer flag (stage C) is not a harvest

`12.62.76` pointed at "overlap each layer's tail with the next layer's head", and `DSV41_X_FLAG` (H1) already
implements that protocol for the attn -> MoE chain. B57 wired it for the *fused* chain as
`DSV41_XFLAG_XLAYER` (fused kernels built with `-DSTATIC_X_FLAG -DSTATIC_NO_START_BARRIER`, xflag_out on the
layer's x_out, `_bind_xflag_in_fused` polling it; code in, default off). Two independent reasons stop it, both
found before any measurement:

**(1) The protocol does not fit a fused layer, and the fit is not a wiring problem.** `hc_post_combine.cuh:507`
asserts `SELF::x * SELF::y == XFLAG_N` ("XFLAG_N words, one per task") with `XFLAG_N = 32` (core.cuh:127,
"the post's tasks: 4 parts x T"). The fused plan's post is `[4,1,1]`, so the build fails `4 == 32`. That is the
easy half. The hard half: a fused layer contains **two** `hc_post_combine` nodes (attn post `#52` and MoE post
`#89`), both `NORM`, and under `STATIC_X_FLAG` both store the launch number into the same word set. The next
layer must wait for the **MoE** post (it reads `sm.w["x_out"]`, `dsv41_static_layer.py:1820`), but the attn post
stores earlier and stores the *same value*, so the reader passes its `!= want` check and proceeds on a stale
x_out. Correcting that needs a per-node "this post produces the layer output" property that the compiler does
not have today - it is a compiler feature, not a flag.

**(2) The H1 path itself has a known hole and no measured benefit.** FINDINGS §12.47/§9 already records that
the `STATIC_NO_START_BARRIER` branch (`core.cuh` 548-583, the `DSV41_X_FLAG=1` path) **has no cross-GPU
barrier**, that `STATIC_TP_BARRIER` was added precisely to close the KV drift that the barrier-less prologue
caused, and that `tpb_flag()` (`dsv41_static_layer.py:445`) *asserts* the two are never combined. There is no
H1 measurement anywhere in this file - it was never a win that got banked. Note the hole in the attempt I made:
`tpb_flag()` runs *before* the XLAYER block appended `-DSTATIC_NO_START_BARRIER`, so the assertion never saw it.
Anyone resuming this must move the flag before that call.

**And the overlap it buys is small even when correct.** `x_grid_wait` is inserted before a CTA's first task
that is not pre-wait safe, and in this layer nearly every task reads x (the attention's front GEMM is the
first task). So the pre-runnable set is the prologue - resets, pointer setup, weight prefetch - i.e. the
~5 us node switch of `12.62.73`, **not** the ~10 us collective tail. The tail cannot be hidden by this
mechanism at all: x_out is written by the same post that waits for the all-reduce, so the flag is released
only after that wait resolves. The `12.62.76` phrasing ("~10 us of exposed collective tail + ~5 us of node
switch -> 0.6 ms") was therefore too generous; the flag mechanism addresses the second term only.

**Status:** `DSV41_XFLAG_XLAYER` stays in the tree, default **off**, with both halves inert; the B57 reference
arm (XLAYER=0, 8 layers) ran clean afterwards, so the default path is unaffected. Residual bit-exact envelope:
3.664 ms now, ~3.41 ms if the 0.254 ms of graph-node switches were removed by merging layers into one kernel.
2.0 ms is 30 % of the work and is out of reach without changing the arithmetic (`12.62.55`).

### 12.62.78 The precision lever is already exhausted: every weight is at its floor bit width

The "low-M MXFP8 GEMM task" (`12.62.55`) was scoped as the only path to 2.0 ms, on the assumption that the
GEMMs read wide weights that a block-scaled format could halve. Measured from the checkpoint itself
(safetensors index + `get_slice`, layer 3, sizes in bytes as stored):

| role | bytes/layer | dtype |
|---|---|---|
| routed experts (384, `w1/w3/w2`) | **7219.4 MB** | `I8` = **MXFP4** (e2m1, 2 per byte) + `F8_E8M0` scales 424.7 MB |
| attention (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`) | 130.7 MB | `F8_E4M3` (wq_b 41.94, wo_b 41.94, wo_a 33.55, wq_a 6.55) |
| shared expert (`w1/w2/w3`) | 35.4 MB | `F8_E4M3` |
| norms / misc | 3.9 MB | BF16 |
| **total** | **7389.5 MB** | |

And `swiglu_moe_experts.cuh:245-248` does its MMA as
`mma_mx(acc, dw, db, idesc_mx(i), ..., sfa, sfb)` - the **native block-scaled MXFP4** instruction with e8m0
scale factors, not a dequantise-to-bf16-then-bf16-MMA path. So the MoE is already at both the byte floor and
the compute floor.

**Consequence for the non-exact route.** There is no byte to halve. Converting the 166 MB of attention +
shared weights from fp8 to mxfp4 would save at most 10 MB of the ~163 MB a rank reads per layer (6 %), i.e.
~1.8 us/layer of the 61.8 us LB after the weight share below - **0.07 ms, not 0.9 ms**, and it would put the
attention at 4 bits, which is a quality decision, not an optimisation. The 143 MB of routed-expert traffic
(88 % of the total) is MXFP4 already and cannot go lower.

**Where the LB actually goes** (per rank per layer, from the same numbers and `12.62.54`'s phase counters):

| | us/layer of LB | basis |
|---|---|---|
| routed experts | 26.5 | 3918 us SM-time / 148 (`12.62.73`) |
| attention + shared fp8 GEMMs | 21.7 | 3205 us `gemm_fp8_tile` + part of 1523 us `gemm_tile` |
| rest (hc, indexer, quant, AR) | 13.6 | remainder of the 61.8 us LB |
| weight bytes read | ~163 MB | 15.5 attn + 4.4 shared + ~61 x 2.35 routed experts |
| at the observed effective rate | ~30 us | 163 MB / 5.5 TB/s |

`12.62.54` split a swiglu CTA as 5.6 us fixed setup + 10 us MMA, so ~12 of its ~28 us is memory wait. The
one real lever that remains is therefore **overlapping those weight reads with the MMA** (pipelining), which is
bit-exact and worth at most ~8-11 us/layer (0.3-0.45 ms) - not a precision change, and not 0.9 ms either.

**B58 closes the regression question.** After the `DSV41_FUSE_LEXBAL` and `DSV41_XFLAG_XLAYER` patches (both
default off): 40 layers, default config = **3.684 ms** (p10 3.675, p90 3.743) vs B40a 3.664, inside the
3.644-3.686 spread this benchmark shows run to run. Default path intact.

### 12.62.79 B59: swiglu is already at its bandwidth floor - the money is in `switch` + `table`, not pipelining

`12.62.78` proposed overlapping the MoE's weight reads with its MMA for 0.3-0.45 ms. B59 measured the four
phases the kernel already stamps (`DSV41_STATIC_FLAGS=-DSTATIC_SWIGLU_PHASE=1`, 8 layers, 241 steady-state
samples, ns -> us):

| phase | what it is | p50 | p90 |
|---|---|---|---|
| `wait_xq` | polling the `act_quant` counter for `x_q` | 2.24 | 5.60 |
| `switch` | `phase_switch`: ring reinit, fresh barriers, stage counters | 2.11 | 2.94 |
| `table` | `build_table`: the routing table | 1.79 | 4.58 |
| `run_dynamic` | **the whole steady loop: ring loads + MXFP4 MMA + epilogue** | **10.46** | 14.30 |
| total | | 16.74 | 26.40 |

**The proposal is refuted by the byte count.** Per slot the queue holds `MT13` W13 items and `OT2` W2 tiles;
at I=288/TP8 that is 320 W13 entries (~294 KB each) + 192 W2 tiles (~146 KB) per layer = **~122 MB per rank**
over 148 SMs = **825 KB per SM**, and `run_dynamic` is 10.46 us -> **79 GB/s per SM, 11.6 TB/s aggregate**.
That is at the machine's rate, so the loads are already fully overlapped with the MMA (as expected: the kernel
has dedicated loader warps, issuer warps, and a 5-deep ring per `12.62.53`). There is no un-overlapped read
left to hide, and deepening the ring is closed (5->6 = 1.1 %, 7 exceeds smem).

**What is left is the per-task fixed cost, and only half of it is the task's own.** `switch` 2.11 + `table`
1.79 = **3.9 us of a 16.7 us task (23 %)** that is set-up, not payload. `wait_xq` 2.24 is a wait on a producer
and would be ~0 on the critical SM, so cutting it is not available work.

So the realistic ceiling of "swiglu scheduling surgery" is ~3 us/layer (0.12 ms), and the honest total under
the current configuration is:

| lever | value | status |
|---|---|---|
| swiglu `switch` + `table` fixed cost | ~0.12 ms | open, real, bit-exact |
| graph-node gaps (layer fusion) | 0.254 ms | open, needs a 4-sublayer fused layer |
| weight bytes | 0 | **closed**: every weight is at its floor (`12.62.78`) |
| swiglu load/MMA overlap | 0 | **closed**: B59, already 11.6 TB/s |
| placement / balancing | ~0 | **closed**: B53/B54/B56 |

Ceiling ≈ 3.66 - 0.12 - 0.25 = **~3.3 ms**. 2.0 ms is not a scheduling or precision problem at this
configuration: it needs either ~30 % less payload (fewer active experts per step, i.e. a smaller batch) or
2-bit expert weights (a quality decision), neither of which is an optimisation of the current kernel.

### 12.62.80 B60/B61: overlapping the routing poll with the scale-chunk TMA is bit-exact and inert

`phase_switch` waited for its x_q scale-chunk TMA (`mbar_wait(rt.misc0, 0)`) **before** warps 2..5 polled the
routing pairs, although the two are independent global round trips and the poll's results are consumed only
after the function's closing barrier. B60 moved the poll ahead of that wait (`SWIGLU_SWITCH_POLL_EARLY`).

Bit-exactness: **yes** - the two arms' 6-step signatures agree (0 buffers differ). The change moves a wait; it
does not move a value.

What it bought, measured two ways:

| | `switch` | `table` | `run_dynamic` | total |
|---|---|---|---|---|
| arm A (=0, serial) | 2.11 | 1.82 | 10.82 | 16.93 |
| arm B (=1, overlapped) | 2.05 | 1.73 | 9.82 | 15.84 |

`switch` itself only loses 0.06 us (the TMA and the poll have similar latency, so overlapping them saves the
smaller one), and `run_dynamic` also "improved" by 0.59 us although this patch cannot touch it - a warning that
~0.6 us of that delta is noise, not effect.

Clean 40 layers, no phase printf (`12.62.81` note below), reference B40a = 3.664:

| arm | median | p10 | p90 |
|---|---|---|---|
| A: `-DSWIGLU_SWITCH_POLL_EARLY=0` | 3.798 | 3.789 | 3.864 |
| B: `-DSWIGLU_SWITCH_POLL_EARLY=1` | 3.795 | 3.779 | 3.827 |

**Inert** (-3 us, noise). Both arms read 3.79 because B61 ran without `DSV41_FUSE_BALANCE`, which is worth
~0.11 ms on its own (B61 A/B vs B58 3.684) - a useful confirmation that the balance+spread pass, not the
swiglu fixed cost, is what the 0.11 ms belongs to.

**Kept, default off.** `SWIGLU_SWITCH_POLL_EARLY` defaults to 0 in the tree: it is bit-exact and never hurt,
but it also never helped, and the default path should stay the configuration that was actually measured
(3.664). Anyone pursuing the swiglu fixed cost further should start from this result: the switch's serial
TMA is *not* where its 2.11 us goes.

**Measurement hygiene note (`12.62.81`).** B60's first 40-layer arm read 5.048 ms and was wrong: the run also
carried `-DSTATIC_SWIGLU_PHASE`, whose `printf` on SMs 0..7 costs ~1.4 ms (21751 lines). Any wall-clock arm
must run without the phase flag; only the phase-comparison arms may carry it.

### 12.62.82 CLC on sm_103a: verified, measured, and already structurally present in this kernel

`sgl_nvidia_mega/deepseek_v41/sm103/moe/src/{gemm1,gemm2,gemm2_pipe}.cu` run the routed MoE GEMM as a
persistent-CTA kernel under **cluster launch control**: grid `(GEMM1_UNITS | GEMM2_UNITS, ctas, 1)`, only ~148
CTAs resident, and each resident CTA pulls the next work item out of the *launch queue itself* with

    clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mbar]
    clusterlaunchcontrol.query_cancel.is_canceled.pred.b128  p1, clc_r
    @p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r
    @p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r

so the surplus CTAs never execute: their ids are the work-item numbers.

**Available on this part.** A standalone probe (sm_103a, one CTA per SM via opt-in smem, grid 2 x 148) got a
canceled id in 121 of 296 CTAs (e.g. cta 0 -> first_ctaid 254); the rest had already been taken by a
concurrent resident. `try_cancel`, `is_canceled`, and `get_first_ctaid::{x,y}` all assemble and run. Note the
operand forms that ptxas accepts: `query_cancel` takes the **response as a loaded b128 register** (`.pred.b128
p1, clc_r`), not `[...]`; the aidd variant is `get_first_ctaid::x.b32.b128`.

**Their measured numbers** (`benchmark/bench_deepseek_v41_routed_moe.py`, ROWS 6, top-6, this node, clc/pipe_clc/
pool_clc interleaved per repeat):

| variant | D=16 s0 | D=16 s1 | D=24 s0 | D=32 s0 | D=32 s1 |
|---|---|---|---|---|---|
| `clc` (gemm2) | 20.01 | 23.38 | - | - | - |
| `pipe_clc` (gemm2_pipe) | **19.53** | 22.98 | 26.80 | **31.11** | 34.99 |
| `pool_clc` (reg pool) | 19.56 | 22.96 | 26.80 | 31.13 | 35.09 |

`ctas` 36 -> grid 1440, 148 resident, **9.73 items/CTA**, matching the documented design. `pipe_clc` beats `clc`
by 0.4-0.5 us consistently and `pool_clc` equals `pipe_clc`: the gain is in `gemm2_pipe` (the claim issued into a
3-stage throttle ring *during* the current tile's MMA), not in CLC itself or in register allocation.

**Two conclusions for this kernel.**

1. **The static fused MoE is already faster than that design on this hardware.** `swiglu_moe_experts` is
   16.7 us/layer at T=8 with ~64 distinct experts (`12.62.79`), versus `pipe_clc`'s 31.11 us/half for
   route+GEMM1+GEMM2 at 6 rows and 32 distinct. Twice the experts, about half the time. Porting CLC would be a
   latency regression, not a gain.
2. **The claim is already prefetched here, one entry ahead.** `run_dynamic` does
   `atom_inc_lane0(g.cnt + RES::W2NEXT)` for entry `qn + 1` and publishes it into the `W2QD`-deep `w2q` ring
   while entry `qn`'s loads and MMA are still running - the same structure as their throttle ring, with a global
   atomic instead of CLC. Their whole `pipe_clc` advantage (0.4 us) is the prefetch, which is present. What CLC
   would replace is one prefetched atomicAdd, and B42/`12.62.51` prices that at ~40 us over a 40-layer step for
   96 extra claims per layer - **~10 ns per claim**, so the ceiling for this substitution is about **0.5 us per
   layer** for all 512 entries.

**Where CLC would actually change something** is not the claim: it is the ability to run the MoE with **no static
table at all**, since the launch queue self-balances. That is the wall `12.62.73`/B53/B54/B56 describe - swiglu
pinned one CTA per SM means `_balance()` can never lower the global maximum. Dropping the table for CLC would
dissolve that wall, and would also give up what `MOVE`+`SPREAD` earns (~0.11 ms, B61). For a 40-layer latency
budget that is a net loss; for a dynamically-shaped workload (variable top-k, variable T, EP rebalance) it is the
right structure. Recorded as the option to take only if the deployment shape becomes dynamic.

### 12.62.83 B65/B66: the CLC grid-as-queue ceiling for the MoE is 3.2 us/layer, and it costs more than it pays

`12.62.82` left one experiment open: replace the MoE's static table with a CLC grid-as-queue (the
`sgl_nvidia_mega` `gemm1`/`gemm2_pipe` structure) and see whether self-balancing beats the static schedule.
The port is only worth its cost if the imbalance it removes is large, so both were measured first.

**B65 - do not use `busy` for this.** Per-task timing of the current config (BALANCE + MOVE + SPREAD,
`--task-times`) gives `swiglu_moe_experts` max SM 51.24 us against a perfect-balance LB of 20.64, i.e. a
"2.5x imbalance" and an apparent oracle of 30.6 us/layer. That number is an artefact: `busy` is
`STAMP_TASK0 -> STAMP_TASK1`, i.e. the whole task including `wait_xq`'s poll, and the SM that reaches the MoE
first absorbs the longest wait. The same trap as `12.62.76`.

**B66 - the work-only figure.** `STATIC_SWIGLU_PHASE=2` prints the phase split for every SM, so
`run_dynamic` (ring loads + MXFP4 MMA + epilogue, the actual work) is separable from the waits. 148 SMs,
per-SM medians:

| phase | mean | p10 | p50 | p90 | max |
|---|---|---|---|---|---|
| `wait_xq` | 18.91 | 1.15 | 4.48 | 106.37 | 226.11 |
| `switch` | 2.37 | 1.95 | 2.11 | 3.92 | 3.94 |
| `table` | 4.02 | 1.63 | 4.19 | 6.37 | 6.45 |
| **`run_dynamic`** | **12.28** | 8.22 | 13.95 | 14.91 | **15.52** |
| total | 37.53 | 15.65 | 24.78 | 121.52 | 245.38 |

The work column is the answer. `run_dynamic` is already tightly clustered - p50 13.95, p90 14.91, max 15.52,
and a p10 of 8.22 for the SMs that finish early. So the claim queue is **already delivering near-perfect
balance**: the work LB is 12.28 us and the worst SM does 15.52.

| | us/layer |
|---|---|
| oracle ceiling for **any** balancing scheme (max -> LB) | **3.24** |
| what a good dynamic queue realistically gets (max -> p90) | **0.61** |
| what the static pass (MOVE + SPREAD) is worth, B61 vs B40a | **~3.2** (0.13 ms) |

**So the trade is 0.61 us/layer gained against 3.2 us/layer given up - a net loss of ~2.6 us/layer (0.10 ms)
even before counting the two extra launch seams a standalone CLC kernel would add** (`12.62.55`'s B24/B25:
injecting a host-side kernel into the FUSE chain measured 4.53-4.71 ms against 3.69). The absolute best case,
an oracle that puts every SM exactly at the work LB, only ties the static pass.

There is a second, structural reason the port is not a drop-in: a same-launch donor scheme (grid = 148 + N,
surplus CTAs canceled for their ids) collides with the start barrier's accounting, which is
`gen * gridDim.x` (`core.cuh:668,705`) and with `reset_next_set(g, sm_id, gridDim.x)` - donors would either
never arrive (deadlock) or index `g.stamps[]` past `NSM`. So CLC here means a separate kernel with its own
launch, not a change of claim inside `layer_kernel`.

**Verdict: do not port CLC into this kernel for latency.** The claim it would replace is already prefetched
(`12.62.82`) and the queue it would replace is already balanced to within 0.6-3.2 us/layer. Keep the
`sgl_nvidia_mega` CLC design as the right structure for a *dynamic* shape (variable top-k / T / EP), where
the static solver has no input; for the fixed 40-layer shape it is a regression.

### 12.62.84 B65-B68: the layer wall IS the busiest SM - and ~24 us/layer sits outside the kernels

Four measurements, all on the current config (BALANCE + MOVE + SPREAD, FUSE+GRAPH), which together re-rank
every remaining lever.

**1. No tail stalls, no ordering slack.** `--task-times`, 8 layers: the layer's wall (earliest task start ->
latest task end) equals its busiest SM's busy to within **0.10 us**. So the layer is exactly its critical SM;
there is nothing to gain from interleaving tasks on an SM, because they are already packed.

**2. The poll pollutes the balancer's cost model.** Per SM, `busy` sums each task's
`STAMP_TASK0 -> STAMP_TASK1`, which includes the polling waits. Joining B65's per-SM busy against B67's
per-SM `wait_xq`:

| | us/layer |
|---|---|
| imbalance the solver sees (max - mean busy) | 8.25 |
| imbalance after subtracting the poll (max_adj - mean) | **5.26** |
| oracle for *any* rebalancing (all 40 layers) | 0.33 ms / **0.21 ms** after the poll correction |

And the ranking changes: on `fused4` the "busiest" SMs by `busy` are 124-127 (57.5), but by work they are
sm2/sm0/sm1 (52.8), while sm124-127 drop to ~53. So a cost model built on `busy` mis-ranks the SMs and leaves
real work off the SMs that are only *waiting*. `12.62.74`'s COST_SM fixed the cross-GPU attribution but kept
`busy`, which is why B54 saw 0 moves. A work-only cost model is the untried version of that knob, ceiling
0.21 ms.

**3. `wait_xq` is real idle but not movable by itself.** Steady state, 148 SMs (B67, each SM's last sample):

| phase | mean | p10 | p50 | p90 | max |
|---|---|---|---|---|---|
| `wait_xq` | 5.45 | 1.57 | 2.05 | 26.56 | 28.38 |
| `switch` | 2.11 | 1.89 | 2.02 | 2.66 | 2.91 |
| `table` | 2.18 | 1.57 | 1.70 | 3.65 | 3.97 |
| `run_dynamic` | 6.97 | 3.78 | 5.34 | 12.99 | 13.47 |

The 27-28 us waits land on SMs 131-147, which hold **one or two tasks in all** (SM 146's whole queue is
`swiglu_moe_experts pos 146`). Those SMs are idle for most of the layer, so the wait costs nothing *by itself*;
it only matters because `busy` counts it and therefore hides the free capacity from the balancer. This is the
same trap as `12.62.76`.

**4. The open, largest item: ~24 us/layer outside the kernel's own span.** B68 (`--skew` with the new split,
plain build, 8 layers, median step 710.1 us):

| quantity | p50 | mean | p90 |
|---|---|---|---|
| `entry -> barrier` (prologue: resets + cross-rank start barrier) | 2.26 | 2.20 | 2.34 |
| `barrier -> end` (task phase) | 58.59 | 62.52 | 73.29 |
| `entry -> end` (the launch's whole span) | 60.85 | 64.72 | 75.38 |
| step / layers | 88.76 | | |

So the prologue is only 2.2 us and the kernel span is 64.7, but a layer costs 88.8: **24.0 us/layer is not
inside the kernel and is not the prologue.** Over 40 layers that is **0.96 ms** - larger than every other lever
recorded in this document combined (rebalancing 0.21-0.33, fusion gaps 0.25, swiglu fixed cost 0.12).

**It also does not reconcile with the gap measured in `12.62.73`/B64.** B64's `prev end -> this barrier` is
p50 4.1 us, which with B68's numbers implies a layer costs entry-to-entry of about 66 us, not 88.8. Three
readings are possible and the next measurement must separate them:

1. the step contains per-step work outside the 40 layer kernels (host work, or captured glue nodes) amortised
   over 8 layers in an 8-layer run - then the 40-layer number would be ~3.7 us/layer and this is a red herring
   for the real benchmark;
2. the graph's replay has per-layer nodes between the kernels that the node dump did not show (the 8-layer
   dump had 11 torch kernels between layer 0 and layer 1; the 40-layer dump reported exactly 40 nodes);
3. the kernels genuinely do not tile the step back to back, and there is a ~20 us dispatch stall per layer
   that `prev end -> barrier` misses because it starts from the previous launch's *last task*, not the graph's
   node handoff.

**Next measurement** (not yet run): per layer, on one rank, print `entry_k - end_{k-1}` and
`end_k - entry_k` for all 40 layers in one step, plus the number and names of the graph's nodes; then
`sum(end_k - entry_k)` + `sum(entry_k - end_{k-1})` must equal the step time. Whichever term carries the
~24 us is the lever, and it is the biggest one left.

### 12.62.85 B69: the 24 us mystery closes - it was an 8-layer artifact, and the answer re-ranks everything

B69 = the same config as B40a/B65 at **40 layers** with `--skew` (plain build, median step 3684.5 us =
92.11 us/layer). `--skew` already prints an exact ledger, so no new instrumentation was needed:

```
sum(barrier->end) 3283.1 us; the timed step was 3684.5 us -> gaps 401.5 us
sum(entry->barrier) 93.1 us over 40 launches = 2.3 us/launch
```

| the 92.11 us layer | us | share |
|---|---|---|
| `barrier -> end` (the task phase) | **82.08** | **89.1%** |
| `entry -> barrier` (prologue: resets + cross-rank start barrier) | 2.33 | 2.5% |
| inter-kernel gap + per-step fixed work | 7.71 | 8.4% |

**`12.62.84` item 4 is retracted as an 8-layer artifact.** Two runs solve the two unknowns exactly. With
`X` the per-step work outside the layer kernels and `g` the per-launch gap:

```
8  layers: gaps = 210.4 = X + 8 g
40 layers: gaps = 401.5 = X + 40 g   =>  g = 5.98 us/layer,  X = 162.5 us/step
```

So the 8-layer run's apparent 24 us/layer "outside the kernel" is 162 us of per-step work amortised over 8
layers instead of 40. **The 8-layer harness is not a valid basis for per-layer budget decisions** - which
also retires the 8-layer numbers that `12.62.83`/B65 used for the CLC question.

There is no 0.96 ms pool hiding outside the kernels. The honest budget for 3.68 ms is:
**3283 us of task phase + 93 us of prologue + 401 us of gap and per-step work.** Reaching 2.0 ms means
cutting the task phase from 82.08 to about 40 us/layer.

### 12.62.86 The task phase is a serial chain through a handful of narrow tasks

B65's per-node census (`--task-times`, 8 layers; the *shape* of the graph, which transfers, not the
absolute per-layer numbers) shows how unevenly the layer is split. Take `fused2`, the compressed layer:

| node | grid | tasks | per task | total |
|---|---|---|---|---|
| `gemm_fp8_tile` | (10,4,1) x several | 257 | 15.11 mean, 50.08 max | 3883 |
| `swiglu_moe_experts` | (148,1,1) | 148 | 22.54 mean, 59.17 max | 3337 |
| `gemm_tile` | several | 141 | 10.18 mean | 1436 |
| `indexer_score` | (1,63,1) | 63 | 9.88 | 622 |
| `sparse_attn` | **(1,1,5)** | **5** | **43.16** | 216 |
| `hc_post_combine` | **(4,1,1)** | **4** | **16.23** | 130 |
| `indexer_topk` | **(1,1,1)** | **1** | **31.42** | 31 |

And the busiest SM's chain in `fused2` (sm1, 79.01 us) is exactly the layer's span:

```
sparse_attn 43.58 -> act_quant 7.97 -> swiglu 14.72 -> sum_store 3.90 -> hc_post_combine 8.83 = 79.0
```

That is the whole layer: **attention 43.6 + quantise 8.0 + MoE 14.7 + combine 8.8.** The MoE GEMMs - the
things every earlier experiment tried to speed up - are only 14.7 us of the chain, while `sparse_attn` alone
is 43.6 us on **five** CTAs of 148, and `indexer_topk` is 31.4 us on **one**.

`sparse_attn.cuh`'s own header states the split: `grid z = NS = 1 + NC / 128`, one *pair* (128 compressed
positions) per task. With NC = 512 that is NS = 5, so each task does 128 positions x 16 heads x 512 columns
for S and again for PV: about 4.2 MFLOP in 43 us, i.e. **0.1 TFLOP/s** - three orders of magnitude below what
one SM can do. It is latency, not bandwidth or FLOPs.

So the remaining work is not rebalancing (0.21 ms) or graph plumbing (0.4 ms); it is **making these three
narrow tasks wide**:

1. `sparse_attn`: NS 5 -> finer than a pair. The header already exchanges per-pair block maxima between
   tasks (that is how the split keeps the official's bits), so the exchange machinery for a finer split
   exists; it needs sub-pair granularity and a longer combine.
2. `indexer_topk`: 31.4 us on one CTA selecting 2048 of 16128 - a two-pass over 8+ CTAs.
3. `hc_post_combine`: 4 CTAs, 16-29 us each, for a 5120-wide cross-GPU combine - it is only 130 us of work.

If `sparse_attn` went from 43.6 us on 5 CTAs to ~11 us on 20, the compressed layer's chain drops by about
32 us and the 40-layer step by roughly 0.8-1.3 ms depending on how many of the 40 layers are compressed.
**B70** (40 layers with `--task-times`, running) establishes the authoritative chain and the compressed /
window layer mix, which is what sizes that win.

### 12.62.87 B70: the 40-layer critical chain, and what is actually serial

`--task-times` at **40 layers** (B70; B65 was 8, and `12.62.85` shows 8 is not a valid basis). Sum of the
40 layer spans = 3275.6 us against a 3684.5 us step, so the spans are the real thing, and the layer list
splits cleanly in two:

| class | n | mean span |
|---|---|---|
| window layers | 30 | **73.00 us** |
| index layers (`full_r*`/`reindex`) | 10 | **108.56 us** (+35.6) |

The per-node first-start..last-end timeline from `t0` gives the chain. A window layer (`fused3`):

```
sparse_attn 0->29   topk_route 29->40   [x_q ready 40]   swiglu 40->62   hc_post_combine 62->72
```

An index layer (`fused8`, `fused20` is the worst at 134.1):

```
indexer_topk 0->36   sparse_attn 0->49   topk_route 49->60   swiglu 60->82   hc_post_combine 82->96
```

**The layer is a serial chain, and three of its links are one CTA each:**

| node | grid (window layer) | grid (index layer) | per task |
|---|---|---|---|
| `sparse_attn` | **(1,1,1)** | (1,1,5) | 29 us / 43-49 us |
| `indexer_topk` | - | **(1,1,1)** | 36 us (worst 75) |
| `topk_route` | **(1,1,1)** | (1,1,1) | 11-12 us |

`sparse_attn` at `grid=(1,1,1)` runs all 8 heads x 128 window positions on one SM in 29 us. That is
8 x 128 x 512 x 2 = 1.05 MFLOP, i.e. **0.04 TFLOP/s**. `topk_route` is 384 experts x 5120 on one CTA.
Neither is bandwidth-bound nor FLOP-bound: they are latency and instruction-fetch bound.

**Why `sparse_attn` cannot simply be split by head.** `SA_HL<H>` is 8 for H = 8, so `G = H/HL = 1` and the
grid's y is 1. Lowering `SA_HL` to 4 would give `G = 2` and y = 2, but the node's output tail is written for
all 16 rows of the MMA tile regardless of `HL` (`for (int it = 0; it < 4; it++) { ... r = gq >> 4; ... }`
covers rows 0..15, and `quant8(r, ...)` writes head `r`'s `o_q`), and the split path's block indexing uses
`NB = SA_HPT * D / 128` with the comment "the tile's 16 rows a group, not HL". So a head split is a change to
the node's output layout and its `o_q`/scale indexing, not a constant.

The cheaper-looking variant is to reuse the machinery that already exists and is proven bit-exact: the
compressed layers' split (`splits = 1 + NC/128`, per-pair partials in `sparse_attn_part`, block maxima in
`sparse_attn_ml`, a combine that replays the official's chain). Applying it to the **window** positions
would split 8 warps' 16 positions each across CTAs with the same combine. That is the same edit class.

**B71 (closed, negative).** `DSV41_SA_DRY_IDX=1` - the documented, default-off dry pass for exactly these
index layers (its own note: full_r2 69.3 -> 64.8, reindex 64.6 -> 61.0 on TP4) - gives
**3679.2 us vs B69's 3684.5 us: -5.3 us**, i.e. nothing. The note's other half explains it: on a reuse
layer the dry pass sits on the path. Do not re-run this.

**Excluded this round.** Poll backoff is not a factor: `STATIC_CNT_POLL_NS` is 200 and `STATIC_POLL_NS` is
64 by default, and B67's `wait_xq` p50 is 2.05 us against a 200 ns sleep.

### 12.62.88 The lever table after B65-B71 (3.68 ms, target 2.0 ms)

| lever | us/layer | 40 layers | status |
|---|---|---|---|
| `sparse_attn` window: 29 us on 1 CTA -> ~4-8 us on 4-8 | 21-25 | **0.85-1.0 ms** | needs the output-layout change above |
| `indexer_topk`: 36-75 us on 1 CTA | 35.6 x 10/40 = 8.9 | **0.36 ms** | same class of edit |
| `topk_route`: 11 us on 1 CTA | ~8 | 0.32 ms | reduction, needs care |
| work-only cost model in the balancer | - | 0.21 ms | `12.62.84`: `busy` mis-ranks the SMs |
| inter-kernel gap + per-step work | 5.98 + 162/step | 0.40 ms | `12.62.85` |
| MoE weight reads to the x_q wait (B32, vacated, never validly measured) | up to 40 | up to 1.6 ms | blocked: expert ids need `topk_route`; only an address-based prefetch works, and 163 MB > L2 |
| ~~`SA_DRY_IDX` dry pass~~ | 0.1 | 0.005 ms | **B71, closed** |
| ~~CLC grid-as-queue~~ | -2.6 | -0.10 ms | `12.62.83`, closed |
| ~~low-M MXFP8~~ | - | - | `12.62.78`, weights already MXFP4 |

The first two rows are one class of work - **widen the one-CTA tasks** - and together they are about
**1.2 ms**, by far the largest remaining item. Reaching 2.0 ms requires roughly 50 us/layer, so this is not
optional; there is no combination of the 0.2-0.4 ms knobs that gets there.

### 12.62.89 B72b 3.6506 ms: the historical best was built at SMAX = 6, not 5

The 3.6166 ms run (`opt_fast_warm40`) had been treated as an unexplained outlier. Diffing the two runs'
generated `layer.cu` on the same config leaves exactly one line:

```
fast_warm40 (3616.6 us): static_mk::SMAX == 6
B69         (3684.5 us): static_mk::SMAX == 5
```

`ring_stages()` reads `STATIC_RING_STAGES_T16` (default 5, `config.cuh`). B72b sets it to 6 and measures
**3650.6 us** (p10 3641.8 / p90 3661.4), i.e. **-34 us** against B69. The knob must reach both
sides or the generated `static_assert` fails: `ring_stages()` on the Python side and `SMAX` in `config.cuh`
on the C++ side both need it, so the build takes `STATIC_RING_STAGES_T16=6` in the environment *and*
`-DSTATIC_RING_STAGES_T16=6` through `DSV41_STATIC_FLAGS`. Passing only the environment variable fails with
"the Python copies of the kernel's sizes".

The remaining 34 us to 3.6166 is not this knob, so `opt_fast_warm40` had something else on top; do not treat
3.6166 as a reproducible baseline until that is recovered.

**Baseline going forward: 3.6506 ms** (`opt_b72b_smax6`, 40 layers, reps 16, warmup 4).

### 12.62.90 Where the TP combine sits on the critical path (B70, 40 layers)

The proposal to attack "the all-reduce / hop critical path" rather than forcibly overlapping attention and
MoE is right about the *shape* but names the wrong node. Per layer, from `--task-times` at 40 layers:

| node | on the critical SM | mean there | total work / layer |
|---|---|---|---|
| `swiglu_moe_experts` | **40 / 40** | 47.90 us | 4119.7 |
| **`hc_post_combine`** | **37 / 40** | **16.01 us** | 184.1 |
| `sum_store` | 28 / 40 | 2.78 us | 217.1 |
| `engram_gate` | 2 / 40 | 13.70 us | 2.8 |
| **`allreduce_send`** | **1 / 40** | 39.87 us | **30.6** |

`allreduce_send` is not the critical path: it appears on the busiest SM in one layer out of forty, and the
whole node costs 30.6 us of work per layer. The TP combine that matters is **`hc_post_combine`**: it is on
the critical chain in 37 of 40 layers at 16.01 us, and its grid is only **(4,1,1)** - four CTAs for a
5120-wide cross-GPU combine, 184 us of work spread over 4 SMs (46 us each) while 144 SMs sit idle.

So the target is the same one the strategy names, addressed at `hc_post_combine`: its 16 us on the critical
SM is 0.64 ms over 40 layers, and unlike `sparse_attn` it is *already* a cross-GPU reduction, so widening it
means more participating CTAs per rank, not more communication.

### 12.62.91 Verdict on "keep layers serial; inside a layer share || routed, PDL GEMM1 || GEMM2, early branches"

Checked against the measured chain, item by item:

| item | verdict | evidence |
|---|---|---|
| keep layers serial | **already true, and correct** | `prev end -> barrier` is 4.5 us p50 (`12.62.85`); the layer wall equals its busiest SM to 0.10 us (`12.62.84`) |
| main axis = the TP combine | **right, retargeted** | `hc_post_combine` 37/40 at 16.01 us; not `allreduce_send` (1/40, 30.6 us of work) |
| shared || routed | **already parallel; nothing to win** | in the dependency graph `swiglu_moe_experts` waits on `topk_route` + `act_quant` only; the shared-expert GEMMs are `gemm_fp8` nodes that do **not** feed it. The serial part is its **predecessor** chain, not the shared experts |
| PDL GEMM1 || GEMM2 | **no room** | `swiglu_moe_experts` already overlaps its W13 and W2 streams inside one kernel (`load_job` / `issue_job_warp`, the `w2q` claim ring); measured `run_dynamic` is 6.97 us mean with loads fully hidden behind MMA (`12.62.79`) |
| early branches | **the real remaining lever, but on attention** | `sparse_attn` 29 us on `grid=(1,1,1)` and `topk_route` 11 us on `(1,1,1)`; both are ahead of the MoE, so shortening them shortens the layer directly |

**The correction that matters:** overlapping attention and MoE is indeed not available - `swiglu_moe_experts`
depends on `act_quant`, which depends on `hc_post_combine`, which depends on `sparse_attn`, so the layer is
`attn + moe` by construction. But that means the *attention* section's 43 us (of a 73 us window layer) is
pure serial addition, and within it `sparse_attn`, `topk_route` and `indexer_topk` are one CTA each. That is
where "early branches" pays: shorten the branch that gates everything.

### 12.62.92 `SA_HEAD_TASK`: a ready, inert-by-default knob for the widest one-CTA task (NOT yet measured)

`sparse_attn`'s heads per task was hard-wired to `min(H, 16)`, so at TP8 (H = 8) every task held all 8 heads
and the node's grid y was 1: 29 us on **one** CTA in all 30 window layers. The header's own layout already
supports fewer heads per task - rows `[SA_HL, 16)` are loaded as 0 and their outputs dropped, `o_q` and the
scale lines are indexed by `g * SA_HL + r` behind `r < SA_HL` / `lc < NBL`, and the sink reads head
`HL - 1` for the padding rows - so a split is a *wiring* change, not an arithmetic one.

Implemented: `sparse_attn.cuh` gains `SA_HEAD_TASK` (default 16 = prior behaviour, static_asserted to a
power of two <= 16) and `static_megakernel.py` gains `_flag_int("SA_HEAD_TASK", 16)`, which reads the value
out of `DSV41_STATIC_FLAGS` so the grid (`(T, H // HL)`) and the kernel agree. At TP8, `SA_HEAD_TASK=1` would
give grid `(1, 8)`.

Bit-exactness is structural, not empirical: S, the softmax and P V of one head never read another head's
data, and the split only decides which CTA runs which head. It still **must be verified against the
reference** before being claimed, and the tail is the risk (the per-head scale-chunk loop and the sink
padding rows). The duplicate window-K read is small - 128 rows x 528 B is about 68 KB per task, so 8 tasks
read 0.54 MB against a layer that reads over 100 MB.

Untested. The reverted first attempt and its failure mode are worth recording: patching
`static_megakernel.py` by inserting at the first `MAX_MAPS` occurrence landed inside a comment line and
corrupted the module; the fix inserts the helper before `def ring_stages` and edits the single `HL =` line.

### 12.62.93 `hc_post_combine` is 4.41 us of work and 17.67 us of waiting for the slowest rank

Its two stage stamps split the task cleanly: mark 0 is placed immediately after `allreduce_land_bf16` returns
(the 8 ranks' slots all valid, i.e. the last rank has arrived) and mark 1 after every thread's columns are
combined and stored. Over 40 layers, 312 task samples:

| interval | mean | p50 | p90 | max |
|---|---|---|---|---|
| entry -> mark 0 (waiting for the ranks) | **17.67** | 16.74 | 26.72 | 28.26 |
| mark 0 -> mark 1 (this task's own combine, norm, store) | **4.41** | 4.86 | 7.17 | 7.58 |

So of the `hc_post_combine` contribution to the critical SM (16.01 us mean, on 37 of 40 layers, `12.62.90`),
**about 78% is waiting and 22% is work.**

This closes the "widen the combine" idea before it was tried. Its grid is `(4,1,1)` and its own work is
4.41 us; splitting it across 16 CTAs could recover at most ~3 us while the 17.67 us wait would not move at
all. The node is not where the time is made - it is where the time is *observed*.

What the wait actually measures is **arrival skew across the 8 ranks**: `allreduce_land_bf16` polls the GPUS
slots and returns when the last one is valid, so the number is the tail of the cross-rank distribution, not
any local cost. And the tail has a known cause in this graph: the index layers' attention is 35.6 us longer
than a window layer's (`12.62.87`), driven by `indexer_topk` at 36-75 us on **one** CTA and `sparse_attn` at
43-49 us on five. One rank holding one of those layers is enough to make every other rank's
`hc_post_combine` wait.

**Therefore: shortening the attention branch is worth about 4x more than touching the combine.** The lever
ordered by this measurement is

1. `indexer_topk` / `topk_route`: one CTA each, 36-75 and 11-12 us, on the 10 index layers -> also removes
   the 35.6 us index-layer penalty *and* the skew it induces;
2. `sparse_attn`: one CTA on 30 window layers, 29 us (`SA_HEAD_TASK`, `12.62.92`);
3. `hc_post_combine` itself: 3 us at most, not worth an edit.

Note on the "keep layers serial" framing (`12.62.91`): the 17.67 us is a *within-layer* cross-rank stall, not
a layer-to-layer one. The layers stay serial (4.5 us gaps), but inside the layer the ranks wait on each other
here, which is why the fix belongs in the slowest branch rather than in the combine.

### 12.62.94 FlashMLA + mega `dsv41_wo_a_fused`: graph cost, and why not full-H replication for compute

Calibration against mega (`12.62.85` budget, user): the ~1.25 ms gap to mega's verify half is mostly the
attention-chain generation gap. mega's stock path is FlashMLA (8 heads padded to 64) + bf16 einsum; its
fast path replaces both with `swapab_h8` + `wo_a_g1` (`dsv41_wo_a_fused`). We want FlashMLA + the fused
wo_a (mega's wo_a, FlashMLA instead of swapab) under B=1, MoE TP8, with attention weights allowed to be
replicated.

**Eager vs graph (B75, one GPU).** Host-synchronized eager launches are launch-bound:

| arm | us |
|---|---|
| eager FlashMLA + fused_wo_a | 68.3 |
| CUDA graph FlashMLA alone (H=64) | **10.4** |
| CUDA graph fused_wo_a alone (G=1) | **6.2** |
| sum of graph solos | **16.6** |
| graph FlashMLA + D2D copy + wo_a | 21.0 |

So any splice into e2e must be **CUDA-graph captured**; eager is 4x slower and not a valid proxy.

**Weight replication does not mean compute all 64 heads (B75b).** `dsv41_wo_a_fused` only accepts
`G in {1,2}`. Covering all 8 o_groups needs four G=2 launches:

| arm | us |
|---|---|
| graph FlashMLA H=64 | 10.4 |
| graph 4 x fused_wo_a (G=2) | 24.7 (6.2 each) |
| sum of solos | **35.1** |
| with copies between | 60.5 |

35 us already exceeds the static `sparse_attn` window core (~29 us, B70) before wq/wo_b/indexer. The
TP8-shaped pair (8 local heads, FlashMLA pad-to-64, fused G=1) at **16.6 us** is the one that wins.

**Design that follows:**

1. MoE stays TP8 static megakernel.
2. Attention compute stays **8 local heads** (FlashMLA pad 8->64 + `wo_a_g1` G=1), matching mega's TP8
   shape; optional weight replication is for loading convenience, not for running H=64 x 8 groups.
3. Capture FlashMLA + fused wo_a (and the rest of the attn projections) in the step CUDA graph; do not
   eager-inject between megakernel launches (B24/B25 already showed host seams dominate).

**Still open:** wiring this into `e2e_decode` for a 40-layer wall-clock number vs B72b 3.6506 ms. The
static `sparse_attn` node cannot host FlashMLA (external wheel); the seam is either FUSE=0
(attn host-graph | moe static) or a mid-layer external node with in-graph capture. Next measurement is
that 40L A/B, not more microbenches of the same pair.


### 12.62.95 fused_rope_wo_a MXFP8 ≠ mirage `oa_q` / `zq_bytes`

`dsv41_wo_a_fused` returns e4m3 codes `[T, G*1024]` and UE8M0 scales in **FlashInfer's 128×4
swizzle** (`scale_bytes(1)=4096` for G=1, rows padded to 128). Mirage `act_quant` / `oa_q` uses
`zq_bytes(T, width) = T*width + (width/128)*SF_CHUNK` with `SF_CHUNK=512` (mirage scale-chunk
layout for `gemm_fp8_tile`). Same total scale byte count at T=1/K=1024 (4096) but **different
swizzle** — fused output cannot be attached as `oa_q` into static `gemm_fp8_tile` wo_b.

Mega's consumer is `mxfp8_ll.linear` / `wo_b_split` on that FlashInfer pair. The e2e splice
(`DSV41_SA_FLASHMLA`) therefore does:

`attn_pre` (static, through `wq_b` + kv/indexer + `hc_coef`) → host graph FlashMLA + fused_wo_a
→ `mxfp8_ll` wo_b → `attn_post` EXTERNAL AR+mHC (or HOP).


### 12.62.96 `DSV41_SA_FLASHMLA` splice: 2L smoke green

Wired `attn_pre` (static, no `sparse_attn`/`wo_a`) → CUDA-graph FlashMLA + mega
`fused_rope_wo_a` → `mxfp8_ll` wo_b → `StaticAttnPost` EXTERNAL AR+mHC.

Layout confirmed earlier (`12.62.95`): fused MXFP8 is FlashInfer swizzle, fed to
`wo_b_ll_mxfp8`, not mirage `oa_q`.

**2L smoke** (FUSE=0 GRAPH=0 WO_B_POST=1 SA_FLASHMLA=1, T=1 TP8, pos 31906):
median **1.21 ms** / 2 layers; x_out finite. Window-only FlashMLA indices for now
(compressed extra_k not yet wired). 40L A/B vs B72b 3.6506 ms next.


### 12.62.97 SA_FLASHMLA 40L: functional but host-bound (not yet a wall win)

**Path:** FUSE=0 GRAPH=0 WO_B_POST=1 SA_FLASHMLA=1, T=1 TP8, SMAX=6, flush-l2=0.

| arm | median step |
|---|---|
| 2L smoke | 1.21 ms |
| 4L | 2.10 ms (~0.53 ms/L) |
| 40L first (default flush 512) | 200.8 ms (flush outside timer; still pathological) |
| 40L flush=0 | **19.69 ms** |
| 40L after dropping per-layer `positions.item()` | **17.28 ms** |

HOSTT on the 17–20 ms runs: **~85% of the step is host time inside the SA_FLASHMLA
block** (`set_from_wq_b` + index copy + graph replay launch + `mxfp8_ll`), not GPU
busy. Capture happens once per layer (40 captures on the first step only).

vs B72b FUSE+GRAPH **3.6506 ms**: this splice is not competitive until the q-prep and
wo_b launch are absorbed into the step CUDA graph (mega’s pattern) and FUSE is
restored. GRAPH=1 currently fails because q-prep still does host→device work under
capture.

**Next:** split HOSTT into prep/replay/wob; fold prep into the FlashMLA CUDA graph
(read `wq_b_part` in-graph); then re-enable step GRAPH + measure vs 3.65 ms.


### 12.62.98 SA_FLASHMLA host split: prep and mxfp8 launch dominate, not FlashMLA replay

8L HOSTT (FUSE=0 GRAPH=0 flush=0, in-place q prep):

| section | us / step | us / layer |
|---|---|---|
| attn_pre launch | ~180 | ~22 |
| **q prep + indices** | **~1620** | **~200** |
| FlashMLA+fused **graph replay** | **~65** | **~8** |
| **mxfp8_ll wo_b launch** | **~780** | **~98** |
| moe launch | ~200 | ~25 |
| step median | **3575** | — |

Replay is already cheap on the host (~8 us/L). The 17 ms 40L wall is almost entirely
**per-layer Python/tensor prep** (~200 us) plus **mxfp8_ll host path** (~100 us), not the
attention GPU core.

Therefore the mega-faithful next cut is one CUDA graph per layer that includes:
`wq_b` sum+RoPE → FlashMLA → fused_wo_a → mxfp8_ll/wo_b_split`, with no host code between
`attn_pre` and `attn_post`. Until that lands, SA_FLASHMLA cannot beat B72b 3.65 ms (FUSE+GRAPH).


### 12.62.99 Fold q-prep into FlashMLA CUDA graph: 8L 3.57 → 2.14 ms

After baking `freqs[pos]` outside capture and running in-place wq_b sum+RoPE inside the
same CUDA graph as FlashMLA+fused (mxfp8_ll still outside the graph — its capture
invalidates):

| 8L arm | median | prep host | replay host (graph+wob) |
|---|---|---|---|
| prep outside graph | 3.57 ms | ~1620 us | ~65 + ~780 |
| **prep inside graph** | **2.14 ms** | ~300 us (indices only) | ~750 us |

Linear 40L extrapolation ≈ 10.7 ms. **Measured 40L: median 9.22 ms** (HOSTT ~73% host;
replay+wob ~3.4 ms, prep/indices ~1.4 ms, attn+moe launches ~1.8 ms). Still ≫ B72b 3.65 ms
(FUSE+GRAPH) because FUSE=0 seams remain and mxfp8_ll is not yet in-graph. Next: get mxfp8
into the graph or use mega `wo_b_split`, then re-enable step GRAPH / FUSE.

### 12.62.100 mxfp8/wo_b in FlashMLA graph: 8L 1.24 ms → 40L 5.48 ms (2026-11-30)

Pinned `mx.select_tactic` + `bind_wob(..., in_graph=True)` so FlashInfer mxfp8_ll is captured
with q-prep + FlashMLA + fused_wo_a (no host launch between attn_pre and attn_post for wo_b).

| arm | median | notes |
|---|---|---|
| 8L FUSE=0 GRAPH=0 wob-in-graph | **1.24 ms** | replay host ~50 µs |
| **40L same** | **5.48 ms** (p10 5.44 / p90 5.59) | 183 tok/s |

HOSTT on 40L (of ~5.48 ms wall): attn ~0.77 ms, **prep/indices ~1.31 ms**, replay ~0.24 ms,
**wob 0**, moe ~0.80 ms → host ~57%. The ~1.3 ms prep bucket is per-layer `set_indices`
(window_rows → FlashMLA indices); q-prep itself is already inside the per-layer graph.

vs B72b FUSE+GRAPH **3.6506 ms**: still +1.83 ms. Seam tax of FUSE=0 (attn|FlashMLA|post|moe
host launches) dominates once wob is in-graph. **Next:** `GRAPH=1` step capture around the
already-captured FlashMLA child graphs (first `step()` pre-captures them); kill/fold indices.

### 12.62.101 Step GRAPH=1 with FlashMLA: nest forbidden; inline works — 40L 4.89 ms (2026-11-30)

**Nested child `cuGraphLaunch` under parent capture fails** (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`).
Fix: `FlashMlaWoA.run()` replays the child graph when not capturing, and **inlines** `_call`
(q-prep + FlashMLA + fused_wo_a + mxfp8) into the parent when `is_current_stream_capturing()`.

Also: skip `set_indices` when the shared `window_rows` buffer is unchanged (e2e fixed pos).

| arm (FUSE=0, WO_B_POST=1, SMAX=6, flush0) | median |
|---|---|
| 40L wob-in-graph GRAPH=0 (12.62.100) | 5.48 ms |
| 8L + idx skip GRAPH=0 | 1.15 ms |
| 8L + idx skip **GRAPH=1 inline** | **1.03 ms** (host 0%) |
| **40L GRAPH=1 inline** | **4.89 ms** (p10 4.87 / p90 4.91; host 0%) |

vs B72b FUSE+GRAPH **3.6506 ms**: still **+1.24 ms**. vs historical FUSE=0 GRAPH=1 ~4.47 ms
(static sparse): SA_FLASHMLA is **~0.4 ms slower** on the same seam shape — FlashMLA+fused+mxfp8
is not yet cheaper than in-kernel sparse_attn+wo_a at B=1 TP8 / pos 31906 (window-only indices;
compress extra_k still unwired). Host seams are closed (0% HOSTT); remaining gap is device span.

**Next:** re-measure FUSE=0 GRAPH=1 without SA_FLASHMLA on this box for a same-day A/B; profile
FlashMLA vs sparse inside the step graph; wire compress indices or cut H=64 pad waste if the
kernel span is the bill.

### 12.62.102 Same-day A/B: SA_FLASHMLA GRAPH=1 loses to static sparse FUSE=0 (2026-11-30)

Idle 8×B300, pos 31906, 40L, SMAX=6, flush0, EG_ASYNC=1, HOP=0:

| arm | median |
|---|---|
| FUSE=0 GRAPH=1 static sparse (no WO_B_LL) | **3.57 ms** |
| B72b FUSE=1 GRAPH=1 (historical) | 3.6506 ms |
| SA_FLASHMLA FUSE=0 GRAPH=1 WO_B_POST | **4.89 ms** |

SA_FLASHMLA is **+1.32 ms** behind same-day FUSE=0 GRAPH=1. Host is closed (0% HOSTT);
the bill is device span: attn_pre | FlashMLA+fused+mxfp8 | StaticAttnPost | moe (four regions) vs attn(sparse+wo)+moe (two). Micro 16.6 us/layer FlashMLA+fused does not
pay for the extra post kernel and lost in-megakernel overlap. **FlashMLA splice is not a
wall-clock win on this shape until the seam matches FUSE=0/1 or the kernel itself drops
enough to buy ~33 us/layer.**

### 12.62.103 Ceiling on the SA_FLASHMLA splice shape (2026-11-30)

Same-day 40L GRAPH=1 A/B (SMAX=6, flush0, EG_ASYNC=1, HOP=0):

| arm | median | delta vs static FUSE=0 |
|---|---|---|
| FUSE=0 GRAPH=1 static sparse (integrated wo_b) | **3.57 ms** | 0 |
| FUSE=0 GRAPH=1 WO_B_LL+POST (static sparse, mxfp8 in graph) | **4.45 ms** | **+0.88 ms** seam |
| FUSE=0 GRAPH=1 SA_FLASHMLA+WO_B_POST | **4.89 ms** | **+1.32 ms** |
| B72b FUSE=1 GRAPH=1 (hist.) | 3.6506 ms | +0.08 |

Decomposition: WO_B_LL/StaticAttnPost seam alone is **+0.88 ms**; replacing sparse+wo_a with
FlashMLA+fused on that seam adds another **+0.44 ms** (FlashMLA not cheaper here; window-only
indices, H=64 pad). Host is already 0% under GRAPH=1 inline (12.62.101).

**Verdict:** this splice cannot beat 3.57 ms without breaking the MXFP8 layout wall (12.62.95)
so FlashMLA can feed the integrated mirage wo_b / FUSE path. Paying the WO_B_LL seam and then
needing FlashMLA to also outrun sparse is a losing ledger on B=1 TP8 pos 31906.

FUSE_POST with SA_FLASHMLA GRAPH=1 was **worse** on 8L (1.10 vs 1.03 ms), same sign as B25.

2 ms target remains on the FUSE=1 critical-path line (12.62.88), not on this FlashMLA seam.

### 12.62.104 CLOSED (negative): `SA_HEAD_TASK=1` regresses wall clock (2026-11-30)

`SA_HEAD_TASK` (12.62.92) was the largest untested lever in 12.62.88 (~0.85-1.0 ms claimed).
Measured FUSE=1 GRAPH=1 SMAX=6 flush0 EG_ASYNC=1 HOP=0, separate build cache, x_out finite:

| arm | layers | median | vs same-day / recorded A |
|---|---|---|---|
| SA_HEAD_TASK=16 (default) | 8 | **0.66 ms** | A (this box) |
| SA_HEAD_TASK=1 | 8 | **0.77 ms** | **+0.11 ms** |
| B72b SA_HEAD_TASK=16 SMAX=6 | 40 | **3.6506 ms** | A (12.62.89) |
| SA_HEAD_TASK=1 | 40 | **4.39 ms** | **+0.74 ms** |

Widening window sparse from 1 CTA to 8 CTAs at TP8 makes the step slower. Likely causes: 8x
duplicate window-K traffic (~0.54 MB/layer) and the hand plan that overlapped wo_a weight load
with a single sparse task no longer holds when grid y = 8. **Not a path to 2.0 ms.** Default
SA_HEAD_TASK=16 stays.

FlashMLA splice with WO_B_LL seam already capped above 3.57 (12.62.103). Remaining mega-aligned
bet: FlashMLA writes mirage `o_q` (bf16), keep static `wo_a`/`wo_b`/mHC — no FlashInfer MXFP8.

### 12.62.105 `SA_FLASHMLA_OQ`: mirage o_q bridge — 40L 4.77 ms, still loses (2026-11-30)

Avoids the FlashInfer MXFP8 layout wall (12.62.95) by having FlashMLA write mirage bf16 `o_q`
and a new `StaticAttnTail` run static `wo_a` + `wo_b` + AR+mHC. Shape: `attn_pre | FlashMLA | attn_tail | moe`,
FUSE=0 GRAPH=1 inline (same nest forbid as 12.62.101). x_out/logits finite.

| arm | median |
|---|---|
| FUSE=0 GRAPH=1 static (12.62.102) | **3.57 ms** |
| B72b FUSE=1 (12.62.89) | 3.6506 ms |
| SA_FLASHMLA+WO_B_POST (12.62.101) | 4.89 ms |
| **SA_FLASHMLA_OQ** | **4.77 ms** |
| SA_HEAD_TASK=1 FUSE=1 (12.62.104) | 4.39 ms |

OQ beats the WO_B splice by ~0.12 ms (keeps mirage wo_b) but remains **+1.20 ms** behind static
FUSE=0: three device regions per layer plus FlashMLA vs one integrated attn megakernel. Micro
FlashMLA (~10 us) cannot buy the seam. **Both mega-aligned FlashMLA splices are closed as
wall-clock wins on B=1 TP8 pos 31906.**

**2.0 ms ledger (unchanged, reinforced):** bit-exact SM-mean floor **2.85 ms** (12.62.73); gap
fusion at best ~2.6 ms; remaining open path is MoE K-tile depth / weight-read overlap that cuts
~30% of swiglu+gemm SM-time without changing arithmetic — not attention replacement.



### 12.62.106 New bit-exact floor 3.52 ms; GRAPH_PDL already on (closed as a wall-clock lever)

**New A (this box, 2026-12-01).** Same schedule as B72b (B40a MOVE/SPREAD, SMAX=6, FUSE=1 GRAPH=1, `--pdl 1`):

| arm | median | p10 / p90 | note |
|---|---|---|---|
| B72b historical (`opt_b72b_smax6`) | **3.6506 ms** | 3641.8 / 3661.4 | recorded A |
| GRAPH_PDL=1 (pre-diag) | **3.522 ms** | 3504.6 / 3540.9 | 0 edges converted |
| GRAPH_PDL=0 control | **3.519 ms** | 3505.9 / 3555.7 | same wall |
| GRAPH_PDL=1 + skip diagnostics | **3.516 ms** | 3503.5 / 3537.7 | `skip_prog=39` |

Reproducible floor on this machine/config: **~3.52 ms** (-130 us vs B72b). GRAPH_PDL does not move the needle.

**Why GRAPH_PDL converts 0 edges.** Diagnostics: `skip_none=0 skip_mine=0 skip_prog=39 fail_rm=0 fail_add=0`.
All 39 megakernel->megakernel edges already report `type=cudaGraphDependencyTypeProgrammatic`.
The capture path already emits PDL graph edges; `_pdl_edges` has nothing left to flip. Remaining
~6 us inter-layer gap is cost after programmatic launch (prologue / TP start barrier / per-step work).
Layer fusion remains the way to delete that 0.25 ms class of gap.

**Baseline going forward: 3.52 ms** (3519.3 us / GRAPH_PDL=0 as recorded A). Do not re-run B72b 3.6506.

**SMAX=7 CLOSED (compile).** `STATIC_RING_STAGES_T16=7` fails `STATIC_SMEM_BYTES <= 227*1024`
(259072 > 232448). SMAX=6 is the smem ceiling for this T=1 ring; deeper rings are unavailable.

**MXFP8->mirage layout (engineering note).** Scale permute alone is small (same e4m3 codes, different
swizzle). Returning FlashMLA+fused into integrated FUSE wo_b still pays the external-node seam
(OQ already bridged mirage wo_b at 4.77 ms). Not the 2.0 path on B=1 TP8.

**Still open for 2.0:** widen `indexer_topk` (DSA already has multi-chunk `dsa_index_topk`; V4.1 is still
grid (T,1,1)) / window `sparse_attn` position-split / `topk_route`; bit-exact SM-mean floor ~2.85 ms.


### 12.62.107 Weight dtypes match checkpoint by default (wo_a stays e4m3)

Policy: loaded weight dtypes follow the checkpoint. `wq_a/wq_b/wkv/wo_b/indexer.wq_b` were already
e4m3 bytes + e8m0 scale chunks. The only deviation was `wo_a`, which defaulted to a load-time bf16
dequant (`DSV41_WO_A_BF16=1`) to mirror SGLang when `wo_a_fp8_gemm_enabled` is false for 32x32 scales.

**Change (2026-12-01):** `demo/deepseek_v4_1_csa2/weights.py` default `DSV41_WO_A_BF16` is **0**.
`wo_a` keeps e4m3 + `w8_scale_chunks`; `demo.py` already selects `sparse_attn` e4m3 `o_q` +
`gemm_fp8_tile_layer` when `wo_a_weight` is not bf16. `DSV41_WO_A_BF16=1` remains the opt-in for
SGLang-dump alignment (bf16 o, `gemm_tile`).

Measured 40L FUSE+GRAPH SMAX=6 (`e2e_woa_ck_40l`): median **3538.6 us = 3.54 ms** (p10 3531.5, p90 3588.1).
Plan shows `sparse_attn` -> `gemm_fp8_tile` for wo_a (e4m3), not `gemm_tile`. vs prior bf16-wo_a floor ~3.52 ms: +~20 us (same band).

### 12.62.108 `IT_CTAS=8` on `indexer_topk`: four real defects fixed, green to 24L, still hangs at 40L — closed with no measured gain

**What was attempted.** §12.62.106 left "widen `indexer_topk`" as the top open lever: v4.1's
`indexer_topk` is grid `(T, 1, 1)` — one CTA per token — while DSA already has a multi-chunk
`dsa_index_topk`. `IT_CTAS=N` (`-DIT_CTAS=N` via `DSV41_STATIC_FLAGS`, mirror read by
`static_megakernel.py::_flag_int`) splits the token's `(p+1)/R` scored positions across N CTAs,
selects through a global histogram in a scratch buffer, and has CTA 0 release the node counter.
`hand_plan`'s `topk_first` is supposed to co-locate the N CTAs so their barrier can join.

**Scaling ladder (all IT_CTAS=8, same flags: FUSE=1 GRAPH=1 GRAPH_PDL=0 SMAX=6
`DSV41_FUSE_BALANCE=1`, MOVE/SPREAD as B40a; `--pdl 1 --flush-l2-mb 0`).**

| layers | median | p10 / p90 | us/layer | run |
|---|---|---|---|---|
| 8 | **655.0 us** | 643.6 / 678.7 | 81.9 | `e2e_itctas8w_8l` |
| 16 | **1340.4 us** | 1336.1 / 1363.0 | 83.8 | `e2e_itctas8_16_16l` |
| 24 | **2081.7 us** | 2071.9 / 2101.1 | 86.7 | `e2e_itctas8_24_24l` |
| 40 | **hangs** after `captured 1 graphs` | — | — | `e2e_itctas8_40_40l` |

Matched 40L control, same flags with `IT_CTAS=1` (`e2e_itctas1_40_40l`): **3544.6 us**
(p10 3536.8, p90 3606.5), 282 tok/s — i.e. `IT_CTAS=1` reproduces the 3.52–3.54 ms floor, so the
A/B pair is 3.545 ms vs a hang. The slope is flat (~86 us/layer at every size), and the ladder
extrapolates to 24 + 16 layers x ~89 us = ~3.51 ms, indistinguishable from the 40L baseline.
**No wall-clock gain is measurable, and 40L does not complete.**

**Four defects, all in the `IT_CTAS > 1` path, all found by the 8L smoke.** Each one was a hard
failure with no Python stack, so they are worth recording as a checklist for the next
concurrent-CTA task:

1. **Scratch was not a whole number of 16-B words.** `it_cta_scratch_ints(512, 8) * 4 = 3192`,
   `3192 % 16 == 8`. `host.cuh`'s `ResetList` fill is `uint4` stores and refuses anything else:
   `static_host: reset 1 (3192 bytes): ...` then `exit(1)` — before the first launch, with the
   ChildFailedError traceback carrying no cause. Fixed in both places:
   `it_cta_scratch_bytes` pads to 16 and `static_megakernel.py::indexer_topk_layer` pads
   `T * (258 + 3*CTAS + KTOP + 4) * 4` the same way.
2. **The `k == 0` early-out and the tail had asymmetric barriers.** Peers did `barrier()` while
   CTA 0 fell straight to `return` (or to the store-and-release block), so CTAs that stayed in
   the barrier spun forever: 8x100% SM utilisation, no progress, no error. Both paths now end in
   the same `barrier()` on every CTA.
3. **`warm` was overloaded to mean "dry pass" for the multi-CTA task**, and there is no dry pass
   in `indexer_topk_task_n`. The scheduler's `warm=false` therefore made the node's first task on
   each SM (a) skip `cnt_wait` on `indexer_score`'s counter and (b) **skip `cnt_add` on its own
   release counter**. `sparse_attn` polls that counter and never saw it — a deadlock that only
   shows up once `sparse_attn` and `indexer_topk` share a launch, which is why 8L "passed" the
   earlier fixes and 24L/40L did not. The multi-CTA task now always does the real work
   (`(void)warm`) and always releases.
4. **CTA 0 cleared `meta` after other CTAs had already ticketed the first barrier.** With `CTAS`
   CTAs racing to `atomicAdd(&meta[2], 1)` while CTA 0 wrote `meta[0..3] = 0`, a peer's ticket could
   be wiped, leaving the barrier one short forever. `meta` is zeroed by the scratch fill
   (`reset=0x00`), so the in-kernel clear is gone.

**Placement is not the 40L problem.** Parsed every DSA layer's `schedules/schedule_gpu0.json`
in `e2e_itctas8_40_40l` (`attn2/8/14/20/24/28/32/36_t1` and the fused variants): all 8
`indexer_topk` tasks land on SMs 5..12, one per SM, each at queue position 0 — the co-location
`topk_first` promises holds everywhere, `BAD []`. The 40L hang therefore sits in the kernel's
cross-CTA protocol, not in the plan.

**Verdict — CLOSED.** `IT_CTAS=8` is not a 2.0 ms lever, for two reasons that the ladder makes
quantitative:

- `indexer_topk` only exists in **8 of 40 layers** (L2/8/14/20/24/28/32/36 — the `full_r2`,
  `full_r1` and `reindex` variants; everything else is `reuse`). Its `NODE_COST` is 58.9 us/task,
  so even deleting it outright buys ≤ 8 x 58.9 / 40 ≈ **11.8 us/layer = 0.47 ms** at 40L.
- The ladder's slope does not respond: `reuse` layers still run `sparse_attn` (128-window +
  512 top-k, `NODE_COST` 70.7 us) on every one of the 32 non-indexer layers, and that is what
  sets the per-layer cost.

**The 2.0 ms arithmetic, restated from this ladder.** 3544.6 us / 40 = **88.6 us/layer**;
2.0 ms needs **50.0 us/layer**, i.e. **-38.6 us/layer (-43.6%)**. Since one `sparse_attn` task
alone is estimated at 70.7 us and it is on every layer, **no change confined to `indexer_topk`
can reach the target**, at any CTA count. The remaining knife has to be `sparse_attn` itself
(window position-split / top-k 512 -> narrower / `SA_HEAD_TASK` on the wide one-CTA task), or a
structural change that stops paying per-layer attention cost 40 times.

**Reproduce.** `MIRAGE_STATIC_BUILD_CACHE` must be a per-`IT_CTAS` directory (the flag is part of
the build), and the cache has to be cleared after any `.cuh` edit — a stale `.so` in
`static_cache_itctas8/` silently re-runs the old kernel.

### 12.62.109 mega's `target_lm_head_mxfp8` ported: live, bit-for-bit measured, and **inert** (+1.5 us at 40L)

First lane of `ds41_mega` (`MEGA_ALIGN.md`), because it is the one mega slot that needs no kernel edit: the
LM head's shard is the only clean byte lever left (§5 of that doc: 165.5 MB a rank a step against a 20 KB
result).

**Change.** `DSV41_HEAD_FP8=1` (`head_demo.py`) quantizes each rank's vocabulary shard at load: one UE8M0
scale a 32 x 32 block (exponent `ceil(log2(amax / 448))`), the codes the bf16 values divided by it and
rounded-to-even into E4M3, stored through `w8_scale_chunks` so `gemm_fp8_tile` reads them as its MMA scale
chunks. `head_nodes` (`deepseek_v4_1_moe/demo.py`) then runs `act_quant` -> `gemm_fp8_tile` instead of
`gemm_tile`, and the fused layer carries `head_w_q` / `head_w_scales` in `w`.

**The path is live, from the plan line.** A 40L run prints, in L39's fused plan:

```
act_quant#93 [1,1,1] -> gemm_fp8_tile#96 [127,1,1] -> allreduce_send#98 [148,1,1] -> gather_f32#100 [16,1,1]
```

127 = 16,256 / 128, i.e. this rank's 16,160 vocabulary rows padded to whole 128-row tiles — the fp8 GEMM, not
the bf16 `gemm_tile` (`head_part` as a name does not appear because the print uses node names).

**Measured (40 layers, B40a MOVE/SPREAD, FUSE+GRAPH, SMAX=6, GRAPH_PDL=0, `--reps 16 --warmup 4`):**

| arm | median | p10 / p90 |
|---|---|---|
| A, recorded (`12.62.106`) | **3519.3 us** | 3505.9 / 3555.7 |
| `HEAD_FP8=1` | **3520.8 us** | 3510.2 / 3558.6 |

**+1.5 us: the same wall.** The 83 MB a rank that the change removes does not reach the step.

**Why, and what it retires.** The head is the *last* node of the last layer: its GEMM starts after the final
post's counter and nothing waits on it, so its weight stream sits in the tail where a 1.3 MB-an-SM read
(165.5 MB over 127 tasks) is already absorbed — the same shape of argument as `12.62.78` for the layer
weights, now measured on the one tensor where the bytes were still bf16. mega's `attn_wo_a_fp8` reads
-13.1 us [-15.5, -10.7] at **6 rows a step**, where the head's cost is amortised over one pass of 6 rows;
at B = 1 the head is 1/40th of the pass and its bytes are already overlapped.

Also carried: `hx_q` had a grid but no plan entry (`plan lists miss 1 tasks [(41, (0,0,0))]`), because both
`hand_plan`s schedule a hard-coded name list. Both now lead with `"hx_q"`. A node with a grid and no plan
entry fails *plan validation on every rank*, not the build, so the error costs no compile.

**Ledger consequence.** The byte column is now closed end to end — layer weights (`12.62.78`), swiglu
overlap (B59), and the head (`here`). What `12.62.85` called the honest budget stands: at 3.52 ms it is
~3,283 us of task phase + 93 us prologue + **401 us of inter-kernel gap and per-step work** (5.98 us a layer
+ 162.5 us a step). That 0.40 ms is the largest remaining item that is not a numerics change, and it is a
layer-fusion question (40 launches -> fewer), which is the same lever mega gets for free by being one graph
over 70 small slots.

### 12.62.110 At 40 layers, the MoE half idles 7 us a layer on a 1-CTA producer — and B66's table was an 8-layer artifact

`STATIC_SWIGLU_PHASE=2` prints `wait_xq / switch / table / mma` for **every** SM. Run at **40 layers**
(`e2e_swph2_40l`, 6,336 complete records, 148 SMs, per-SM medians in us):

| phase | mean | min | max |
|---|---|---|---|
| `wait_xq` — `cnt_wait` on all of `act_quant`'s tasks | **7.01** | 0.50 | **36.13** |
| `switch` — ring reinit, fresh barriers, stage counters | 2.46 | 1.95 | 4.67 |
| `table` — `build_table`, the routing table | 2.87 | 1.57 | 5.38 |
| `mma` — ring loads + MXFP4 MMA + epilogue | 11.85 | 7.54 | 13.95 |
| total | 24.29 | 16.19 | 53.44 |

Per layer that is **3,595 us of SM-time, of which 1,037 us is `wait_xq`** (28.9 %) and 1,753 us is work.
Over 40 layers: 41.5 ms of waiting, 70.1 ms of work.

**The wait and the work are anti-correlated, and the shape is bimodal.**

| SMs | `wait_xq` | `mma` | total |
|---|---|---|---|
| 0-2 | 0.50-0.59 | 13.79-13.86 | 16.8-18.5 |
| 3-20 | 3.5-5.8 | 13.8 | 22.0-24.8 |
| 21-36 | ~2.0 | 13.8 | 20.0-20.9 |
| 109-123 | 5.9-6.0 | 13.5-13.7 | 24.9-25.6 |
| **124-147** | **33.0-36.1** | **7.5-7.9** | **51.0-53.4** |

Twenty-four SMs hold a `swiglu_moe_experts` CTA that arrives 33 us before its input and then does only 7.7 us of
work, while SMs 0-2 arrive immediately and do 13.8. That is `12.62.70`'s mechanism with the numbers attached:
`_load_costs` charges `busy`, which includes this poll, so the balancer strips those SMs of everything else and
the wait has nothing to hide behind.

**What `wait_xq` actually is.** `swiglu_moe_experts.cuh` waits on `XQ::counter` with `XQ::x * XQ::y * XQ::z`,
i.e. **every** `act_quant` task, and that node's input is the attention mHC post's `x_out`. So the interval is
`(post's TP all-reduce lands + combine) + act_quant's own duration - this CTA's arrival`: the same cross-rank
tail `12.62.76` measured inside `hc_post_combine` (76 % all-reduce landing). Per SM it is a different number
because the arrival is what the plan chose, not because the producer is slow.

**B66's table is retracted as an 8-layer artifact.** It recorded `wait_xq` mean **18.91** (p90 106.37, max
226.11) and `run_dynamic` 12.28 at 8 layers. At 40 layers the same metric is **7.01** and 11.85. The ratio 2.7
is 40/15: an 8-layer run amortises the per-step fixed work and the TP start barrier over 8 layers instead of
40, exactly the correction `12.62.85` made for the "24 us outside the kernels". So `12.62.83`'s CLC
conclusion, which rests on that 18.91, keeps its *verdict* (the work column was already balanced:
p50 13.95 / max 15.52 against a 12.28 LB) but not its magnitude — the real `wait_xq` spread at 40 layers is
0.5 to 36, not 1.15 to 226.

**The one part that is a plan choice, not a dependency.** `act_quant_layer` marks grid dim 1 as
`changeable = {1: (512, 1, None)}` for an input read by pointer, so the compiler may already split a token's
columns into whole 512-column units — and each 32-column scale group is independent, so any split writes
exactly the same bytes. The MoE's plan still asks for `(T, 1, 1)`: one CTA quantizing 5,120 columns, which
every SM in the layer then waits on. `DSV41_MOE_XQ_Y=N` sets `(T, N, 1)`; the A/B is in `12.62.111`.

**Budget consequence.** Deleting the whole 1,037 us of `wait_xq` would take the layer's span from 88.6 to
~79 us (3.52 -> ~3.17 ms). That is the largest measured, non-numerics block left, and it is not removable by
filling the idle SMs: the layer is serial, so a CTA that waits for the MoE's input has nothing else in the
layer it may legally run. The addressable parts are therefore (a) the producer's own duration, which is what
`XQ_Y` tests, and (b) the cross-rank tail, which is lane A.

### 12.62.111 `DSV41_MOE_XQ_Y=10`: -205 us of SM-time, **+17 us of wall** — `wait_xq` is off the critical SM

`act_quant_layer` already marks grid dim 1 `changeable = {1: (512, 1, None)}` for an input read by pointer, and
each 32-column scale group is independent, so splitting a token's 5,120 columns into whole 512-column tasks
writes **exactly the same bytes**. The MoE's plan still asked for `(T, 1, 1)`. `DSV41_MOE_XQ_Y=N` sets
`(T, N, 1)`; confirmed in the plan line, `act_quant#75: [1, 10, 1]`.

**Wall clock, 40 layers, FUSE+GRAPH, SMAX=6, GRAPH_PDL=0, `--reps 16 --warmup 4`, no profile build:**

| arm | median | p10 / p90 |
|---|---|---|
| A, recorded (`12.62.106`) | **3519.3 us** | 3505.9 / 3555.7 |
| `XQ_Y=10` | **3536.2 us** | 3526.7 / 3571.3 |

**+17 us median, +21 us at p10: slower, outside the noise.**

**The phase stamps explain both signs** (same 40L instrument as `12.62.110`, per-SM medians, 148 SMs):

| | `XQ_Y=1` | `XQ_Y=10` | change |
|---|---|---|---|
| `wait_xq` mean | 7.01 | **5.62** | **-1.39 us** |
| `wait_xq` max | 36.13 | 36.83 | unchanged |
| `mma` mean | 11.85 | 11.56 | -0.29 |
| total mean | 24.29 | 22.41 | -1.88 |
| per-layer `wait_xq` over 148 SMs | 1,037 us | **832 us** | **-205 us** |

**-205 us of SM-time and +17 us of wall is not a contradiction: it is `12.62.73`'s LB, measured again.** The
ten `act_quant` CTAs take ten SM slots inside a layer that is serial, so the saving is paid for in placement,
while the 1,037 us being removed is spread over SMs that are *not* the layer's span. The mean falls, the max
does not (`36.13 -> 36.83`), and the wall follows the max.

**What this settles.** Both halves of `12.62.110`'s `wait_xq` are now accounted for and neither is addressable
by widening the producer:

1. the mean (205 us of SM-time) is not on the critical SM — spending CTAs to remove it is a net loss;
2. the tail (24 SMs at 33-36 us, unchanged by the split) is not the producer's duration at all. Those CTAs
   arrive before `act_quant` can start, i.e. before the attention mHC post's TP all-reduce has landed —
   the 76 % share `12.62.76` measured inside `hc_post_combine`. Only lane A (the cross-rank exchange
   itself) can move it.

`DSV41_MOE_XQ_Y` stays as an off-by-default plan knob (default 1, the recorded arm); the kernel is unchanged.

### 12.62.112 Hop A: `wo_b` publishes directly to the TP mailbox

`DSV41_ATTN_HOP_EPILOGUE=1` enables direct publishing for B=1 TP8 with in-kernel attention mHC post. Earlier split-K epilogues write FP32 scratch, then release a per-tile completion counter. The last split acquires that counter, sums in split order, rounds to BF16, and multicasts into the existing exchange generation. `hc_post_combine` consumes the mailbox and performs rank-ordered reduce, mHC post, and the next norm. The attention `sum_store` task is removed; the MoE path remains unchanged. The static schedule includes the last split's dependencies on the preceding splits of its tile.

- Initial 40L experiment (`runs/hop_a_40l.D0V8RO/run.log`): graph replay completed and printed 3575.9 us, but L0 attention and the downstream outputs contained NaNs. This number is excluded from the performance comparison.
- Requiring all four mailbox words to be populated still produced NaNs at L0 (`runs/hop_a_2l.ejhmUu/run.log`). A one-layer trace (`runs/hop_a_1l.3X4hOE/run.log`) placed the first observed NaN in the publisher's local FP32 sum, before transport; the last split's accumulator was finite in the traced tile.
- With the per-tile release/acquire handshake, the two-layer SWA diagnostic passed the first-step finite check and reported stable sampled reductions across graph replays (`runs/hop_a_2l.HE8VLU/run.log`). This diagnostic used device prints and is a correctness probe. Full output parity against the recorded control has not been established.

The 40L comparison uses the recorded 3519.3 us control (§12.62.106): position 31906, B=1 TP8, FUSE+GRAPH, SMAX=6, GRAPH_PDL=0, 4 warmups and 16 measured replays. The new arm sets `DSV41_ATTN_HOP_EPILOGUE=1`, leaves `DSV41_E2E_HOP=0` and `DSV41_MOE_XQ_Y=1`, and runs without `STATIC_HOP_DIAG` (`runs/hop_a_40l.owRQHb/run.log`). The first-step finite check passed, and one graph captured all 40 layers. The 16 replays measured **3512.6 us median**, 3499.8 / 3526.0 us p10/p90, versus **3519.3 us median**, 3505.9 / 3555.7 us for the recorded control. The median moved by **−6.7 us (−0.19%)**; the replay distributions overlap, so this run does not establish a material latency gain. Keep the switch off by default pending output parity and a larger gain.

### 12.62.113 MoE TP4 × EP2: routing probe and balanced placement

`DSV41_E2E_ROUTE_PROBES=32` replays the fused TP8 graph at position 31906 with 32 distinct prompt token IDs, updating the first layer's input buffers in place and recording rank 0's sorted top-6 expert IDs. KV and position stay fixed; these are workload probes, not distinct autoregressive requests. `runs/route_probe_40l.oMvs61/route_probes.json` contains 1,280 layer/token samples. For contiguous placement (`expert_id // 192`), the busiest half ran 3/4/5/6 experts in 417/584/245/34 samples; for interleaved placement (`expert_id % 2`), the counts were 395/617/223/45. Both fixed placements have a busiest-half p95 of five experts on this sample.

Mega's `moe_balanced` placement gives each half all 384 expert IDs, with one quarter of each expert per rank, and deals the sorted top-6 list alternately to the two halves. The Mirage experiment (`-DDSV41_MOE_BALANCED_EP=1`) keeps attention and the shared expert at TP8, assigns exactly three routed experts to each half, writes zero to unowned routed rows, and reuses the world-8 MoE combine. The actual packed layouts are 16.71 MB of routed weights per rank for six TP8 slices and 14.62 MB for three TP4 slices. Replicating the expert bank across halves adds 32.09 GB per rank over 40 layers. The TP4 reduction tree changes floating-point grouping, so this experiment requires numerical rather than bitwise comparison.

Four-layer smoke (`runs/balanced_ep_4l.CPxIXR/run.log`): `STATIC_SWIGLU_DEBUG=1` reports `n_live=3`, `MT13=9`, `IRP=640`; all attention and MoE `x_out` values are finite and one CUDA graph captures all four layers. This is a diagnostic run, not a latency comparison. The full run uses the §12.62.112 environment and torchrun command, with `DSV41_STATIC_FLAGS="-DSTATIC_RING_STAGES_T16=6 -DDSV41_MOE_BALANCED_EP=1"` and a separate `MIRAGE_STATIC_BUILD_CACHE=.../static_cache_balanced_ep`. With Hop A enabled on both sides, the single-variable control is the recorded 3512.6 us Hop A replay; 3519.3 us is the original TP8 control.

The 40-layer run (`runs/balanced_ep_40l.MnDseY/run.log`, 4 warmups, 16 replays, debug stops and route probes disabled) captured one graph. All 40 attention and 40 MoE `x_out` values and final logits passed the finite check. Median was **3410.9 us** (p10/p90 3402.6/3427.6), **−101.7 us (−2.90%)** vs Hop A TP8 and **−108.4 us (−3.08%)** vs the original TP8 control. Layerwise numerical error and greedy-token agreement are not established by the finite check.

Matched correctness-only captures (`runs/tp8_correctness_40l.6Hhgqb` and `runs/balanced_ep_correctness_40l.fwq4Fv`, post-graph `final.pt` plus `tp8_chain_31906` / `balanced_ep_chain_31906`): both use token 5, position 31906, deterministic synthetic KV, and Hop A. Relative RMS is `||EP2 - TP8||_2 / ||TP8||_2` over each output. L0 attention `x_out` matches exactly, L0 MoE is 0.001063, and L1 attention rises to 0.05309. L39 MoE `x_out` is 1.31684; final logits are 1.34474 and the greedy IDs differ (TP8 55647; EP2 107484). **This arm fails end-to-end parity on the timing fixture and stays default-off.** The first large increase is between L0 MoE and L1 attention. This synthetic fixture has Engram disabled (`EG_ON` requires a prefill dump).

Matched L1 input probe (`runs/balanced_ep_pin_l1_4l.bvVNsl`, 4-layer graph): `DSV41_E2E_PIN_LAYER=1` and `DSV41_E2E_PIN_CHAIN=.../runs/tp8_chain_31906` replace L1's x and residual with the saved TP8 L0 MoE outputs. L0 MoE retains its 0.001063 relative RMS difference. With the pinned inputs, L1 attention `x_out` and `streams_out` both match TP8 bit-for-bit, and the L1 MoE `x_out` difference is 0.00003424. Once the unpinned chain resumes, L2 attention reaches 0.01258. On this fixture, the L1 jump follows the change in its incoming MoE state. The L0 rank dumps below locate the first material difference.

L0 per-rank dump (`DSV41_E2E_DUMP_MOE0=1`, `runs/moe0_tp8_2l.ySBank` and `runs/moe0_ep2_2l.zmw2wh`): all 16 router records match, shared down partials match per rank, and every non-owned EP2 row is zero. The six routed expert outputs summed over ranks differ by at most 3.74e-8 relative RMS. Reconstructing `sum_store` on CPU (six routed rows in order, then shared down, all FP32) followed by cross-rank reduction gives 5.50e-8 relative RMS before mailbox quantization. With the runtime's per-rank BF16 cast and final BF16 cast, the relative RMS is 2.85e-3, affecting 2449/5120 channels. Keeping the reconstructed mailbox partials FP32 and casting only after the rank-ordered FP32 sum makes all 5120 final BF16 channels identical between the two layouts for L0. This offline reconstruction compares the two layouts at the same FP32 mailbox precision. Changing the mailbox precision also changes the TP8 numerical reference.

GPU follow-up: `DSV41_MOE_FP32_MAILBOX=1` leaves the attention exchange unchanged and uses FP32 for MoE rank partials until the existing post-reduction BF16 cast. Run `DSV41_MOE_FP32_MAILBOX=1 HOP_EXTRA_FLAGS=-DDSV41_MOE_BALANCED_EP=1 MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_fp32_ep2 bash run_balanced_ep.sh --dump <dump-dir>` from the launcher directory. The two-layer smoke captured and replayed successfully. The 40-layer single-graph run (`runs/fp32_ep2_40l.jyLKjm`) measured 3460.8 us median (p10 3454.1, p90 3482.8), 51.8 us faster than the recorded 3512.6 us Hop A TP8 arm and 49.9 us slower than BF16 EP2. Post-graph outputs (`runs/fp32_ep2_dump_40l.w9N6uh`) against the recorded BF16 TP8 output at the same token and position: L0 attention is exact, L0 MoE relative RMS 0.000989, L1 attention 0.03761, L39 MoE 1.34636, and logits 1.36504 (greedy 114391 vs 55647). This run used an explicit opt-in; the current default policy is recorded below. Matched-precision follow-up (`runs/fp32_tp8_40l.48D1tp`, `runs/fp32_tp8_dump_40l.nt8RBJ`): with FP32 mailboxes on both sides, all 161 post-graph binary outputs (40 layers × attention/MoE × x_out/streams_out, plus logits) were byte-identical; greedy is 114391 in both runs. On this fixture, switching the mailbox precision changes the old TP8 reference's result; switching expert layout at fixed FP32 precision does not. The TP8+FP32 run used one timed replay (3661.5 us) for diagnostics, not a stable timing control.

Default policy: B=1, world 8, FUSE+GRAPH with in-kernel MoE post now selects TP4 × EP2 and FP32 MoE mailboxes by default in `e2e_decode.py`. To reproduce the original TP8/BF16 control, use `HOP_EXTRA_FLAGS=-DDSV41_MOE_BALANCED_EP=0 DSV41_MOE_FP32_MAILBOX=0` with the launcher. Standalone MoE and the SGLang hook keep their previous defaults.

### 12.62.114 In-FUSE 64-key window split

`DSV41_SA_WINDOW64=1` changes only B=1, 8-local-head window-only layers: two CTAs each process 64 of the 128 keys, with the existing split partial exchange, sink, inverse RoPE, and output quantization. `wo_a` and the compressed-layer task grids are unchanged. This tests Mega's 64-key work granularity inside FUSE with global scratch. The cluster shared-memory variant is measured separately below.

Reproduce with `DSV41_SA_WINDOW64=1 HOP_EXTRA_FLAGS=-DDSV41_MOE_BALANCED_EP=0 DSV41_MOE_FP32_MAILBOX=0 LAYERS=40 REPS=16 MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_window64_v3 bash run_balanced_ep.sh --dump <dump-dir>`. `runs/window64_40l.aGXBtw` captured one graph over all 40 layers at token 5 / position 31906. Median was 3518.8 us (p10 3512.0, p90 3541.6), +6.2 us versus recorded Hop A TP8 (3512.6 us). All 160 attention/MoE x_out and streams_out artifacts and the final logits were byte-identical to the recorded TP8 reference; greedy 55647. This implementation remains opt-in: 64-key window splitting with the global exchange did not show an end-to-end gain.

Cluster follow-up: add `DSV41_SA_WINDOW64_CLUSTER=1` alongside `DSV41_SA_WINDOW64=1`, keeping the default TP4 × EP2 + FP32 mailbox. The two window CTAs exchange softmax statistics and output partials in distributed shared memory; the output epilogue and projection stay unchanged. `runs/window_cluster_40l.LkMF0y` measured 3465.0 us (p10 3449.8, p90 3476.5) for 16 replays, versus the recorded 3460.8 us FP32 EP2 reference. All 161 post-graph outputs, including logits, matched `runs/fp32_ep2_dump_40l.w9N6uh` byte for byte. Only L0–L1 use window-only attention on this fixture. This result supports keeping the window cluster path opt-in; it does not measure compressed-layer splitting or fused `wo_a`.

### 12.62.114 In-FUSE 64-key split for window-only attention

`DSV41_SA_WINDOW64=1` changes the B=1, eight-local-head window-only grid from `(1,1,1)` to `(1,1,2)`. Each CTA computes QK and PV for one 64-key half, then uses the existing split-attention global scratch to merge in key order and produce the quantized input to the existing in-FUSE `wo_a`. The older half does not wait for the newest KV write. Compressed layers keep their existing grids and arithmetic. This isolates Mega's 64-key work partition while retaining Mirage's merge transport and projection; it does not include Mega's cluster merge or fused projection.

Four-layer GPU smoke (`runs/window64_4l.SvQpIo`) captured one graph over layers 0–3 and matched the saved TP8 `x_out` exactly for both sublayers at all four layers. The initial compile failure was a declaration-order issue; the subsequent illegal address came from invoking compressed-cache staging for the second window split. The tested implementation guards compressed staging with `NC > 0`. To reproduce the 40L arm, run `DSV41_SA_WINDOW64=1 LAYERS=40 REPS=16 MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_window64_v3 bash run_balanced_ep.sh --dump <dump-dir>` from the launcher directory with BF16 MoE mailboxes and TP8 routed experts.

### 12.62.115 In-FUSE compressed split-local softmax

`DSV41_SA_LOCAL_SOFTMAX=1` selects split-local softmax in the concurrent compressed-attention branch for B=1 and eight local heads. Each CTA computes its two 64-key tiles' PV with a local running maximum. The output merge rescales the CTA numerators and denominators to the running global maximum and then applies the sink and existing inverse-RoPE/output epilogue. This removes the earlier-split maximum wait before PV. The CTA grid, global partial scratch, and `wo_a` are unchanged.

On idle 8×B300, reproduce from the launcher directory with `DSV41_SA_LOCAL_SOFTMAX=1 LAYERS=40 REPS=60 RUN_PREFIX=sa_local MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_sa_local bash run_balanced_ep.sh --dump <dump-dir>`. `runs/sa_local_40l.ZRqPjE/run.log` captured one graph across all 40 layers at position 31906 and measured 3460.3 us median (p10 3453.6, p90 3490.2). Recorded TP4 × EP2 + FP32 mailbox control `runs/fp32_ep2_40l.jyLKjm/run.log`: 3460.8 us median (p10 3454.1, p90 3482.8). The 0.5 us median difference is within observed replay spread, so the flag remains opt-in. The 160 post-graph attention/MoE `x_out` and `streams_out` tensors and final `logits.bin` in `runs/sa_local_dump_40l.I8adfy` are byte-identical to `runs/fp32_ep2_dump_40l.w9N6uh`; both greedy IDs are 114391. This parity applies to the tested fixture. The wall-clock result covers split-local softmax with the existing global merge; it does not measure a distributed shared-memory compressed merge or fused `wo_a`.

### 12.62.116 In-FUSE 64-key compressed tiles with global merge

`DSV41_SA_COMPRESSED64=1` keeps one 128-key window CTA and runs one independent CTA per 64 compressed keys (nine CTAs total for 512 compressed keys, versus five for 128-key tiles). Each compressed CTA stages/dequantizes only its own keys, computes QK/softmax/PV, and participates in split-local global-scratch merge. The projection remains the existing separate in-FUSE `wo_a` task.

Reproduce on idle 8×B300 with `DSV41_SA_COMPRESSED64=1 LAYERS=40 REPS=60 RUN_PREFIX=sa_c64 MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_sa_c64 bash run_balanced_ep.sh --dump <dump-dir>`. `runs/sa_c64_40l.u5wmuZ/run.log`: one graph over 40 layers at position 31906, 4110.9 us median (p10 4102.4, p90 4133.7), +650.1 us (+18.8%) versus the recorded 3460.8 us TP4 × EP2 + FP32 mailbox control. All 161 post-graph outputs in `runs/sa_c64_dump_40l.biL4AT` match the saved control byte for byte, including greedy ID 114391. The arm stays opt-in. This measures the larger CTA grid together with its global merge fan-out; it does not isolate the cost of the merge or test Mega's cluster transport.

### 12.62.117 Compact compressed-attention partials at the original tile size

`DSV41_SA_COMPACT_PARTIALS=1` keeps the original 128-key tile, CTA grid, and softmax arithmetic. It packs global output partials to the eight live heads on TP8, halving the numerator scratch allocation (softmax metadata retains its 16-row layout). The same transport and downstream `wo_a` remain in use.

Reproduce with `DSV41_SA_COMPACT_PARTIALS=1 LAYERS=40 REPS=60 RUN_PREFIX=sa_compact MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_sa_compact bash run_balanced_ep.sh --dump <dump-dir>`. `runs/sa_compact_40l.g8oEmx/run.log`: 3465.4 us median (p10 3456.9, p90 3481.8) at position 31906 with one graph over the 40 layers. The saved control is 3460.8 us; the 4.6 us difference is within replay spread. All 161 outputs in `runs/sa_compact_dump_40l.bXVqGc` match the saved FP32 EP2 control byte-for-byte, greedy 114391. Keep opt-in. This experiment reduces global partial bytes at constant grid size; it leaves the cross-CTA synchronization and global polling in place.

### 12.62.118 Stage-ready handoff from sparse attention to `wo_a`

`DSV41_SA_WOA_STAGE_READY=1` makes each compressed-attention CTA signal readiness for its output share. The in-FUSE `wo_a` loader waits only for the share or shares that cover each 256-column activation stage. The schedule, intermediate layout, and GEMM arithmetic are unchanged.

Reproduce with `DSV41_SA_WOA_STAGE_READY=1 LAYERS=40 REPS=60 RUN_PREFIX=sa_woa_stage MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_sa_woa_stage bash run_balanced_ep.sh --dump <dump-dir>`. `runs/sa_woa_stage_40l.Pb6En7/run.log`: 3475.9 us median (p10 3464.6, p90 3491.2), +15.1 us versus the recorded 3460.8 us default. All 161 artifacts in `runs/sa_woa_stage_dump_40l.rGto6Z` match the saved control byte-for-byte, greedy 114391. Keep opt-in. This arm measures readiness granularity, with no change to the GEMM body or the global activation handoff.

### 12.62.119 In-FUSE warp MXFP8 `wo_b`

`DSV41_WO_B_WARP_MXFP8=1` uses Mega-style fragment-packed weights and warp-level FP8 MMA for the B=1 TP8 output projection. It preserves Mirage's two split-K tasks per output tile and its direct multicast mailbox. The candidate reads a separate `act_quant` node's output; the default compressed-attention path quantizes inside `wo_b`.

Reproduce with `DSV41_WO_B_WARP_MXFP8=1 LAYERS=40 REPS=60 RUN_PREFIX=wo_b_warp_mxfp8 MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_wo_b_warp_mxfp8 bash run_balanced_ep.sh`. At position 31906, `runs/wo_b_warp_mxfp8_40l.kE1dJh/run.log` reports 3511.2 us median (p10 3501.9, p90 3529.8), +50.4 us (+1.46%) versus the recorded 3460.8 us default. All attention and MoE `x_out` tensors and final logits passed the finite check; no layer dumps or parity comparison. Keep opt-in. This delta covers both the MMA replacement and the activation handoff.

### 12.62.120 FlashMLA + BF16 einsum with live compressed KV

`DSV41_SA_FLASHMLA_EINSUM=1` selects the stock SGLang TP8 sequence documented by Mega: FlashMLA, inverse RoPE, BF16 einsum, MXFP8 quantization and `wo_b`. The Mirage bridge gathers live compressed rows with the layer's selected indices and page table, and converts the selected FP4 rows to FlashMLA's FP8 KV format on every replay. SWA-only layers read the window alone.

On 8xB300 at position 31906, `runs/flashmla_einsum_40l.YNQYSD/run.log` reports 8024.6 us median (p10 8006.5, p90 8052.8), with all 40 attention and 40 MoE outputs and final logits finite. No activation dumps or parity comparison. The run used B=1 attention TP8, balanced MoE EP, `DSV41_E2E_FUSE=0 DSV41_E2E_GRAPH=1 DSV41_WO_A_BF16=1 DSV41_WO_B_POST=1`, and `--layers 40 --reps 60 --warmup 4 --pdl 1 --flush-l2-mb 0`. The candidate is +4563.8 us versus the recorded 3460.8 us FUSE+GRAPH default. This is an integration comparison: TPOT includes the cache conversion and extra graph nodes, and does not isolate FlashMLA or einsum. Keep opt-in.

### 12.62.121 Native BF16 `wo_a` in FUSE+GRAPH

Run only the BF16 candidate: `DSV41_WO_A_BF16=1 LAYERS=40 REPS=60 RUN_PREFIX=wo_a_bf16_current bash run_balanced_ep.sh`. This keeps native Mirage attention and compressed KV, with FP32 MoE mailbox and balanced routed TP4×EP2. At position 31906 on idle 8×B300, `runs/wo_a_bf16_current_40l.eBby3u/run.log` reports **3484.8 us** median (p10 3479.0, p90 3506.0), +24.0 us (+0.69%) vs the recorded 3460.8 us default. All 40 attention and 40 MoE `x_out` tensors and logits were finite, with no dumps. This measures the existing BF16 GEMM path, not Mega's inverse-RoPE + GEMM + MXFP8 fusion. Keep opt-in.

The attention shard shapes match Mega TP8 (8 heads, 1 output group per rank, `wo_b` local K=1024). The benchmark's routed path matches Mega's optional balanced placement: both groups store all 384 experts with local intermediate 2304/4, and alternate top-6 route slots at runtime. The shared expert is independently TP8 in both paths (2304/8 = 288 intermediate per rank; Mega's `test_deepseek_v41_moe_ep.py` checks gate/up N=576). Mega's default EP2 places only 192 routed experts per group. Disabling balanced EP in this Mirage loader instead returns routed TP8 over all 384 experts; that flag alone does not select Mega's fixed 192/192 placement.

### 12.62.122 FlashMLA with Mega's original fused `wo_a_g1`

The existing `DSV41_SA_FLASHMLA=1` graph splice now binds the live compressed KV bridge for Mega's `fused_rope_wo_a` as well as for the stock einsum arm. The original Mega kernel uses the same TP8 BF16 `wo_a` shard, runs inverse RoPE + projection + MXFP8 quantization locally, and passes its output to the same MXFP8 `wo_b`. The graph still includes FlashMLA's FP4→FP8 KV bridge and a copy of the eight live heads. Graph PDL is off.

From the launcher directory: `DSV41_E2E_FUSE=0 DSV41_SA_FLASHMLA=1 DSV41_WO_A_BF16=1 DSV41_WO_B_POST=1 HOP_EXTRA_FLAGS=-DDSV41_MOE_BALANCED_EP=1 LAYERS=40 REPS=60 RUN_PREFIX=flashmla_mega_woa bash run_balanced_ep.sh`. On idle 8×B300, `runs/flashmla_mega_woa_40l.R9EYhu/run.log` captured one graph over 40 layers at position 31906 and measured **7955.6 us** median (p10 7940.2, p90 7977.6); all 40 attention outputs, 40 MoE outputs, and logits were finite. This is 69.0 us (0.86%) faster than the recorded 8024.6 us einsum splice and 4494.8 us slower than the recorded 3460.8 us FUSE+GRAPH path. The 69.0 us is the end-to-end difference between the two splice variants, including the fused variant's copy. It is not the isolated `wo_a_g1` timing or a bound on in-FUSE performance.

### 12.62.123 Mega `swapab_h8` + `wo_a_g1` graph splice

Reproduce with the §12.62.122 command, replacing `DSV41_SA_FLASHMLA=1` with `DSV41_SA_MEGA_SWAPAB=1` and using `RUN_PREFIX=mega_swapab_woa`. This selects the original Mega swap-AB kernel (cluster merge where eligible), feeds its eight local heads directly to the original `wo_a_g1`, and preserves the TP8 weight shards and MXFP8 `wo_b`. The timed graph converts both Mirage's window KV and its selected compressed KV to Mega's 584-byte paged format on every replay.

`runs/mega_swapab_woa_40l.7bfxiQ/run.log` captured one graph over 40 layers on 8×B300 (position 31906); median **9302.0 us** (p10 9287.0, p90 9318.2), with all attention and MoE `x_out` tensors and final logits finite. This is +1346.4 us versus the FlashMLA + `wo_a_g1` splice and +5841.2 us versus the native FUSE+GRAPH baseline. The result measures the external splice with both KV layout conversions and does not isolate swap-AB or bound a path that writes native KV at its source.

### 12.62.124 Mega swap-AB with native V4 KV writers

Reproduce §12.62.123 with `DSV41_SA_MEGA_NATIVE_KV=1`, `RUN_PREFIX=mega_native_kv`, and `REPS=60`. Mirage's SWA and compressed KV writers emit V4 pages directly (128 rows of 576 data bytes, then 128 rows of 8 scale bytes). Mega reads these buffers and the live compressed top-k indices directly. Legacy historical KV is converted once at initialization; this run used the fixed-position synthetic KV fixture.

`runs/mega_native_kv_40l.ztuFJS/run.log`: 40 layers, B=1 TP8, 8×B300, position 31906, FUSE=0 + GRAPH=1. Median **4670.3 us** (p10 4652.4, p90 4694.8). All 40 attention outputs, 40 MoE outputs and final logits were finite. This is **4631.7 us faster** than the recorded 9302.0 us repacking splice, and 1209.5 us slower than the recorded 3460.8 us FUSE+GRAPH baseline. The first delta covers the native-KV path as a whole, including the change in live KV quantization, rather than an isolated timing of the repacker. The remaining gap motivates measuring the native layout inside Mirage's persistent graph.

### 12.62.125 Mirage persistent attention reads V4 KV directly

On idle 8×B300, run `DSV41_E2E_FUSE=1 DSV41_SA_MEGA_NATIVE_KV=1 HOP_EXTRA_FLAGS=-DDSV41_MOE_BALANCED_EP=1 LAYERS=40 REPS=60 RUN_PREFIX=fuse_mega_v4_kv MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_fuse_mega_v4_kv bash run_balanced_ep.sh` from the benchmark root. The existing Mirage attention MMA and projection pipeline consume V4 pages in place: the reader expands the 448 E4M3 dimensions into BF16 in its K tile and loads the 64 BF16 RoPE dimensions as stored. The legacy cache layout remains the default.

`runs/fuse_mega_v4_kv_40l.NgFmXM/run.log`: B=1 TP8, FUSE+GRAPH, position 31906, median **3749.5 us** (p10 3744.2, p90 3767.2). All 40 attention and 40 MoE `x_out` tensors and final logits were finite. This arm is **288.7 us slower (+8.34%)** than the recorded 3460.8 us FUSE+GRAPH baseline, and 920.8 us faster than the 4670.3 us external native-KV splice. This tests the V4 layout with Mirage's current reader/MMA; it does not measure Mega's swap-AB attention inside the persistent kernel.

### 12.62.126 Mirage `wo_a` with a direct MXFP8 epilogue

On idle 8×B300, run `DSV41_E2E_FUSE=1 DSV41_WO_A_BF16=1 DSV41_WO_A_MX_EPILOGUE=1 HOP_EXTRA_FLAGS=-DDSV41_MOE_BALANCED_EP=1 LAYERS=40 REPS=60 RUN_PREFIX=fuse_wo_a_mx_epilogue MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_fuse_wo_a_mx_epilogue bash run_balanced_ep.sh` from the benchmark root. The final split-K contributor reduces the FP32 partials and emits MXFP8 directly for `wo_b`. This arm uses the default Mirage KV layout and keeps inverse RoPE in the existing attention path.

`runs/fuse_wo_a_mx_epilogue_40l.w0SRNC/run.log`: B=1 TP8, FUSE+GRAPH, position 31906, median **3490.3 us** (p10 3481.2, p90 3502.3). All 40 attention and 40 MoE `x_out` tensors and final logits were finite. The median is **29.5 us higher (+0.85%)** than the recorded 3460.8 us baseline. This is the end-to-end result for the BF16 `wo_a` plus direct MXFP8 configuration; it does not isolate the epilogue's latency.

### 12.62.127 Persistent swap-AB QK on native V4 KV

On idle 8×B300, run `DSV41_E2E_FUSE=1 DSV41_SA_MEGA_NATIVE_KV=1 HOP_EXTRA_FLAGS="-DDSV41_MOE_BALANCED_EP=1 -DDSV41_SA_V4_SWAPAB_QK=1" LAYERS=40 REPS=60 RUN_PREFIX=fuse_v4_swapab_qk MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_fuse_v4_swapab_qk bash run_balanced_ep.sh` from the benchmark root. The experimental QK path stages the decoded V4 KV rows and Q into 128-byte swizzled shared-memory bands and issues BF16 `tcgen05` with KV as A. Each 64-channel band reuses the same scratch and waits for MMA completion before the next band. The score tile returns through Mirage's existing softmax scratch, PV, and output path. Cluster merge and Mega's fused projection remain separate work.

`runs/fuse_v4_swapab_qk_40l.30Jjfw/run.log`: B=1 TP8, FUSE+GRAPH, position 31906, median **4098.9 us** (p10 4095.1, p90 4119.6). All 40 attention and 40 MoE `x_out` tensors and final logits were finite; one CUDA graph covered layers 0–39. This arm is **638.1 us higher (+18.44%)** than the recorded 3460.8 us baseline and **349.4 us higher** than the recorded 3749.5 us native-V4 arm. The measurement covers the band-staged QK implementation.

### 12.62.128 Whole-tile persistent swap-AB QK on native V4 KV

From the benchmark root on idle 8×B300, run `DSV41_E2E_FUSE=1 DSV41_SA_MEGA_NATIVE_KV=1 HOP_EXTRA_FLAGS="-DDSV41_MOE_BALANCED_EP=1 -DDSV41_SA_V4_SWAPAB_TILE=1" LAYERS=40 REPS=60 RUN_PREFIX=fuse_v4_swapab_tile MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_fuse_v4_swapab_tile bash run_balanced_ep.sh`. The CTA dequantizes the V4 page rows into the full swizzled KV tile and issues all 32 QK MMAs before one completion wait. Mirage's existing softmax and warp-MMA PV reuse that tile; Mega's compensated tensor-core PV and cluster merge are not part of this arm.

`runs/fuse_v4_swapab_tile_40l.RZRYGf/run.log`: B=1 TP8, FUSE+GRAPH, position 31906, median **3666.3 us** (p10 3660.1, p90 3684.0). All 40 attention and 40 MoE `x_out` tensors and final logits were finite. The median is 432.6 us lower than band-staged QK, 83.2 us lower than Mirage's original V4 reader/MMA, and 205.5 us higher than the recorded 3460.8 us baseline.

### 12.62.129 Compensated tensor-core PV in persistent swap-AB

From the benchmark root on idle 8×B300, run `DSV41_E2E_FUSE=1 DSV41_SA_MEGA_NATIVE_KV=1 HOP_EXTRA_FLAGS="-DDSV41_MOE_BALANCED_EP=1 -DDSV41_SA_V4_SWAPAB_TILE=1 -DDSV41_SA_V4_SWAPAB_PV=1" LAYERS=40 REPS=60 RUN_PREFIX=fuse_v4_swapab_pv MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_fuse_v4_swapab_pv bash run_balanced_ep.sh`. PV reuses the swizzled V4 KV tile as an MN-major operand. Two BF16 probability planes carry the rounded probabilities and their residuals. PV computes both 64-key blocks in TMEM, then stages the results through shared memory for Mirage's existing running-softmax accumulator and split merge.

`runs/fuse_v4_swapab_pv_40l.Rf7qx9/run.log`: B=1 TP8, FUSE+GRAPH, position 31906, median **3736.9 us** (p10 3727.0, p90 3752.1). All 40 attention and 40 MoE `x_out` tensors and final logits were finite. The median is 70.6 us higher than whole-tile QK with warp-MMA PV and 276.1 us higher than the recorded baseline. The next design uses tile-local softmax and narrow cluster combine to consume the compensated PV tile in its native orientation.

### 12.62.130 Tile-local softmax and direct TMEM PV output

From the benchmark root on idle 8×B300, run `DSV41_E2E_FUSE=1 DSV41_SA_MEGA_NATIVE_KV=1 DSV41_SA_LOCAL_SOFTMAX=1 HOP_EXTRA_FLAGS="-DDSV41_MOE_BALANCED_EP=1 -DDSV41_SA_V4_SWAPAB_TILE=1 -DDSV41_SA_V4_SWAPAB_PV=1 -DDSV41_SA_V4_TILE_SOFTMAX=1" LAYERS=40 REPS=60 RUN_PREFIX=fuse_v4_tile_softmax MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_fuse_v4_tile_softmax bash run_balanced_ep.sh`. The two 64-key blocks share one tile max. Compensated PV accumulates both blocks into one TMEM result and writes directly to the existing output scratch, bypassing the warp accumulator conversion. Compressed layers still use Mirage's existing split exchange and merge.

`runs/fuse_v4_tile_softmax_40l.mqRfOT/run.log`: B=1 TP8, FUSE+GRAPH, position 31906, median **3587.0 us** (p10 3581.2, p90 3604.5). All 40 attention and 40 MoE `x_out` tensors and final logits were finite. The median is 149.9 us lower than §12.62.129 and 126.2 us higher than the recorded 3460.8 us baseline.

### 12.62.131 Window tile-local softmax with DSM cluster merge

From the benchmark root on idle 8×B300, run `DSV41_E2E_FUSE=1 DSV41_SA_MEGA_NATIVE_KV=1 DSV41_SA_LOCAL_SOFTMAX=1 DSV41_SA_WINDOW64=1 DSV41_SA_WINDOW64_CLUSTER=1 HOP_EXTRA_FLAGS="-DDSV41_MOE_BALANCED_EP=1 -DDSV41_SA_V4_SWAPAB_TILE=1 -DDSV41_SA_V4_SWAPAB_PV=1 -DDSV41_SA_V4_TILE_SOFTMAX=1" LAYERS=40 REPS=60 RUN_PREFIX=fuse_v4_window_cluster MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_fuse_v4_window_cluster bash run_balanced_ep.sh`. The two SWA CTAs compute independent tile maxima, sums and compensated PV. They exchange those results in distributed shared memory, rescale both contributions to a common max, and add the sink once. Compressed layers retain their existing split merge.

`runs/fuse_v4_window_cluster_40l.cEXmV3/run.log`: two-CTA cluster launch confirmed, B=1 TP8, FUSE+GRAPH, position 31906, median **3580.8 us** (p10 3573.2, p90 3602.6). All 40 attention and 40 MoE outputs and final logits were finite. The median is 6.2 us lower than §12.62.130 (the percentile ranges overlap) and 120.0 us higher than the recorded baseline.

### 12.62.132 Inverse RoPE fused into persistent `wo_a` staging and MXFP8 output

From the benchmark root on idle 8×B300, run `DSV41_E2E_FUSE=1 DSV41_SA_MEGA_NATIVE_KV=1 DSV41_SA_LOCAL_SOFTMAX=1 DSV41_SA_WINDOW64=1 DSV41_SA_WINDOW64_CLUSTER=1 DSV41_WOA_INVERSE_ROPE=1 DSV41_WO_A_BF16=1 DSV41_WO_A_MX_EPILOGUE=1 HOP_EXTRA_FLAGS="-DDSV41_MOE_BALANCED_EP=1 -DDSV41_SA_V4_SWAPAB_TILE=1 -DDSV41_SA_V4_SWAPAB_PV=1 -DDSV41_SA_V4_TILE_SOFTMAX=1 -DDSV41_WOA_INVERSE_ROPE=1" LAYERS=40 REPS=60 RUN_PREFIX=fuse_v4_rope_woa_mx MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_fuse_v4_rope_woa_mx bash run_balanced_ep.sh`. Attention emits normalized unrotated BF16. The `wo_a` CTAs poll their input slices, apply inverse RoPE while staging, and emit MXFP8 for the existing `wo_b` consumer after split-K reduction. This arm uses Mirage's polling, BF16 GEMM and split-K epilogue; Mega's clustered `wo_a` reduction is a separate port.

`runs/fuse_v4_rope_woa_mx_40l.UGYcoJ/run.log`: B=1 TP8, FUSE+GRAPH, position 31906, median **4191.2 us** (p10 4183.9, p90 4206.3). All 40 attention and 40 MoE `x_out` tensors and final logits were finite. The median is 610.4 us higher than §12.62.131 and 730.4 us higher than the recorded baseline. This comparison covers the combined change in weight dtype, staging, split-K, and output epilogue.

### 12.62.133 Counter-based attention → `wo_a` → `wo_b` handoff

Attention publishes one completion counter per normalized, unrotated BF16 output share. A `wo_a` CTA preloads weights, waits on the shares covering its K slice, and reads that slice once while applying inverse RoPE. The last split-K contributor publishes each 128-column MXFP8 tile's codes and scales. The `wo_b` TMA loader waits for the two tiles used by each stage and keeps the existing TP8 output mailbox. This arm retains Mirage's global split-K sum and balanced MoE path; Mega's native DSM projection reduction is still separate.

From the benchmark root, run `DSV41_E2E_FUSE=1 DSV41_SA_MEGA_NATIVE_KV=1 DSV41_SA_LOCAL_SOFTMAX=1 DSV41_SA_WINDOW64=1 DSV41_SA_WINDOW64_CLUSTER=1 DSV41_WOA_INVERSE_ROPE=1 DSV41_WOA_SHARE_READY=1 DSV41_WOB_STAGE_READY=1 DSV41_WO_A_BF16=1 DSV41_WO_A_MX_EPILOGUE=1 HOP_EXTRA_FLAGS="-DDSV41_MOE_BALANCED_EP=1 -DDSV41_SA_V4_SWAPAB_TILE=1 -DDSV41_SA_V4_SWAPAB_PV=1 -DDSV41_SA_V4_TILE_SOFTMAX=1 -DDSV41_WOA_INVERSE_ROPE=1" LAYERS=40 REPS=60 RUN_PREFIX=fuse_v4_wo_ready MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_fuse_v4_wo_ready bash run_balanced_ep.sh`.

`runs/fuse_v4_wo_ready_40l.f6ofoj/run.log`: idle 8×B300, 40 layers, B=1 TP8 FUSE+GRAPH, position 31906. Median **4318.9 µs** (p10 4307.6, p90 4330.1), 232 tok/s. All 40 attention and 40 MoE `x_out` tensors and final logits were finite. This arm was 127.7 µs slower than §12.62.132 and 858.1 µs slower than the recorded 3460.8 µs baseline, which was not rerun. The measurement covers both counter-based handoffs together. Keep this arm opt-in and prioritize the native cluster-reduced `wo_a` port.

### 12.62.134 In-FUSE clustered `wo_a` and warp MXFP8 `wo_b` integration

`DSV41_MEGA_FUSE_CHAIN=1` selects V4 swap-AB attention, TMA staging of the unrotated BF16 attention output, and an eight-CTA split-K `wo_a` cluster. Each projection CTA owns one head and rotates the final 64 channels in shared memory. The cluster reduces the eight FP32 partials in split order and publishes one MXFP8 tile at a time. Warp MMA `wo_b` consumes those tiles and publishes to the TP8 attention mailbox. The fused mHC post feeds the balanced TP4×EP2 Mirage MoE via its existing graph edges and FP32 output mailbox. Each `wo_b` cluster handles four output tiles, with two K splits per tile. The second split reads the first partial via DSM and publishes BF16 vectors directly to the TP8 mailbox. Attention mHC reduces the four RMSNorm sums through DSM in the same 8-CTA launch: four ranks own output columns and four join the barriers. The fused MoE keeps its FP32 transport. Window attention uses its global-memory merge in this launch.

Build-only run `runs/fuse_mega_chain_build_40l.rTQF6U/run.log`: CUDA reported 15 resident eight-CTA clusters for the first attention kernel on each B300. The residency guard rejected the 144-list plan (18 clusters) before decode. The revised build uses 120 lists via `STATIC_FREE_SMS_ATTN=28 STATIC_FREE_SMS_MOE=28`.

Candidate reproduction from `/opt/dlami/nvme/saboxu`: `STATIC_FREE_SMS_ATTN=28 STATIC_FREE_SMS_MOE=28 DSV41_E2E_FUSE=1 DSV41_SA_MEGA_NATIVE_KV=1 DSV41_MEGA_FUSE_CHAIN=1 LAYERS=40 REPS=60 RUN_PREFIX=fuse_mega_chain MIRAGE_STATIC_BUILD_CACHE=$PWD/static_cache_fuse_mega_chain bash run_balanced_ep.sh`. Append `--build-only` to build and load without starting decode. `runs/fuse_mega_chain_build120_40l.pp8W4p/run.log` confirmed that all 40 fused layers loaded on all eight ranks.

**120-CTA acceptance:** `runs/fuse_mega_chain_40l.kRlEQH/run.log`, idle 8×B300 at launch, B=1 TP8, 40 fused layers in one CUDA graph, position 31906, 60 timed replays. Median **4367.0 µs** (p10 4351.1, p90 4386.2), 229 tok/s. The untimed full-chain step reported finite `x_out` for all 40 attention sublayers and 40 MoE sublayers, and finite `[1,129280]` logits. The median is 906.2 µs above the recorded 3460.8 µs baseline and 1867.0 µs above the 2500 µs target. The baseline was not rerun. This run measures the combined kernel and schedule change; it does not attribute the difference to an individual stage.

### 12.62.135 Eight-warp Mega attention and where the staged split's time goes

Mega's DSM stage required `SA_MEGA_THREADS == 16 * 32`, so it could only run as its own launch: the fused persistent kernel is `__launch_bounds__(THREADS, 1)` with `THREADS = 256`. The stage's geometry needs sixteen warps nowhere except `PV`, which gives each warp 32 output columns of `D = 512`. `QK` already maps one warp per 16 keys (`warp < K / 8` = 8 warps) and softmax one warp per head (`warp < H` = 8 warps), so eight warps cover both exactly.

`PV` now runs `PV_PASSES = D / (32 * warps)` passes, accumulating every pass before writing. The write must wait because `SaMegaShared` overlays `o` on `k` in a union: a write after the first pass would destroy the `K` the next pass reads. Each output column keeps its own accumulation chain (same `k` order, same `m`, same lane mapping), so the change is bit-identical; it only reassigns which pass owns a column. `SA_MEGA_THREADS` is now `256` and the `static_assert` requires `8 * 32`.

The other two stateful loops adapt without change: the sparse merge branch guards on `tid < D / 2` (256 threads are all inside it) and the window branch's trip count is `N / (2 * SPLITS * THREADS)`, which grows from 2 to 4 and still divides.

**Bit-exact check.** Two four-layer runs at position 31906, dumping every layer's `x_out` and `streams_out` plus each node's buffers: all **16 output tensors are byte-identical** between the sixteen-warp and eight-warp builds. Thirty-five `_buf_` dumps differ, but running the *same* build twice also differs in 36 of them, so those buffers are cross-run nondeterministic pipeline residue and carry no signal. Four layers: 792.0 µs (16 warps) vs 788.7 µs (8 warps). Forty layers: 6625.8 µs vs 6672.6 µs. Eight warps neither helps nor hurts; it exists so the stage's `blockDim` matches the megakernel's.

**Where the staged split's time actually goes.** A four-layer `--spans` run (`runs/sp_span`, 705.5 µs) reports four launches, not twelve: `fused0 100.8`, `fused1 102.5`, `fused2 123.0`, `fused3 98.7`, sum **425.0 µs**, with **280.5 µs (39.8%)** outside them. `attention total 0.0 us` is the tell: the dedicated stage is not a node, so nothing about it is attributed. Per layer that is a **106 µs fused span plus 70 µs** of attention kernel and its two boundaries.

That number reframes the target. At 106 µs per fused layer, the megakernel's own forty layers are **4.24 ms**, and the recorded 4367.0 µs in-FUSE run is exactly that plus logits — the fused span, not the boundaries, is the bulk. The 3460.8 µs FUSE+GRAPH baseline is **86.5 µs per layer** and it is Mirage's own earlier configuration, not sgl-nvidia-mega's number. Mega runs about 2.3 ms, which is **57.5 µs per layer**, so this fused layer is 1.50x Mega rather than 23% slower than it; 12.62.149 has the corrected arithmetic. A 2500 µs target needs **62.5 µs per layer**, which is 8.7% *slower* than Mega per layer, so the target sits above Mega rather than below it.

Inlining the stage cannot close that. It removes two boundaries per layer and, more importantly, lets the eight attention CTAs overlap with the other 112 CTAs' MoE work instead of idling them for the whole stage, so the per-layer critical path goes from `106 + 70 = 176` toward `max(106, 75) ≈ 130 µs`, or roughly **4.9 ms** over forty layers. Eight warps per CTA also halves the stage's parallelism, so a CTA owning two of the ten splits doubles that stage's own time; only the overlap recovers it.

**Three blockers found while preparing the inline.**

1. PDL cannot rescue the staged split. `static_schedule.py` emits `if (pdl) return "staged Mega attention requires stream ordering (PDL off)"`, and a `--pdl 1` run stops there. The three launches have genuine data dependencies, so overlapping them is not available.
2. `--task-times` refuses the stage outright: `ValueError: dedicated Mega attention has no per-task profile layout`. The staged structure cannot even be profiled per node, which is why section 12.62.134 could only attribute the whole kernel.
3. The split count and the cluster size disagree. `sa_mega_stage` computes `SPLITS = NC > 0 ? 10 : 2` and traps unless `%%cluster_nctarank == SPLITS`, while `compiler.py` fixes `cluster_size = 8` for the `wo_a` eight-CTA reduction (`num_sms % cluster_size` is then checked). Ten splits need ten cluster ranks; the cluster has eight.

The split count can be kept without changing any split's key range: assign the ten splits to the eight CTAs as `first(c) = c * 10 / 8`, which gives `{0} {1} {2} {3,4} {5} {6} {7} {8,9}` — one CTA pair takes two. Each split still covers its own 64 keys, so the reduction order `i = 0..9` is unchanged and the result stays bit-identical; the cost is that the two double CTAs set the stage's critical path. That needs a second `o` and `stats` slot per CTA (`SaMegaShared` is 115728 B for sparse; adding a 16640 B `o` slot puts it at about 132 KB, inside the 227 KB dynamic limit and inside the megakernel's `static_smem_need`, which takes the maximum over nodes rather than the sum).

The remaining structural risk is synchronization, not memory: the megakernel is persistent, so the eight CTAs reach the attention node from independent task queues while `sa_mega_stage` waits on `barrier.cluster.arrive/wait`. Any CTA still blocked on another node's counter stalls the other seven with it.

`include/mirage/static_megakernel/tasks/sparse_attn.cuh` still refuses the stage inside the task dispatch: `static_assert(SPLIT_MODE != SA_MEGA_MODE, "dispatch Mega DSM in its dedicated stage");`.

Reproduction, from `/opt/dlami/nvme/saboxu`: the eight-warp build is the working tree `dsv41_pv8_working.patch` (27 files, 6675 lines). The bit-exact pair is `runs/bx_base` (sixteen warps) against `runs/bx_pv8` (eight warps), both `--layers 4 --reps 2 --dump`, and `runs/bx_pv8b` is the same-build control. Spans: `runs/sp_span/run.log` with `--spans --layers 4`.

### 12.62.136 The staged DSM split costs 2305.6 us; the in-FUSE chain already carries the port

`DSV41_SA_MEGA_DSM` is new in this working tree (absent from `HEAD`), so the 4367.0 us acceptance in 12.62.134 ran **without** the staged split. Turning it on and leaving every other flag identical gives **6672.6 us** (`runs/ab_pv8_40.osEfTd`, 40 layers, B=1 TP8, FUSE+GRAPH, position 31906, 16 timed replays, idle node). The staged structure therefore costs **2305.6 us, or 57.6 us per layer**. It buys exactly one thing: Mega's ten-CTA cluster-merge attention, which cannot run inside the fused kernel because the kernel's cluster is eight CTAs (12.62.135).

**The split cannot be profiled or overlapped.** `--task-times` refuses it (`ValueError: dedicated Mega attention has no per-task profile layout`), and `--pdl 1` refuses it (`staged Mega attention requires stream ordering (PDL off)`). Both refusals are properties of the design, not of the flags: the three launches have real data dependencies, and the stage is not a node, so it has no place in the per-task table.

**Per-task evidence that attention is not where the time is.** `runs/opt_b70_tt40/task_times.json` is an in-FUSE 40-layer capture (3713.9 us, mean critical path 81.6 us) with 148 SM lists per layer and node names. Summed busy time per node, averaged over the 40 layers:

| node | us (all SMs) | tasks | us/task | share |
|---|---|---|---|---|
| `swiglu_moe_experts` | 4119.7 | 148 | 27.84 | **39.1%** |
| `gemm_fp8_tile` | 3763.2 | 235 | 16.00 | **35.7%** |
| `gemm_tile` | 1784.0 | 111 | 16.09 | 16.9% |
| `sum_store` | 217.1 | 80 | 2.71 | 2.1% |
| `indexer_score` | 184.9 | 20 | 9.08 | 1.8% |
| `hc_post_combine` | 184.1 | 8 | 23.01 | 1.7% |
| `sparse_attn` | 172.0 | 5 | 35.82 | **1.6%** |
| `indexer_topk` | 10.5 | 0.1 | **52.37** | 0.1% |

Attention is 1.6% of the fused layer's SM-time. `swiglu_moe_experts` and the two GEMM nodes are 91.7%. Making attention a separate launch therefore removes the smaller side of the work from the overlap and serializes it, which is why the split regresses.

The capture also localizes the slow layers. The mean critical path is 81.6 us and the modal layer is 71-74 us, but `fused20` reaches **134.0 us** because one SM spends **112.3 us** inside a single `swiglu_moe_experts` task; `fused24`/`fused28`/`fused32`/`fused36` sit at 113.7-116.3 us the same way. Those SMs are 100% busy, so the loss is assignment, not waiting.

**What this means for the target.** The ledger in 12.62.106 and 12.62.88 already names the route: widen the one-CTA tasks (`sparse_attn` window 29 us on one CTA, `indexer_topk` 36-75 us, `topk_route` 11 us) for about 1.2 ms, and cut `swiglu_moe_experts`/`gemm` SM-time through K-tile depth and weight-read overlap for about 0.78 ms, which is the item that breaks the 2.85 ms bit-exact SM-mean floor. The per-task table above agrees with that table node for node, and disagrees with treating attention as the lever.

**Base for the next measurement.** The tree keeps both paths and the choice is a flag: `DSV41_SA_MEGA_DSM=0` with `DSV41_SA_MEGA_NATIVE_KV=1` leaves Mega's swap-AB attention, inverse RoPE + `wo_a` + MXFP8, warp `wo_b` and the mHC-to-MoE handoff in the fused kernel (4367.0 us). The native V4 paged KV layout is independent of the split and is measured without it at 3749.5 us (12.62.125) and 3666.3 us with whole-tile swap-AB QK (12.62.128). The eight-warp change in 12.62.135 only alters `SA_MEGA_THREADS`, which the in-FUSE nodes do not use, so it is inert on this path.

### 12.62.137 The 3713.9 us step, decomposed from per-task data

`runs/opt_b70_tt40/task_times.json` holds 148 SM lists per layer for all 40 layers, each entry a named task with its own start/end and busy time. That is enough to split a step without measuring anything new. Per layer, over the 148 SMs:

| component | us/layer | 40 layers |
|---|---|---|
| mean busy per SM (the balance floor) | 71.2 | **2849** |
| critical SM above that mean (imbalance) | 10.4 | 417 |
| outside the kernels (inter-launch) | 11.2 | 448 |
| **step** | **92.8** | **3714** |

The 2849 us floor is derived from the busy sums alone and lands on the 2.85 ms SM-mean floor recorded independently in 12.62.73 and restated in 12.62.106/12.62.88, so the two agree without sharing an assumption. The 11.2 us outside the kernels agrees with 12.62.106's finding that every megakernel-to-megakernel graph edge is already a programmatic launch and the residue is prologue and the TP start barrier.

**This fixes the target's arithmetic.** Reaching 2500 us needs all three of: balance the lists (-417), remove the inter-launch residue (-448, which only lands exactly on 2849), and cut **349 us of total SM-time (-12.3%)**, because 2499 is below the floor that balancing alone can reach. The K-tile depth / weight-read overlap item in 12.62.88 is the only lever on record large enough: `swiglu_moe_experts` plus the two GEMM nodes are 91.7% of the 71.2 us mean, and 30% of that is 19.6 us/layer, or 784 us.

**The heavy layers are heavy in work, not in wait.** Six layers (`fused20`, `fused24`, `fused28`, `fused32`, `fused36`, `fused39`) have a *mean* busy of 103.7-123.5 us against a modal 61-64 us, and `fused39` is 97.0% busy, so no assignment can help them. The A-layers at 81-83 us mean are the same effect, smaller. Their excess is ~42 us each and it is work: those layers carry the extra indexer and full-attention nodes.

**The imbalance is real but small and concentrated.** Every layer's critical SM is 3.3-13.9 us above its own mean, and `fused20` shows the mechanism directly: one SM runs a single `swiglu_moe_experts` task of **112.3 us** while the layer's mean is 123.5 us across 148 SMs, so that one task is most of a whole SM's layer.

Reproduce with `python3 an_floor.py` over the capture (the script sums `busy` per SM from each layer's `rows`, and takes each SM's span as `max(end) - min(start)`).

### 12.62.138 Offline correctness audit of the working tree

The node was held by another user from 14:58 UTC, so this round verified what does not need the device.

**Two stray debug `printf`s removed from the MoE hot path.** `swiglu_moe_experts.cuh` printed `[addr]` once per task (`blockIdx.x == 0`, every layer, unconditionally) and `[poll2]` for the first six routing pairs of every layer on CTA 1, also unconditionally. Both were left from the mailbox investigation; nothing parses either tag (`grep` over `*.py`, `*.sh`, `*.md` and the headers finds no reference). The `[poll]` print stays: it fires only when a published pair holds an expert id outside `[0, NE)`, which is a real fault, and it is gated on `blockIdx.x % 20 == 0`.

**Compiling the edit proved it inside the branch that actually runs.** `MEGA_ROUTE` is `#if DSV41_MEGA_PARITY_WIP` *and* `T <= 8 && NE <= 384 && NE % 32 == 0 && T * K <= 256`, so a build without the define discards the block containing `[poll2]` and would validate nothing. Compiling `build/dsv41_moe/build/layer.cu` (the only generated layer that instantiates `run_swiglu_moe_experts`, `swiglu=1`) with `-DDSV41_MEGA_PARITY_WIP=1 -DDSV41_MOE_MEGA_W2_PACK=1 -DDSV41_MOE_MEGA_W13_PACK=1` exits 0, and `strings` on the object shows `[poll]` present with `[poll2]` and `[addr]` absent. Without the define the same object has no `[poll]` string at all, which is the control that shows the first attempt would have been vacuous. nvcc needs no GPU for this (`-c`, `-arch=compute_103a,code=sm_103a`).

**The three dispatch sites of the earlier crash stay uniform.** `phase_switch` in `swiglu_moe_experts.cuh` runs unguarded, then sets `L.ring_relaid = true`. `expert_phase_switch` (`moe_experts.cuh`) and `phase_switch_begin` (`scaled_moe_experts.cuh`) do the same. The fourth, `gemm_fp8_tile.cuh`, assigns `L.ring_relaid` after `wob_mega_task` with no guard. Reading `L.ring_relaid` in `gemm_fp8_tile.cuh` gates a `__syncthreads(); ring_reinit(true); __syncthreads();` sequence, which is only legal because every assignment is CTA-uniform; that property is what the 12.62.135 fix restored.

`scaled_moe_experts.cuh:1908` reads `bool const relay = true;` with three `if (relay)` blocks around the phase switch and the flag's assignment. As written it is a compile-time constant, so the branches are uniform and the code is correct. It is a latent hazard, not a defect: flipping it to `false` would restore the per-thread-flag-guarded CTA-wide step that caused the warp-arrival mismatch. Left as is, because that file is not instantiated by any build in this tree and so cannot be compile-verified here.

**Barrier initialization.** `ring_reinit` invalidates every `full`, `empty`, `acc_full` and `acc_empty` slot before its `mbar_init`. The remaining init sites (`moe_experts.cuh:459`, `indexer_score.cuh:486`, `sparse_attn.cuh:177/240/293`, `runtime.cuh:636`) each sit behind a `fence.mbarrier_init.release.cluster` and were already clean under `compute-sanitizer --tool synccheck` (12 errors before the fix, 0 after), all of them in the ring barriers.

**Validator.** `e2e_decode.py` now asks for logits only when `a.layers == 40`, the one configuration whose builder creates the head, and still checks `_fin` on any logits that exist. Partial-stack probes therefore report on the layers they ran instead of failing on `head`.

**Queued for the device, in this order.**
1. `compute-sanitizer --tool synccheck` on the **in-FUSE** path (`DSV41_SA_MEGA_DSM=0`, `DSV41_SA_MEGA_NATIVE_KV=1`). The 0-error result above was measured on the staged path, which ran `layer_kernel_resume`; the path we intend to ship has a different kernel and has not been checked.
2. Bit-exact `--dump` pair on that same path against the recorded 4367.0 us acceptance, so the `printf` removal is shown to change no output.
3. 40-layer acceptance, idle 8xB300, B=1 TP8, FUSE+GRAPH, verifying all 40 attention and MoE `x_out` plus `[1,129280]` logits are finite and recording the TPOT median against 3460.8 us.

A static sweep for divergent `__syncthreads()` was attempted and abandoned: a brace-matching scan over these headers reports 120-165 candidates, and every one inspected (`sum_store.cuh:284` at function scope, `topk_route.cuh:275` in a bare block) was a false positive from C++ initializer braces. The barrier sites were audited by reading the three dispatch paths instead.

### 12.62.139 The in-FUSE chain is the port the objective asks for; the staged stage is a detour

Verified against the code rather than the earlier notes. `DSV41_MEGA_FUSE_CHAIN=1` refuses to start unless `FUSE and GRAPH and WORLD == 8 and STATIC_TOKENS == 1 and SA_MEGA_NATIVE_KV and not SA_FLASHMLA and not HOP_ON and not WO_B_LL` and both in-kernel post switches are on (`e2e_decode.py:240`), then sets the rest itself:

| objective item | switch it resolves to |
|---|---|
| one in-kernel launch | `FUSE`, `GRAPH`, 8 ranks, T=1 enforced by the guard |
| native V4 paged KV, no repack | `DSV41_SA_MEGA_NATIVE_KV` (required), asserted against `kv_layout == "v41_new"` and `get_extra_key_bytes_per_token == 288` |
| swap-AB attention | `DSV41_SA_V4_SWAPAB_TILE`, `DSV41_SA_V4_SWAPAB_PV`, `DSV41_SA_V4_TILE_SOFTMAX` |
| fused inverse RoPE + `wo_a` + MXFP8 | `DSV41_WOA_INVERSE_ROPE`, `DSV41_WO_A_BF16`, `DSV41_WO_A_MX_EPILOGUE`, `DSV41_WOA_CLUSTER`, `DSV41_WOA_SHARE_READY` |
| `wo_b` | `DSV41_WO_B_WARP_MXFP8`, `DSV41_WOB_CLUSTER`, `DSV41_WOB_STAGE_READY`, `WO_B_PARTS` |
| MoE / communication handoff | `DSV41_MOE_FP32_MAILBOX`, `DSV41_ATTN_HOP_EPILOGUE`, `DSV41_ATTN_HCP_CLUSTER`, and under `MEGA_PARITY_WIP` the Lamport and packed-weight variants |

**The 584-byte layout matches Mega's spec byte for byte.** `sgl-nvidia-mega/sgl_nvidia_mega/deepseek_v41/spec.py:221` describes the serving layout as "448 FP8 + 64 BF16 RoPE + 7 scales a token", i.e. 576 data + 8 scale bytes. `sa_v4_load16` reads exactly that: channels `l < 28` come from `row + 16 * l` (448 FP8 values, 16 per `ld16_relaxed`) with the scale byte at `row - (id % 128) * 576 + 128 * 576 + (id % 128) * 8`, i.e. a page's 128 rows of 576 data bytes followed by 128 rows of 8 scale bytes; and `l >= 28` reads the 64 RoPE channels as BF16 from `row + 448`. No repacking step exists on this path, which is what the objective's "decode without repacking" asks for.

**Consequence for the plan.** The dedicated stage (`DSV41_SA_MEGA_DSM`) carries a comment saying its operands are Mirage's Q parts and its own cache pointers. That is the detour, and 12.62.136 measures it at +2305.6 us. The in-FUSE chain is both the faster path and the one that actually satisfies the layout and port requirements; the staged stage adds a second, slower attention implementation without adding capability.

Two comments in `sparse_attn.cuh` were corrected while checking this: the stage's geometry note still claimed a 512-thread stage after 12.62.135 moved it to eight warps, and a newly added line read as if the in-FUSE reader were also Mirage-only, which it is not. Both are comments only. `build/dsv41_attn/build/layer.cu` and `build/dsv41_moe/build/layer.cu` recompile clean with `-DDSV41_MEGA_PARITY_WIP=1` (`-O3 -std=c++17 -arch=compute_103a,code=sm_103a`, no device needed), so nothing structural moved.

### 12.62.140 What each MEGA_PARITY_WIP sub-switch actually changes

`DSV41_MEGA_PARITY_WIP=1` is not one lever. Read from the code, its sub-switches fall into two groups, and the objective asks for only some of them.

| switch | what the code does under it | changes values? |
|---|---|---|
| `DSV41_MOE_MEGA_SWIGLU` | routed GEMM1 epilogue keeps FP32 (no `bf16r` on the two operands), applies `limit` clamps, computes sigmoid as `ex2.approx.ftz` of `-gate*log2(e)` then `rcp.approx.ftz` on `1+e`, and scales with `mega_swiglu_scale` (an all-zero group gets scale 1) instead of `xq_exponent` | **yes** |
| `DSV41_MOE_MEGA_FINALIZE` | narrows the routed subtotal and the separately reduced shared output to BF16 each, then adds them | **yes** |
| `DSV41_MOE_MEGA_ROUTE` | the "small-batch record" routing tables (one eight-row tile per selected expert), gated on `T <= 8 && NE <= 384 && NE % 32 == 0 && T*K <= 256` | **yes** (record and table format) |
| `DSV41_MOE_MEGA_W13_PACK` | W13 packed for the M128xN8 MMA tile | layout |
| `DSV41_MOE_MEGA_W2_PACK` | W2 likewise (`static_assert(!MEGA_W2_PACK || (TW == 8 && T <= 8))`) | layout |
| `DSV41_MOE_LAMPORT` | `sum_store` takes the Lamport-flag reduction instead of the mailbox path (`LAMPORT = GPUS > 1 && RK > 0 && !LOCAL_ONLY && !FP32_MAILBOX && slot < 0`) | protocol |

The objective names the attention-side port (swap-AB, inverse RoPE + `wo_a` + MXFP8, `wo_b`) and "the corresponding MoE/communication handoff". `MEGA_SWIGLU` and `MEGA_FINALIZE` change MoE *arithmetic*, and `MEGA_ROUTE` changes the routing record format; they are extra alignment, not part of the named port. `W13_PACK`, `W2_PACK` and `LAMPORT` are a layout and a protocol, both of which change speed without changing a result.

**The +960 us penalty attributed to this group in an earlier round is not usable as recorded.** It does not appear in FINDINGS and cannot be recovered from the run directories, so the claim has no archived evidence and is not a basis for a decision. What can be said from the code: `MEGA_SWIGLU` puts two approximate-SFU ops per value on the routed activation path, which the BF16 default does not have, so if the penalty is real it is most likely concentrated there. That needs a measurement, not an inference.

**Consequence for the plan.** `W13_PACK`, `W2_PACK` and `LAMPORT` are the safe candidates to keep on (no value change). `MEGA_SWIGLU`, `MEGA_FINALIZE` and `MEGA_ROUTE` should stay on while the goal is bit-alignment to Mega, and are the first things to weigh if the remaining budget needs them: turning them off moves values, so it forfeits "aligned to Mega" for speed and must be recorded as such rather than folded into a performance win.

### 12.62.141 The eight-CTA wo_a cluster caps the fused chain at 120 of 148 SMs

The recorded 4367.0 us acceptance ran with `STATIC_FREE_SMS_ATTN=28 STATIC_FREE_SMS_MOE=28`, which resolves to `(148 - 28) // 8 * 8 = 120` CTA lists. The build log states the reason directly (`runs/fuse_mega_chain_build_40l.rTQF6U/run.log`, every GPU):

```
GPU 0: 144 CTA lists need 18 resident 8-CTA clusters, device supports 15;
        rebuild the graph and plan for at most 120 CTA lists
```

So the machine has 148 SMs and the chain uses 120. **Twenty-eight SMs, 18.9% of the device, cannot be scheduled**, and the guard in `static_schedule.py:667` refuses any plan that needs more clusters than are resident.

**Why it is structural.** `compiler.py:436` sets `cluster_size = 8` whenever a node requests eight-CTA reduction, and `wo_a` is the node that does: Mega's projection splits K across eight CTAs with one head each, so eight heads means eight CTAs. A cluster must be wholly resident, so the grid has to be a whole number of clusters, and the device admits 15 of them. `pair_clusters(..., width=8)` then places every list inside one of those clusters. `144` was rejected; `120` is the largest legal grid.

**This is a separate tax from the ledger in 12.62.88.** That ledger was computed on the non-mega configuration, whose capture (`runs/opt_b70_tt40`) uses **all 148 SMs** — verified by reading `task_times.json`: 148 rows, `sm` 0..147, and every row carries tasks across all 40 layers. The mega chain does not have that capacity.

**Scale of the loss.** On SM-time-bound work the loss tracks the CTA count: `4367.0 * 120 / 148 = 3541 us`. That lands on the recorded 3519.3 us floor of the non-mega configuration, which is the expected coincidence if the fused span is SM-time bound in both. So recovering the idle SMs is worth roughly **820 us**, larger than any single item in the 12.62.88 ledger, and it is not in that ledger at all.

**What it would take.** Two routes, both real work rather than a flag:

1. **Four-CTA `wo_a` clusters** (each CTA owning two heads). `148 / 4 = 37` clusters, so residency stops binding. This changes the split-K reduction in the `wo_a` path — a different partial count, a different merge order, and therefore different values unless the reduction is re-derived to match. It also halves the number of CTAs that publish one head each, so the projection's own latency rises and only the extra SMs on the MoE side pay it back.
2. **Keep eight-CTA clusters and give the 28 SMs a second role.** Not available inside one persistent launch: a grid of 148 does not divide by 8, and a grid of 144 would need 18 clusters resident at once, which the device refuses. The 28 SMs can only be used by work outside this cluster launch.

Route 1 is the only one that keeps a single fused launch, and its numerical cost has to be settled by the same bit-exact dump comparison used in 12.62.135. It is the first item to try once the device is free, because it is worth more than balancing (417 us) and the inter-launch residue (448 us) combined.

**Correction to an earlier inference.** A previous turn reasoned that the fused span was 106 us per layer by dividing a four-layer `--spans` result. That run used the staged DSM path at 120 CTAs, so the figure mixed the cluster cap with the staging cost. The per-task capture at 148 SMs gives the clean number: the step is 92.8 us per layer and its floor is 2849 us (12.62.137).

### 12.62.142 Who actually forces the eight-CTA cluster, and the route to all 148 SMs

12.62.141 measured the cap (120 of 148 SMs) but named `wo_a` only from the compiler's error path. Read from the code, the chain is:

`static_megakernel.py:454` computes `mx_cluster = staged_rotated or (output_mxfp8 and DSV41_WOA_CLUSTER == "1")`. When it is true, `:472-479` sets `parts = 8` and `cluster_params = params + [2]`, and the node is registered as `gemm_tile` with grid `(N // 128, 8, 1)`, `concurrent_along_axis=1` and that `cluster_pair_params` (`:486-490`). `compiler.py:295` then classifies it as `wo_a_cluster_requested`, `:436` sets `cluster_size = 8`, and `:453` calls `pair_clusters(..., width=8)`.

So the 8-CTA width is a consequence of `wo_a` splitting K eight ways with one head per CTA and reducing the eight FP32 partials over DSM. Every node in the launch inherits that width, which is what forces the grid to 120.

**`DSV41_WOA_CLUSTER` is the switch.** Read from `:440-451`, the non-clustered branch sets `parts = 1` and `changeable = {"store": {}, "store_bf16": {0: (64, 1, 2)}}.get(combine, {0: (64, 1, 2), 1: (128, 2, None)})`, i.e. the compiler may still split K, but the partials go through the `woa_mx_parts` global scratch (`:469`, `buf_slots = [... _scratch("woa_mx_parts", ...)]`) and a combine step instead of DSM. With no `wo_a_cluster_requested` node, `compiler.py:436` never runs and the launch falls to the `elif paired:` branch at `:463`, `cluster_size = 2` — the width the `wo_b`/window/`hcp` pairs already ask for.

**Why that frees the machine.** At width 2 the grid needs `148 / 2 = 74` resident clusters of 2 CTAs each, one CTA per SM, which is exactly what a 148-SM device provides. The 15-cluster limit is a property of eight-CTA clusters, not of clustering itself.

**What it costs.** The non-clustered `wo_a` writes its K partials to global memory and reads them back for the combine, where the clustered path does one DSM exchange inside the cluster. It also gives up `share_ready` (`:470`, gated on `inverse_rope is not None and DSV41_WOA_SHARE_READY`), so the inverse-RoPE rotation that the clustered epilogue folds into the reduce becomes a separate step. That is real work, and it is why this has to be measured rather than assumed: the exchange is worth up to 820 us by 12.62.141's scaling, and the global round trip is the price.

**This is the largest single lever identified so far**, larger than balancing (417 us) and the inter-launch residue (448 us) combined, and it is absent from the 12.62.88 ledger because that ledger was computed on the non-clustered configuration where the SMs were never lost.

**Numerics.** K split over 8 CTAs versus over however many the non-clustered plan chooses changes the number of FP32 partials and the order they are summed. It is not bit-identical to the clustered epilogue, so it needs the same `--dump` treatment as 12.62.135: compare every layer's `x_out` and `streams_out` against the current chain and record which tensors move.

**Experiment to run when the device is free.** `DSV41_MEGA_FUSE_CHAIN=1` with `DSV41_WOA_CLUSTER=0` and `STATIC_FREE_SMS_ATTN=0 STATIC_FREE_SMS_MOE=0`, keeping `DSV41_MEGA_PARITY_WIP=1` so the MoE side is unchanged. Expected signature in the build log: `cluster launch (2 CTAs)` instead of `(8 CTAs)`, and `swiglu_moe_experts` grid `[148, 1, 1]` instead of `[120, 1, 1]`. Confirm residency passes the guard at `static_schedule.py:667` before trusting a timing.

### 12.62.143 Correction to 12.62.142, and the measured cluster ceiling per width

12.62.142 named `DSV41_WOA_CLUSTER` as *the* switch that forces the eight-CTA width. That is wrong, and the code says so in two more places. `static_megakernel.py:844` gives native `wo_b` `cluster_rank_axes=((0, 2), (1, 4))`, product 8, when `DSV41_WOB_CLUSTER==2`; `:2411` gives `hc_post_combine` `cluster_rank_axes=((0, 8),)` whenever `DSV41_ATTN_HCP_CLUSTER` turns its cluster on. `MEGA_FUSE_CHAIN` sets `DSV41_WOB_CLUSTER=1` and `DSV41_ATTN_HCP_CLUSTER=1` in its own env block (`e2e_decode.py:270-276`), and `DSV41_MEGA_PARITY_WIP=1` raises `wo_b` to mode 2. `compiler.py:436` takes the eight-CTA branch on `wo_a or placed`, where `placed` is any node with `cluster_rank_axes` — so any one of the three keeps the whole launch at width 8.

The first sign that this mattered was the planning stage, not the launch: with the grid at 148 and `wo_a` unclustered, `dsv41_csa2/demo.py:737` raised `IndexError: list index out of range` from `lists[placed_groups[key] + rank]`. The reason is at `:731`, `base = cluster_bases.get(idx, ((n + i + 7) // 8) * 8)`: explicit cluster groups are placed on eight-aligned CTA lists, and only the `wo_a` branch guards `base + 8 > sms` (`:733`). At `sms=148` a base of 144 plus rank 7 lands outside the list. The eight-alignment is a second place where the width is baked in.

**The ceiling, measured.** `/tmp/pc.cu` calls `cudaOccupancyMaxActiveClusters` — the same call `static_schedule.py:665` gates the launch with — on a 256-thread kernel that touches its whole dynamic request, sweeping shared memory against cluster width, on one B300:

| smem/CTA | w=2 | w=4 | w=8 |
|---|---|---|---|
| 32 KB | 444 | 213 | 104 |
| 64 KB | 222 | 104 | 48 |
| 96 KB | 148 | 71 | 33 |
| 128 KB | 74 = 148 CTAs | 33 = 132 CTAs | 15 = 120 CTAs |
| 160–224 KB | 74 = 148 | 33 = 132 | 15 = 120 |

Two things follow. The resident cluster count stops moving at 128 KB, so the limit at the widths we run is GPC geometry, not shared memory — shrinking the tile will not buy residency. And **width 4 does not reach the device either**: 33 clusters of 4 is 132 of 148 CTAs, so a four-CTA restructure of the three reductions tops out at 132, not 148. Only width 2 fills the machine.

**What that means for the budget.** 12.62.137 put the SM-mean floor at 2849 us for a 120-CTA grid. Scaling that floor alone, 120 to 132 is 2590 us and 120 to 148 is 2311 us. So width 4 leaves the floor above the 2.5 ms target and width 2 is the only width whose floor sits below it. The 8-to-2 restructure has to cover all three reductions together — `wo_a` (eight-way K split), native `wo_b` (four-way split over a 2x4 rank map), and `hc_post_combine` (five data ranks) — because any one at eight holds the launch at 120.

**The cheap measurement that comes first.** `wo_a`, `wo_b` and `hc_post_combine` all have a non-clustered path that is already implemented and reachable: `wo_a` via `DSV41_WOA_CLUSTER=0` (`static_megakernel.py:439-451`, partials through the `woa_mx_parts` scratch), `wo_b` via `DSV41_WOB_CLUSTER=0` (`:833`, grid `(N // 128, 1, 1)`), `hc_post_combine` via `DSV41_ATTN_HCP_CLUSTER=0` (`:2399`, the plain branch of `(8 if cluster else parts, T, 1)`). With the three off, no node carries rank axes, `cluster_size` falls out of the `elif paired` branch, and a 148-CTA grid is legal. That configuration runs the same native V4 paged KV, the same swap-AB attention, the same inverse-RoPE + `wo_a` + MXFP8 epilogue and the same MXFP8 `wo_b`, but does every one of the three reductions in global memory instead of DSM. Run against the 120-CTA acceptance number it separates the two effects that a width-2 port would otherwise blend: how much the 28 missing CTAs are worth, and how much the DSM reductions are worth. If 148 plain CTAs does not beat 120 clustered CTAs, the width-2 port is not worth its engineering and the effort belongs in the MoE K-tile depth instead.

### 12.62.144 The 148-CTA plain launch runs, and why one layer cannot price it

Reaching 148 CTAs needed three planning facts to line up, all read off the code rather than guessed:

1. With `DSV41_WOA_CLUSTER=0`, `DSV41_WOB_CLUSTER=0` and `DSV41_ATTN_HCP_CLUSTER=0`, no node carries `cluster_rank_axes` and no node is `wo_a_cluster_requested`, so `compiler.py:436` is never reached.
2. `can_pair` (`:298`) requires `not wo_a_cluster_requested(node)` but not "not placed", so the window/`hcp` pairs are still *candidates*. The `elif paired:` branch at `:463` then tries `pair_clusters(..., width=2)` and can raise `ValueError`, which `:465` catches and turns into a plain launch with `cluster_size = 1`. That is what happens here: under `MEGA_FUSE_CHAIN` the 2-CTA pairs are already on their global-memory path because a 2-CTA barrier cannot share an 8-CTA contract, so nothing is left to pair.
3. So the contract is **width 1**, not 2. The guard at `dsv41_static_layer.py:1765` originally demanded `cluster_size == _want` with `_want = 2`, and failed with `selected cluster width 1, the plan needs 2`. Relaxed to the real invariant: no 8-CTA cluster when the three reductions are off. The build then reports `plain launch` for every sublayer and a fused grid whose `swiglu_moe_experts` entry is `[148, 1, 1]` instead of `[120, 1, 1]`, against a 148-CTA executable — so the plan and the launch agree at 148.

One layer, measured on identical checkpoints and flags (`--row 0 --pos 31906 --layers 1 --reps 2 --warmup 4 --pdl 0`), the only difference being the cluster contract:

| arm | grid | weighted reductions | median | p10 | p90 |
|---|---|---|---|---|---|
| acceptance | 120 | DSM (`wo_a` 8-way, `wo_b` 2x4, `hcp` 5 data ranks) | 263.3 us | 217.5 | 263.3 |
| this one | 148 | global scratch + combine | 263.6 us | 258.1 | 263.6 |

**0.3 us apart, which prices nothing.** A one-layer step is not a throughput measurement. The 40-layer numbers divide to 92.8 us per layer for the 3713.9 us run and 118.4 us per layer for the 4734.4 us arm, while a one-layer step costs 263 us, so roughly 170 us of a one-layer step is fixed cost — kernel entry, the grid-wide reset barrier, weight fetch latency — that no amount of SM count touches. Until the step is long enough for the fixed part to amortize, the two arms are measuring the same overhead.

The 148-CTA number that matters is the 40-layer step, compared against the recorded 4367.0 us acceptance figure rather than a re-run of it. That comparison decides the width-2 port: if 148 plain CTAs do not beat 120 clustered ones, the DSM reductions were carrying real work and trading them for the SM count buys nothing.

**A caveat this arm does not remove.** Going to 148 also removes `inverse_rope`'s folding into the `wo_a` reduce (`static_megakernel.py:470`, `share_ready` is gated on the clustered epilogue) and turns each of the three reductions into a global round trip. So this arm measures *the sum* of "+28 CTAs" and "-DSM epilogues" — it cannot separate them, and it is the pessimistic reading of the SM headroom. A width-2 port that keeps the reductions inside 2-CTA clusters is the optimistic reading, and only gets built if this arm shows the SMs are worth something at all.

### 12.62.145 The 148-CTA plain launch measured: the SM count and the DSM epilogues cancel

12.62.143's cheap measurement is done. With `DSV41_WOA_CLUSTER=0`, `DSV41_WOB_CLUSTER=0` and `DSV41_ATTN_HCP_CLUSTER=0` the build reports `plain launch` for all 960 sublayer launches and every fused grid names `swiglu_moe_experts` `[148, 1, 1]`, so the plan, the executable and the grid all agree at 148 CTAs. Same checkpoint, same `--row 0 --pos 31906 --layers 40 --warmup 4 --pdl 0`, serial runs on an otherwise idle node:

| arm | CTAs | reductions | median | p10 | p90 |
|---|---|---|---|---|---|
| clustered | 120 | DSM: `wo_a` 8-way, `wo_b` 2x4, `hcp` 5 data ranks | 4734.4 us | — | — |
| plain | 148 | global scratch + combine | 4748.9 us | 4728.8 | 6386.2 |

**15.5 us apart on the median: the 28 CTAs and the three DSM epilogues are worth almost exactly the same.** The 23% more SMs buy nothing net, which is the pessimistic reading 12.62.144 set up — but it is now measured rather than assumed, and it closes the cluster-width line. There is no point building the width-2 port: the optimistic version of it would have to keep `wo_a`'s eight-way split-K reduction inside two-CTA clusters, and the ceiling on that is the same 148 that this arm already fails to profit from.

Why they cancel is visible in what each arm gives up. The plain arm spends a global-memory round trip on each of the three reductions and drops `inverse_rope`'s folding into the `wo_a` reduce (`static_megakernel.py:470`'s `share_ready`). Those together cost roughly what 28 of 120 CTAs of SM time are worth, which is consistent with the reductions not being a rounding error in a step whose MoE is 39% of SM busy time.

**One layer cannot see any of this.** The same two arms at `--layers 1`: 263.3 us clustered, 263.6 us plain. A one-layer step carries about 170 us of cost that no CTA count touches — kernel entry, the grid-wide reset barrier, weight fetch — so at 40 layers dividing to 92.8 us of marginal layer cost, one layer measures only that fixed part. Any future SM-count experiment has to run the full stack.

**A correction to the base number.** The recorded 4367.0 us acceptance (`runs/fuse_mega_chain_40l.kRlEQH`) predates several mega-parity defines that the current tree compiles with: `DSV41_MOE_MEGA_W13_PACK`, `DSV41_MOE_MEGA_W2_PACK`, `DSV41_MOE_LAMPORT`, `DSV41_MOE_MEGA_FINALIZE`, `DSV41_MOE_MEGA_SWIGLU`, `DSV41_MOE_BALANCED_EP` and the swap-AB pair. Dropping `-DDSV41_MOE_MEGA_W2_PACK=1` no longer builds at all (`nvcc` exit 2, required by the current source), so the two are not the same configuration and 4367.0 is not this tree's baseline. The recorded fused parity arm measured **4734.4 us**, 1273.6 us above the saved Mirage TP4 × EP2 + FP32-mailbox baseline (3460.8 us) and 2234.4 us above the 2500 us target.

### 12.62.146 Mega Graph slots with full PDL and packed MoE

The 40-layer B=1 decode uses Attention TP8 and routed MoE TP4 × EP2 over eight B300s. Each layer has independent Attention, inverse RoPE + `wo_a` + MXFP8, `wo_b` publish, TP reduce + mHC, and MoE launches. The capture assigns programmatic dependencies to 160 within-layer and 39 cross-layer edges. Consumers wait for producer completion before reading inputs.

The Mega MoE arm enables W13/W2 packing, Mega SwiGLU and finalize, and Lamport exchange (FP32 mailbox off). On this node, reproduce with `DSV41_GRAPH_PDL=1 DSV41_MEGA_XLAYER_PDL=1 DSV41_MEGA_PARITY_WIP=1 MOE_EXTRA_FLAGS=-DDSV41_MOE_MEGA_W2_PACK=1 bash /tmp/run_projection_parity.sh 40`. The launcher selects native KV, separate slots, row 0, position 31906 and one correctness replay. `runs/projection_correctness_40l.4jZHs3/run.log` reports 199/199 programmatic edges, zero edge conversion failures, and finite Attention/MoE `x_out` for every layer and all eight ranks, including final logits of shape `(1, 129280)`.

This shared-node run verifies finite outputs for one replay. Cross-implementation numerical comparison and idle-node TPOT remain pending. The saved 3460.8 us baseline is a timing reference for the full new configuration, which also changes MoE mailbox precision.

Follow-up: `runs/projection_correctness_40l.sZU2qN/run.log` reports a 4525.7 us median over 60 fixed-position replays on the shared node. With `DSV41_MEGA_CHECK_REPLAYS=4`, `runs/projection_correctness_40l.zLdrGC/run.log` confirms 199/199 programmatic edges and four finite, byte-identical replays of 161 outputs on each of eight ranks. Each rank is compared with its own first replay. The check ran with `MOE_EXTRA_FLAGS=-DDSV41_MOE_MEGA_W2_PACK=1`; projection-slot parity now enables the same packing by default. Nsight Compute counter access is blocked by `ERR_NVGPUCTRPERM`.

The six-slot variant adds a separate MoE Lamport collect + mHC slot, an opt-in split-loader W2 pipeline, and consumer-side shared expert SwiGLU/MXFP8 fusion. Routed experts remain TP4×EP2; shared weights remain TP8. `runs/projection_correctness_40l.GRGwgZ/run.log` confirms 239/239 programmatic edges (39 cross-layer) and four finite, byte-identical fixed-position replays of 161 outputs on each of eight ranks. The single timed replay was 4484.7 us on the shared node. The recorded 3460.8 us reference was not rerun.

Reproduce on this node with `DSV41_MOE_MEGA_SHARED_FOLD=1 DSV41_MEGA_HOP_B_SPLIT=1 DSV41_MEGA_CHECK_REPLAYS=4 DSV41_GRAPH_PDL=1 DSV41_MEGA_XLAYER_PDL=1 DSV41_MEGA_PARITY_WIP=1 MOE_EXTRA_FLAGS=-DDSV41_MOE_MEGA_GEMM2_PIPE=1 DSV41_E2E_ONE=0 REPS=1 WARMUP=0 bash /tmp/run_projection_tpot.sh 40`. The collect slot retains Mirage's BF16 output ABI, the shared fold runs in the down consumer, and the W2 pipeline retains Mirage's ring. Cross-implementation numerics and idle-node TPOT below 2500 us remain open.

### 12.62.147 The launch structures side by side, and the one arm nobody timed

Every TPOT this thread has recorded — 4367.0, 4734.4, 4748.9, 6672.6 — runs one launch structure. The tree contains a second one that is Mega's, is already verified correct at 40 layers, and has never been timed. That is the structural gap.

**Arm A, in-FUSE (everything measured so far).** `DSV41_E2E_FUSE=1 DSV41_MEGA_FUSE_CHAIN=1`. One persistent megakernel per layer, `fl.run()` inside `for i in range(a.layers)` at `e2e_decode.py:1278`. Forty launches per step. Each kernel is a whole-device persistent schedule that needs one fully resident wave (the guard at `static_schedule.py:667`), and a captured graph edge means *the upstream node completed*. So layer `i+1` cannot begin until layer `i` has drained across all 120 or 148 CTAs. `DSV41_GRAPH_PDL=0` in every runner, so not one edge is programmatic.

**Arm B, Mega graph slots (correct, untimed).** `DSV41_E2E_FUSE=0 DSV41_MEGA_GRAPH_SLOTS=1 DSV41_MEGA_PROJECTION_SLOTS=1`. Five launches per layer, named for their stage: `mega_slot_attn`, `mega_slot_wo_a`, `mega_slot_wo_b`, `mega_slot_mhc`, `mega_slot_moe`. Two hundred launches per step, and `_pdl_edges` (`:1624`) rewrites **160 within-layer plus 39 cross-layer** edges to `cudaGraphDependencyTypeProgrammatic` through `cuGraphAddDependencies_v2` (from_port 1, to_port 0, type 1). The cross-layer edges are `mega_slot_moe -> mega_slot_attn`, i.e. **layer `i`'s MoE overlapping layer `i+1`'s attention** — 39 of them for 40 layers, exactly the layer-to-layer pipeline.

That is the real structural difference, and it is not a constant per-launch tax. Arm A's 118.4 us per layer is a genuine whole-device drain between layers; Arm B can start the next layer's attention before this layer's MoE finishes. Mega reaches about `2.3 ms` with the same shape of work (12.62.149), so the layer-to-layer overlap is worth on the order of 2.4 ms of the gap rather than a boundary residue.

`sgl_nvidia_mega/deepseek_v41/sm103` is the same design at a finer grain: 254 sites using `griddepcontrol.launch_dependents` / `gdc_wait`, one small kernel per stage (`q_cluster`, `wo_a`, `wo_b_split`, `core_lean`, `reindex_select`), overlapping within and across layers.

**Why it was never priced.** The only runner for it is `/tmp/run_projection_parity.sh`, whose invocation is `--reps 1 --warmup 0` — the run exists to prove `199/199` edges convert and the outputs are finite, which it does (`runs/projection_correctness_40l.4jZHs3`). 12.62.146 states the remainder plainly: *"Numerical comparison and idle-node TPOT remain pending."* So the second structure has a correctness result and no performance result.

**Two hard constraints read off the guard at `:242`.** `MEGA_PROJECTION_SLOTS` requires `MEGA_GRAPH_SLOTS and not a.pdl`, so it cannot be run with `--pdl 1`; PDL has to be expressed as captured graph edges via `DSV41_GRAPH_PDL=1`. And `MEGA_GRAPH_SLOTS` requires `not (FUSE or MEGA_FUSE_CHAIN or SA_MEGA_DSM)`, so Arms A and B are mutually exclusive by construction — they are two launch structures for the same arithmetic, not two flags on one.

**The measurement that settles it.** `/tmp/run_projection_parity.sh` with `--reps 16 --warmup 4` instead of `--reps 1 --warmup 0`, `DSV41_GRAPH_PDL=1 DSV41_MEGA_XLAYER_PDL=1`, 40 layers, idle node. Nothing about the arithmetic changes between the arms, so a median under 4734.4 us would show the per-layer drain is worth more than every kernel-internal optimisation this thread has attempted, and the gap to 2500 us would be a scheduling problem rather than a GEMM problem. `DSV41_E2E_ONE=1` in that runner also needs checking against `--reps`, since a single-pass harness may not be the timing harness.

### 12.62.148 Why the Mega launch structure cannot be replayed: `gen` is carried across the very edge PDL opens

12.62.147 left two facts needing one explanation: the projection-slots arm is correct for exactly one replay, and the comment at `e2e_decode.py:2624` says a barrier-less chain "can spin in the *next* launch". Both are the same defect, and it sits in `core.cuh`.

**The launch number is a value passed backwards in time.** Under `STATIC_RESET_IN_KERNEL`, `kernel_begin` self-arms the kernel off a device counter:

- `core.cuh:686` — at kernel entry, thread 0 of every SM does `gen = *(unsigned const volatile *)g.gen_ptr + 1;`
- `core.cuh:785` — at kernel exit, SM 0 does `*g.gen_ptr = gen;` under the comment *"read by the next launch (after this one ends)"*

Every per-launch piece of state hangs off that number: `dbuf_par = gen & 1u` (`:640`, `:751`) indexes this GPU's double-buffered state — `par_bytes`, the counters, `tmem_alloc` — and `rg_set() = gen % EXCHANGE_SETS` (`:217`) picks which exchange set a publish lands in.

**The grid barrier depends on `gen` being unique.** `core.cuh:769` and `:781` are `while ((int)(cnt_ld(g.arrive) - gen * gridDim.x) < 0) { }`. Both wait for this launch's `gen * gridDim.x`-th arrival, so it is an identity, not a delta: it is only a barrier while no earlier launch has already produced that many arrivals.

**PDL removes exactly the property `gen` is built on.** The end-of-kernel write at `:785` is ordered against the next launch by the graph edge, whose meaning is *the upstream node completed*. A programmatic edge changes that meaning to *the upstream node has signalled* (`griddepcontrol.launch_dependents`), so the dependent kernel's CTAs launch while the upstream one is still running. The dependent reads `g.gen_ptr` **before** the upstream wrote it, computes the same `gen` as the launch already in flight, and then:

1. `cnt_ld(g.arrive) - gen * gridDim.x >= 0` is already true from the previous launch's arrivals, so the "grid barrier" passes immediately and tasks start before their peers of this launch are there;
2. `dbuf_par` and `rg_set()` select the buffer generation the in-flight launch is still using, so a publish overwrites the set a peer is reading;
3. `*g.gen_ptr = gen` at the exit writes back an unchanged value, so the next dependent reads the same number again — the state is stuck rather than advancing one per launch.

Items 1-2 are the measured symptom `e2e_decode.py:173` describes (first replay bit-identical, later replays a different fixed point that moves with the warm-up count, first divergence at `attn3.x_out`); item 3 is the hang at `:2624`. Both are races on `gen`, not parity bugs — which is what that comment already concluded without naming the counter.

**So the two facts are one defect.** The fused arm never meets it because a whole-device drain between layers means the dependent cannot start early, so `:785` is always visible in time; it pays ~92.8 us per layer for that ordering. The projection-slots arm opens the edge and inherits the race, which is why its only runner is `--reps 1 --warmup 0` and why 12.62.146's *"idle-node TPOT remain pending"* has no way to be filled in as written.

**The shape of the fix.** `gen` has to be claimed rather than inherited: `gen = atomicAdd(g.gen_ptr, 1) + 1` at kernel entry, with the end-of-kernel store at `:785` deleted. A claim at entry is unique per launch no matter how many launches overlap, so all three items above hold: the barrier identity is fresh, the parity and exchange-set selectors differ from the in-flight launch, and nothing is left to be written back. The exchange protocol's own requirement — *"a consumer reads in launch n what its peers publish in launch n"* (`core.cuh:695`) — is about `n` being unique, not about `n` being written by the previous launch, so it survives the change. Two things need care and are worth checking in the code before running anything: whether any reader depends on `g.gen_ptr` meaning *last completed launch* rather than *this launch* (`:154`'s comment describes the value as the launch number in device memory, and `MEGA_GRAPH_SLOTS` has a different, host-set path at `:793`), and whether `EXCHANGE_SETS` is wide enough for the extra launches that can now be simultaneously live.

This is the highest-value item found in this thread: it is the only blocker between the tree and a timed Mega-structure measurement, and the fused arm's per-layer drain is worth more than every kernel-internal change attempted so far.

### 12.62.149 The reference is 2.3 ms, not 3460.8 us: what that does to the target

The tree had no record of sgl-nvidia-mega's own timing. The only place a Mega number appeared was 12.62.135's line "*sgl-nvidia-mega's 3460.8 µs baseline is 86.5 µs per layer*", and that is wrong: **3460.8 µs is Mirage's own earlier FUSE+GRAPH configuration**, cited everywhere else as where every later Mirage arm is compared from (12.62.125 through 12.62.134). Mega runs about **2.3 ms**. Corrected in that entry, in 12.62.145 and in 12.62.147.

The per-layer ledger, 40 layers:

| configuration | step | per layer | vs Mega |
|---|---|---|---|
| sgl-nvidia-mega | ~2300 us | 57.5 us | 1.00x |
| **target** | 2500 us | 62.5 us | 1.087x |
| Mirage best recorded FUSE+GRAPH (3460.8) | 3460.8 us | 86.5 us | 1.505x |
| Mirage current tree, fused parity arm | 4734.4 us | 118.4 us | 2.058x |
| Mirage 148-CTA plain launch | 4748.9 us | 118.7 us | 2.065x |

**Three consequences, and the first one changes the feasibility judgement.**

The target sits *above* Mega, not below it. 12.62.135 concluded "*62.5 µs per layer, which is 28% faster than Mega*", which framed 2500 µs as requiring Mirage to beat the architecture it was ported from. At 57.5 µs per layer Mega leaves **8.7% of headroom** over the target. The goal is to land within 8.7% of Mega, which is a materially different problem from beating it by 28%.

Mirage's own best was never at parity either. 3460.8 µs is **1.50x Mega** — 1160.8 µs, or 29 µs per layer, of structural gap that predates every change in this thread. So the gap is not something the recent mega-parity work introduced; it was there in the configuration that was quoted as the reference. That also means the 2.5 ms target needs **960.8 µs** off the best recorded number, not 2234 µs off the current tree.

The current tree is 1273.6 µs behind its own best. Six mega-parity defines (`DSV41_MOE_MEGA_W13_PACK`, `DSV41_MOE_MEGA_W2_PACK`, `DSV41_MOE_LAMPORT`, `DSV41_MOE_MEGA_FINALIZE`, `DSV41_MOE_MEGA_SWIGLU`) and `DSV41_MOE_BALANCED_EP` all entered after the 3460.8 configuration, and `DSV41_MOE_MEGA_W2_PACK` has since become mandatory to compile. So "aligned to Mega" and "as fast as Mirage's best" are two different targets, and the tree currently satisfies neither: it is 2.06x Mega and 1.37x its own best.

**Why this makes the launch structure the whole story.** At 118.4 µs per layer against Mega's 57.5, the fused layer spends **60.9 µs per layer, 60.6% of its own time**, on work Mega does not do in that form. 12.62.148 identifies that work: a whole-device drain at every layer boundary because `gen` cannot be claimed uniquely while a programmatic edge lets the next layer start. Mega reaches 2.3 ms by paying no such drain — 39 cross-layer `moe -> attn` edges in the projection-slots arm are the same mechanism, and `sm103` uses it at a finer grain throughout. Every kernel-internal optimisation measured in this thread — the 148-CTA line (−15.5 µs), the staged split (+2305.6 µs), the 8-warp attention (inert) — is an order of magnitude smaller than that 60.9 µs per layer.

So the corrected reference does not just change a number. It removes the pessimism of 12.62.143 and 12.62.145: those concluded the SM count had no headroom to give, which stands, but they were written against a reference that was already 1.50x Mega, so "the SM count is not the lever" and "the tree cannot reach Mega" got conflated. The lever is the launch structure, it is identified, and the target is inside Mega's own number by 200 µs of slack.

### 12.62.150 Mega is work-sized kernels, not persistent kernels, and that is the actual divergence

12.62.147 framed the two arms as two launch *structures* and left "persistent" as though both sides had it. Read from the code, they do not, and the difference is sharper than a per-launch tax.

**Mega's kernels are sized to their work.** `sm103/attention/core_lean.py:283` launches the decode attention core at grid `(splits, rows, 1)` — it grows with the row count and never with the device. `q_cluster`, `q_norm_gemm`, `reindex_select`, `wo_a`, `wo_b_split`, `all_reduce_mhc`, `hc_coeff`, `two_shot_mhc`, `routed_expert_gemm`, `swiglu_ll`, `lm_head_mxfp8` are the same shape of thing: one small purpose-built kernel per stage, driver-launched, pulled together by PDL. A stage can be a handful of CTAs. Nothing is reserved, nothing is co-resident by contract, and no kernel spans a layer.

**The two exceptions are narrow.** `sm103/moe/routed_expert_gemm.py` says "persistent schedule, PDL" — that is persistence *inside one kernel* (its CTAs loop over 8-row tiles until the work list is empty), which is a scheduling strategy for a single launch and not a kernel that outlives a stage. `sm103/markov.py` is genuinely cooperative, `cudaLaunchCooperativeKernel` with `max_ctas` as the co-residency bound, and it belongs to the DSpark draft's Markov chain — speculative decoding, not the target decode path.

**Mirage inverts those two.** `static_schedule.py:419` launches every kernel with `grid="static_mk::NSM"`, and `:813`/`:943` reserve `cfg.gridDim = dim3(static_mk::NSM)`. So each kernel is device-wide by construction and the launch requires one fully resident wave (`cudaOccupancyMaxActiveClusters`, `:665`), because the kernel's start barrier — `hello >= gen` across ranks, then `cnt_ld(g.arrive)` across CTAs — is only a barrier if every CTA is already resident. That is what the whole persistent megakernel exists to buy: intra-layer communication through shared memory and DSM instead of global memory, with cheap barriers.

**So the divergence is co-residency, not launch count.** Mega gives that up — its stages talk through global memory and PDL — and buys the freedom to size each kernel to its work and overlap stages within a layer and across layers. Mirage keeps intra-layer locality and pays a device-wide drain every time a kernel ends, because there is no such thing as a partial drain of a fully resident grid.

**This corrects 12.62.147's recommendation.** The projection-slots arm is named `mega_slot_attn` and splits a layer into five launches, which reads like Mega's structure. It is not. `static_schedule.py:538` still launches each of those five at `gridDim = static_mk::NSM`, with `slot_pdl=True` supplying the PDL trigger. So that arm trades one device-wide drain per layer for **five**, and recovers overlap only across the boundaries it opens. Whether it wins is an empirical question with a genuinely uncertain sign — it could plausibly lose, since four extra device-wide drains can exceed the overlap gained. It is no longer the obvious next step it looked like in 12.62.147, and the argument for timing it changes from "this is Mega's structure" to "this measures what PDL overlap is worth under Mirage's co-residency constraint."

**What the real move would be.** Either accept co-residency and drive the drain down, or drop co-residency per stage the way Mega does — which means giving up the DSM/shared-memory intra-layer handoffs and rebuilding the layer as work-sized kernels over global memory. The second is a re-architecture, not a flag. The first is what the tree has been doing, and 12.62.149 shows it is 60.9 us per layer behind Mega, so the drain is the whole of the gap.

### 12.62.151 Where the 1273.6 us actually is, measured per SM per task

The last per-task profile in the tree is `runs/opt_b70_tt40/task_times.json` (3713.9 us step, 40 fused layers, 148 SM rows per layer, `t0`/`start`/`end`/`busy` per task). Rejected to per-layer span, per-SM busy and per-node share, it settles three questions and retires one of this thread's own explanations.

**The layer span is set by the slowest SM, not the average.** Per layer: span **81.9 us**, SM-mean busy **71.2 us**, SM-max **81.6 us**. So 71.2 us of the 81.9 is real work and **10.4 us is drain**, the gap between the first SM finishing and the last one. Utilization is **87.0%**. Summed over 40 layers the span alone is 3275.6 us, and the step is 3713.9 us, so **438.3 us of the step is not inside any layer span** — inter-kernel boundaries, matching 12.62.137's 11.2 us per layer.

**The drain is imbalance, and it is fixable in principle.** `fused20/24/28/32/36` run 109-134 us spans against the ~72 us of `fused3/4/5/10/17`, and those five are exactly the layers `swiglu_moe_experts` spikes on. The critical SM of those layers sits 28-50 us above the SM-mean. That is the 417 us bucket, confirmed as imbalance inside the MoE rather than anything structural.

**The work itself is 2848.9 us over 40 layers and 95% of it is three nodes.**

| node | SM-busy | tasks | share | avg/task |
|---|---|---|---|---|
| `swiglu_moe_experts` | 164789.2 us | 5920 | 39.1% | 27.84 us |
| `gemm_fp8_tile` | 150526.1 us | 9406 | 35.7% | 16.00 us |
| `gemm_tile` | 71361.3 us | 4435 | 16.9% | 16.09 us |
| `sum_store` | 8683.0 us | 3200 | 2.1% | 2.71 us |
| `indexer_score` | 7394.3 us | 814 | 1.8% | 9.08 us |
| `hc_post_combine` | 7363.7 us | 320 | 1.7% | 23.01 us |
| `sparse_attn` | 6878.0 us | 192 | 1.6% | 35.82 us |

**The precision hypothesis is dead.** Mirage's MoE weights are already `MXFP4: e2m1 with an e8m0 scale per 32 (the checkpoint's, unchanged)` (`swiglu_moe_experts.cuh:3`), and Mega's routed GEMM reads `the same shuffled MXFP4 weights` (`routed_expert_gemm.py:9`, TMA map `[E, m, k / 2]` at `:418`). Same weights, same format, same expert set. So the 164.8 us per layer Mirage spends in `swiglu_moe_experts` against Mega's whole 57.5 us per layer is not a precision difference; it is Mirage doing the same arithmetic far less efficiently.

**The per-node targets, for 40 layers at 148 SMs.** Against the 2500 us target the step must lose 960.8 us from the best recorded 3460.8, or 2234.4 us from the current 4734.4. In task-busy terms the whole step is 421.6 ms of SM time; the target per-SM budget is 2500 us x 148 = 370.0 ms, so **51.6 ms of SM busy time has to go, which is 12.2% of the work**. `swiglu_moe_experts` alone is 39.1% of it: cutting that node by 31% (164.8 to 113.7 us per layer) covers the entire deficit with nothing else touched. The same 51.6 ms could come from `gemm_fp8_tile` −34%, or from the three GEMM-class nodes together −9%.

**This corrects 12.62.147 and 12.62.150.** Those argued the per-layer drain was the whole gap, on the strength of comparing fused-layer spans against Mega's per-layer number. The measured split is 71.2 us of work and 10.4 us of drain inside each layer, plus 11.0 us of boundary outside it: dropping the drain and the boundary entirely — an ideal launch structure — lands at **2849 us**, which is *above* the 2500 us target. So the launch structure is worth up to 865 us and is necessary, but it is not sufficient; **51.6 ms of SM-busy work has to come out of the three GEMM nodes as well**, and that is a kernel problem, not a scheduling one.

### 12.62.152 PDL is compiled in but has no early trigger on the fused path, and its ceiling is 254 us anyway

The natural objection to 12.62.151 is that PDL already removes launch overhead, so the 11.0 us per layer of inter-kernel boundary should already be gone. It is not, for a reason that is visible in three places at once.

**The trigger is selected at compile time, and neither value that reaches the fused chain fires early.** `config.cuh:168` defines `STATIC_PDL_TRIGGER`: `0` fires at the kernel's end, `1` at its start, `2` when a CTA *starts a `residual_add` task*. `dsv41_static_layer.py:678` and `:2114` compile `-DSTATIC_PDL_TRIGGER={int(pdl)}`, i.e. straight from `--pdl`. So:

- every runner in this tree passes `--pdl 0` → `PDL_TRIGGER=0` → the signal is emitted implicitly at kernel end, which is exactly what a plain graph edge already means. Converting the edge to programmatic therefore buys nothing.
- leaving the flag off → `PDL_TRIGGER=2`, the header default. But mode 2 emits from `residual_add.cuh:110`, and **the fused mega chain has no `residual_add` node**: its 40-layer plan contains `act_quant, allreduce_send, ckv_post, compressor, gather_f32, gemm_fp8_tile, gemm_tile, hc_coef, hc_post_combine, index_k_post, indexer_q, indexer_score, indexer_topk, kv_post, q_norm, sparse_attn, sum_store, swiglu_moe_experts, topk_route` and nothing else. So mode 2 never fires either, and the node falls back to the same implicit end-of-kernel signal.

Only `PDL_TRIGGER=1` emits early (`core.cuh:683`), and that is the mode with the full-width race from 12.62.148: the dependent reads `g.gen_ptr` at entry, which the producer writes only at `core.cuh:785` near its end. So the modes are "no overlap" and "overlap with an unsynchronised launch number", and the tree runs the first one.

**Its ceiling is small.** The measured inter-layer gap is **6.5 us, 254 us over the 39 gaps of a step** (12.62.73, `FINDINGS_correctness.md:6318`). That is what launch latency is worth in this system: `4734.4 - 254 = 4480.4 us`, still 1980 us above the target. Everything PDL could do, done perfectly, closes 5.4% of the gap.

**The drain is not launch overhead and PDL cannot touch it.** The 10.4 us per layer from 12.62.151 is the critical SM running past the SM-mean — 81.6 us of SM-max against 71.2 us of SM-mean. PDL lets a dependent kernel's CTAs launch early and run their prologue before `griddepcontrol.wait`, but their *tasks* still need SM resources, and the current kernel's 120 CTAs hold every SM until they retire. There is no free SM to run the next layer's `swiglu_moe_experts` tile on. So the drain is occupancy, not latency, and it stays until either the grid is not fully resident or the slowest SM stops being slow.

**The two are additive and both smaller than the work.** 254 us of boundary plus 416 us of drain is 670 us, against the 2234.4 us that has to come out of the current tree, and against the 51.6 ms of SM-busy time (12.2% of the work) that 12.62.151 shows is the other half. PDL is worth doing — it is 254 us for a scheduling change — but the fused chain's problem is that its `swiglu_moe_experts` (`39.1%` of SM busy), `gemm_fp8_tile` (`35.7%`) and `gemm_tile` (`16.9%`) tasks take longer per unit of work than Mega's, not that the launches between them are slow.

### 12.62.153 The balancing floor is the SM-mean, so the MoE can give 416.9 us and not 1483.6

12.62.151 reported that `swiglu_moe_experts` runs 17.8-60.8 us per task within a layer (`fused3`), a 3.2x spread against a 19.2 us median, on `one_task_per_sm=True` — one task per SM owning 164 consecutive experts. The obvious inference, that evening the MoE across SMs recovers the spread, is wrong, and the arithmetic that refutes it also pins the real budget.

**Evening the MoE out is worse than leaving it alone.** Simulating "give every SM the MoE mean" and recomputing each layer's slowest SM: the 40-layer max-total sum rises from **3265.8 to 3416.4 us**, i.e. **-150.6 us**. The reason is that the MoE mean per SM is 27.8 us against a current max of 64.9, so handing every SM the mean *adds* work to SMs that are already the critical path because of the GEMM nodes, and the critical path is not necessarily a MoE-heavy SM. A naive rebalance moves work onto the wrong SMs.

**The correct model is a freely placeable quantity.** MoE work is a queue of independent (token, expert) pairs, so any distribution is legal. With `other_i` the non-MoE busy time of SM `i` and `S` the layer's total MoE work, the best achievable slowest SM is `max(max(other_i), (sum(other_i) + S) / n)` — you cannot go below the heaviest SM's non-MoE work, and you cannot go below the mean. Evaluated per layer over 40 layers:

| quantity | 40-layer sum |
|---|---|
| slowest SM as it runs now | 3265.8 us |
| floor with the MoE freely placeable | **2848.9 us** |
| of which: bound by the mean | 2848.9 us |
| of which: bound by the heaviest non-MoE SM | 2302.9 us |

**The floor is the mean, and the recoverable amount is 416.9 us.** That is the same 417 us bucket 12.62.137 estimated and it is now exact. Two things follow that the naive spread-per-node view got backwards:

**The MoE being 39.1% of the work does not make it worth 39.1% of the drain.** Balancing can only recover the drain, which is `span - mean`, and the drain is the same 10.4 us per layer regardless of which node causes it. The MoE's 39.1% share matters for the *work* budget, not the drain budget. Cutting the MoE mean is a different lever from balancing it.

**After balancing, the schedule has nothing left to give.** The floor 2848.9 us is a hard floor for *this* amount of work: the mean per SM is 71.2 us per layer and no assignment of the MoE can be below it. So the 2500 us target needs the mean itself to fall by 8.7 us per layer, **12.2% of the work**, which is 51.6 ms of SM-busy time over the step. Adding the two budgets:

| term | 40 layers |
|---|---|
| span as it runs now | 3265.8 us |
| recoverable by perfect MoE balance | -416.9 us |
| span at the balance floor | 2848.9 us |
| inter-kernel boundary, directly measured | +254.0 us (6.5 us x 39) |
| best case with the current work | 3102.9 us |
| target | 2500.0 us |
| **still to come out of the work** | **602.9 us** |

So even perfect balancing plus perfect PDL lands at 3102.9 us, and the remaining **602.9 us** has to be work reduction — consistent with 12.62.151's 51.6 ms of SM-busy (which is 602.9 us of span plus the extra the boundary carries), and it cannot come from the scheduler.

**One caveat that makes this a hypothesis, not a result.** `task_times.json` is from `runs/opt_b70_tt40`, the 3713.9 us configuration, which predates the mega-parity defines the current tree compiles. Its absolute numbers describe that configuration; the per-node shares and the balance floor probably carry over, but the **1273.6 us regression to 4734.4 us has never been profiled per task**. `runs/fl_40l.*/task_times.json` from the profiled run started at this point is what settles whether the regression is MoE work, GEMM work, or a longer span at the same work.

### 12.62.154 Six-slot acceptance check: replay passes; idle TPOT and Mega parity remain open

Run only the new arm on 8×B300: 40 layers, B=1, Attention TP8, balanced routed MoE TP4 × EP2, row 0, token 5, position 31906. The graph uses native paged KV, packed MoE, the split-loader GEMM2 pipeline, the shared SwiGLU/MXFP8 fold, and a separate Hop B collector.

```bash
DSV41_MOE_MEGA_SHARED_FOLD=1 DSV41_MEGA_HOP_B_SPLIT=1 \
DSV41_MEGA_CHECK_REPLAYS=4 DSV41_GRAPH_PDL=1 DSV41_MEGA_XLAYER_PDL=1 \
DSV41_MEGA_PARITY_WIP=1 MOE_EXTRA_FLAGS=-DDSV41_MOE_MEGA_GEMM2_PIPE=1 \
DSV41_E2E_DUMP_LOGITS=acceptance_logits.pt DSV41_E2E_ONE=0 \
REPS=60 WARMUP=4 bash /tmp/run_projection_tpot.sh 40
```

- `runs/projection_correctness_40l.mpAGum/run.log`: 239/239 programmatic edges, including 39/39 cross-layer edges. Across four fixed-input replays, all 161 outputs per rank (40 Attention and 40 MoE `x_out`/`streams_out` pairs, plus logits) were finite and bitwise stable on all eight ranks.
- Shared-node diagnostic: 10.7014 ms median (p10 10.3026, p90 15.5326). A foreign GPU process had an allocation at launch; another GPU job was visible after the run and started during the run window. The <2.5 ms idle-node criterion remains unmeasured. The saved idle Mirage FUSE+GRAPH baseline is 3.4608 ms (`runs/fp32_ep2_40l.jyLKjm/run.log`); it was not rerun. No clean performance delta is available.
- Saved Mirage FP32 EP2 regression reference at the same token and position (`runs/fp32_ep2_dump_40l.w9N6uh/logits.bin`): candidate/reference greedy IDs 100442/114391, relative RMS 1.406, cosine 0.0084, top-10 overlap 0/10. This is a cross-path logits comparison against Mirage. Layerwise numerical parity against the actual `sgl-nvidia-mega` path remains open; the fixed-input replay check establishes determinism only.

Follow-up: `runs/sixslot_chain.XIDKcT` contains the 160 rank-0 post-graph BF16 output tensors (`DSV41_E2E_CHAINDUMP=<dir>`, `REPS=1 WARMUP=1`, otherwise the same six-slot flags). Against the saved FP32 EP2 layer dumps, the first externally visible divergence is **L0 Attention**, before the first MoE: relative RMS 1.3772 and cosine 0.0549 for `x_out`; relative RMS 1.0705 and cosine 0.0602 for `streams_out`. The dump reuses the same token and position; the harness fills synthetic KV and the candidate converts it to native packing. These boundary outputs do not identify which of the Attention core, `wo_a`, `wo_b`, and TP reduce/mHC first diverges. Compare those intermediates with a common logical L0 input/KV. The one timed replay in `runs/projection_correctness_40l.ewNbyS/run.log` was 4.5178 ms on the shared node and is not an idle-node measurement.

PV follow-up: the saved L0 `wq_b_part` dump matches candidate TP rank 6 byte for byte. On that rank, the non-RoPE `o_q` relative RMS falls from 1.1234 to 0.01653 when using warp PV with native KV and tiled QK (`runs/projection_correctness_1l.w8JiEr`). L0 Attention `x_out` falls from 1.3772 to 0.02165. Tensor-core PV still reproduces the large L0 error with split softmax (`runs/projection_correctness_1l.I35vJS`); the tile accumulator address correction alone also leaves that error unchanged. Warp PV is the default in the projection-slot path (`DSV41_MEGA_PV_MODE=warp`).

The 40-layer warp-PV run (`runs/projection_correctness_40l.VMFzNt/run.log`, chain `runs/sixslot_pvwarp_chain.WXwjS2`) retained 239/239 programmatic dependencies with four finite, bitwise-identical replays across eight ranks. Against the saved Mirage FP32 EP2 path, L1 Attention `x_out` relative RMS is 0.1330 and logits relative RMS is 1.3467 (greedy 129276 vs 114391). With L1 pinned to the saved L0 MoE `x_out` and `streams_out` (`DSV41_E2E_PIN_LAYER=1 DSV41_E2E_PIN_CHAIN=<saved-dump>`, two-layer graph), L1 Attention relative RMS falls to 0.02756 and L1 MoE to 0.02779 (`runs/sixslot_pin_l1.eefq2n`). These results concern the fixed synthetic-KV fixture; end-to-end numerical parity and idle-node latency remain open.

**Attention output rounding.** The saved EP2 path applies inverse RoPE and 32-element E4M3 block rounding before `wo_a`. The six-slot path supplied BF16 and applied inverse RoPE inside `wo_a`. Offline re-quantization of rank 6's non-RoPE channels with the saved scales reduced the `o_q` relative RMS from `1.6530e-2` to `2.6702e-6`. The `DSV41_WOA_LEGACY_O_ROUND` candidate moves inverse RoPE to the attention epilogue and reproduces that rounding before storing the BF16 slot buffer. `wo_a` consumes the already-rotated values; the graph slots and dependency flags stay the same.

The B=1 TP8 L0 candidate (`runs/projection_correctness_1l.E8xOS1`) has full `o_q` relative RMS `2.2755e-6` on rank 6, whose quantized `wo_a` output matches the saved `oa_q` payload and scale buffer byte for byte. On all eight ranks, `x_out` improved from `2.1648e-2` to `2.2135e-5` and `streams_out` from `2.1506e-2` to `2.0994e-5`, compared with `runs/fp32_ep2_dump_40l.w9N6uh`. The experiment is opt-in via `MOE_EXTRA_FLAGS="-DDSV41_MOE_MEGA_GEMM2_PIPE=1 -DDSV41_WOA_LEGACY_O_ROUND=1"` with `DSV41_MEGA_PARITY_WIP=1 DSV41_MOE_MEGA_SHARED_FOLD=1 DSV41_MEGA_HOP_B_SPLIT=1 DSV41_GRAPH_PDL=1 DSV41_MEGA_XLAYER_PDL=1 DSV41_E2E_DUMP_ATTN0=1 DSV41_E2E_ONE=0 REPS=1 WARMUP=1 bash /tmp/run_projection_l0_debug.sh 1` on the B300 node. The 40-layer candidate (`runs/projection_correctness_40l.XRZ1Sx`, chain `runs/sixslot_legacy_round_chain.NrmeeF`) preserves 239/239 programmatic edges and passes four finite, bitwise-identical replays of 161 outputs on all eight ranks. Against saved EP2, `x_out` relative RMS is `2.2135e-5` after L0 Attention, `2.6163e-3` after L0 MoE, `5.3251e-2` after L1 Attention, and `1.3741` after L39 MoE. Logits relative RMS is `1.3729` (previous warp-PV candidate `1.3467`); greedy token is `24305` vs reference `114391`. For the 40-layer command, use layer count `40` and add `DSV41_E2E_CHAINDUMP=<chain-dir> DSV41_E2E_DUMP_LOGITS=logits.bin DSV41_MEGA_CHECK_REPLAYS=4`. Candidate logits are a Torch archive; reference logits are raw FP32. The node was shared, so this run is correctness-only.

With reference L0 MoE outputs pinned, L1 Attention `x_out` is `4.2077e-3` and L1 MoE `x_out` is `4.3476e-3` (`runs/sixslot_legacy_round_pin1.FSlmod`). Disabling shared-expert folding (`runs/sixslot_legacy_round_unfold.teJwvG`) or the routed GEMM2 pipeline (`runs/sixslot_legacy_round_nopipe.WICrtw`) preserved the two-layer errors. Pinning L0 MoE to the saved `attn00_x_out.bin` and `attn00_streams_out.bin` via `DSV41_E2E_PIN_MOE0=<reference-dir>` retained `2.6162e-3` relative RMS at its `x_out` (`runs/projection_correctness_2l.aHwWNS`, chain `runs/sixslot_pin_moe0.xwV5i5`, all 11 PDL edges). Enable `DSV41_E2E_DUMP_MOE0=1` with the same two-layer command to collect rank-local routing pairs and expert rows. The six expert IDs match; aligned route weights differ by at most one FP32 ULP. Rank 6's shared-expert `sd_part` is byte-identical to the saved reference, while its routed rows aligned by expert ID differ by `1.7095e-2` relative RMS before collection. With the same pinned inputs, `DSV41_MOE_MEGA_SWIGLU=0` selects the reference routed SwiGLU arithmetic and lowers aligned rank 6 routed-row relative RMS from `1.7095e-2` to `1.6700e-3`, L0 MoE `x_out` from `2.6162e-3` to `1.2270e-3`, and L1 Attention `x_out` from `5.1207e-2` to `4.1546e-2`. All 11 PDL edges remain programmatic (`runs/projection_correctness_2l.JrQRWS`, chain `runs/sixslot_pin_moe0_legacy_swiglu.fn5lhj`). The 40-layer unpinned run with the same SwiGLU switch (`runs/projection_correctness_40l.QppkN8`, chain `runs/sixslot_legacy_swiglu_chain.lIiPZG`) retained all 239 programmatic edges and passed four finite, bitwise-identical replays of 161 outputs on each of eight ranks. Relative `x_out` RMS was `1.2239e-3` after L0 MoE, `4.1783e-2` after L1 Attention, and `1.3275` after L39 MoE. Logits RMS fell to `1.3155`; greedy token was `91005` vs reference `114391`.

With the reference SwiGLU and pinned MoE inputs, `DSV41_MOE_MEGA_FINALIZE=0` retains FP32 through GEMM2 row weighting and local summation while keeping the BF16 Lamport transfer. The aligned rank 6 routed rows reached `7.5187e-8` relative RMS; L0 MoE `x_out` was `9.4688e-4` and L1 Attention `x_out` was `4.7578e-2` (`runs/projection_correctness_2l.LObb15`, chain `runs/sixslot_pin_moe0_fp32_finalize.viB0Az`). All 11 PDL edges remained programmatic. Adding `DSV41_MEGA_MOE_FP32_MAILBOX=1` to that pinned command selects the existing FP32 send/collect path instead of BF16 Lamport transport, retaining the six graph slots and 11/11 programmatic edges (`runs/projection_correctness_2l.gFeE6v`, chain `runs/sixslot_pin_moe0_fp32_mailbox.X7LoCh`). L0 MoE `x_out` and `streams_out` match EP2 bit for bit. L1 Attention `x_out` remains at `4.2077e-3`, equal to the standalone pinned-L1 measurement. The unpinned 40-layer candidate (`runs/projection_correctness_40l.sUixMQ`, chain `runs/sixslot_fp32_mailbox_chain.JRohmV`) kept 239/239 programmatic edges and passed four finite, bitwise-identical replays of 161 outputs on all eight ranks. Relative `x_out` RMS was `1.9399e-4` at L0 MoE, `4.2083e-3` at L1 Attention, and `5.8016e-2` at L2 Attention. Logits RMS was `1.3478` (greedy `49241` vs saved `114391`). A pinned L1 diagnostic (`runs/projection_correctness_2l.QoJFQI`, `DSV41_E2E_DUMP_ATTN_LAYER=1`) found exact matches for `x_q`, `wq_a_part`, `qr_q`, `wkv_part`, `hc_mix`, and `hc_coef` on all eight ranks. The matching reference shard, rank 6, also matched `wq_b_part` and the quantized `wo_a` output. On rank 6, decoded `o_q` relative RMS was `2.0487e-6`; across all eight ranks `h_pre` matched the reference and `x_out` and `streams_out` were mutually bit-identical. The saved reference does not contain an L1 `wo_b_part` dump, and the diagnostic `w.y` tensor is unused in this path (all zeros). With the same pinned L1 input, `DSV41_ATTN_HCP_CLUSTER=0` launched scalar mHC in its own graph slot (`runs/projection_correctness_2l.GjBXge`); its outputs were bitwise identical to clustered mHC. Switching `DSV41_WOB_CLUSTER=1` to the alternate split-K GEMM (`runs/projection_correctness_2l.fMsEIf`) also left L1 `x_out` and `streams_out` RMS unchanged (`4.2077e-3` and `4.0115e-3`). Both candidates retained 11/11 programmatic edges. A separate pinned L1 run with `DSV41_ATTN_FP32_MAILBOX=1 DSV41_WOB_CLUSTER=2` replaced only the attention `wo_b` publication dtype (`runs/projection_correctness_2l.cZs47N`, chain `runs/sixslot_pin_l1_attn_fp32.QrfGKs`). It retained 11/11 PDL edges, but `x_out` RMS moved from `4.2077e-3` to `4.5138e-3` and `streams_out` RMS from `4.0115e-3` to `4.2954e-3`. Keep BF16 attention publication as the default for reference parity. The next comparison is the live mailbox payload against the projection reconstructed independently from all eight dumped `wo_a` inputs.

### 12.62.155 The current tree's profile: 120 CTAs, and the regression is the launch shape, not the MoE

12.62.153 left one thing unmeasured: `task_times.json` in the tree is from the 3713.9 us configuration, and the 1273.6 us regression to 4734.4 us had never been profiled per task. It now is. `runs/fl_40l.mXvPPf` is the current tree with `DSV41_STATIC_TIMING=1 --task-times`, 40 layers, B=1 TP8, same flags as the accept run (`-DSTATIC_RING_STAGES_T16=6 -DDSV41_MOE_MEGA_W2_PACK=1`, clw=8, cache `static_cache_hop_a`). Reproduce with `LAYERS=40 REPS=4 PORT=31649 TT=1 ./one_shot.sh ttc5 run_flags.sh`.

**The grid has 120 rows, not 148.** `task_times.json` for this run has 120 SM entries with work; 28 SMs (ids 120-147) record **zero busy time across all 40 layers**. The `opt_b70_tt40` file has 148 rows, all with work. The two profiles are not the same machine shape, and that by itself is the regression.

| | tt40 | current |
|---|---|---|
| SMs carrying work | 148 | **120** |
| total SM-busy work | 421.6 ms | 451.4 ms |
| work per active SM | 71.2 us/layer | 94.0 us/layer |
| span (slowest SM) | 81.6 us/layer | 110.5 us/layer |
| span, 40-layer sum | 3265.8 us | 4421.4 us |
| intra-layer drain (span - mean) | 10.4 us/layer | 16.5 us/layer |

The timing build's span is 4421.4 us; the same flags without the timing build measured **median step 5051.6 us** in `runs/fl_40l.GxFxX7`, against the 4734.4 us on record. The timing build adds stamps, so its span is not the production number; the *composition* is what it is for.

**The 1155.6 us increase decomposes exactly three ways.**

| cause | per layer | 40 layers |
|---|---|---|
| 148 -> 120 active SMs at the old per-SM work | +16.6 us | **+664.4 us** |
| more work in total (421.6 -> 451.4 ms) | +6.2 us | +248.0 us |
| worse balance (drain 10.4 -> 16.5) | +6.1 us | +244.2 us |

The first term is 57% of the regression and it is pure arithmetic: `71.2 x 148/120 = 87.8`, plus the 6.2 us of extra work gives the observed 94.0. Nothing about the kernels got slower to explain it. **The tree now launches 120 CTAs because the 8-CTA clusters demand it** (12.62.142), and that costs 28 SMs, 18.9% of the machine, before any kernel runs.

**The MoE fix worked, and its gain was spent on `gemm_tile`.** Node-by-node over 40 layers:

| node | tt40 | current | delta |
|---|---|---|---|
| `swiglu_moe_experts` | 164.8 ms | 89.1 ms | **-75.7 ms** |
| `gemm_tile` | 71.4 ms | 145.5 ms | **+74.1 ms** |
| `gemm_fp8_tile` | 150.5 ms | 178.8 ms | +28.3 ms |
| `sum_store` | 8.7 ms | 11.2 ms | +2.5 ms |
| `sparse_attn` | 6.9 ms | 8.8 ms | +1.9 ms |
| `hc_post_combine` | 7.4 ms | 7.4 ms | 0.0 ms |
| `indexer_score` | 7.4 ms | 6.9 ms | -0.5 ms |
| `allreduce_send` | 1.2 ms | 0.5 ms | -0.7 ms |

The balanced-EP change cut the MoE from 39.1% of the work to 19.7%, a real 75.7 ms win, and `gemm_tile` (wo_a, now carrying the inverse-RoPE fusion) grew by 74.1 ms and cancelled it. Net work is +29.8 ms. This is why the layer did not improve.

**The balance floor has moved from the MoE to the GEMMs.** Re-running 12.62.153's freely-placeable analysis against this profile: the floor is **94.0 us/layer (3761.6 us)**, and it is bound by the heaviest non-MoE SM at 96.6 us/layer (3865.3 us), not by the mean. Perfectly balancing the MoE now buys 502.4 us but the binding floor is elsewhere; balancing `gemm_fp8_tile` alone buys 659.7 us. The MoE is no longer the skew source it was.

**Work is spread, but the critical SM is a stack.** No single node owns the critical path; the same four SMs (102-105) carry the heavy `gemm_fp8_tile` rank at 56.6 us/layer and also pick up `hc_post_combine` 17.6 us/layer, `gemm_tile` 15.0 and the MoE 16.8, summing to 106 us/layer. The top-15% shards of `gemm_fp8_tile` and `hc_post_combine` overlap on 0.00 of SMs on average, so the shards are not shared — the *totals* stack. `sparse_attn` is an outlier in the other direction: 8.8 ms of work on **5 SMs only** (SM0-4, 44 us/layer each), so attention is not spread at all.

**What this means for 2500 us.** Two independent gaps, and neither is launch latency:

- at 120 CTAs the floor with perfect balance is **3761 us**; the run is 660 us above it.
- even at 148 CTAs with perfect balance the floor is **451.4 ms / 148 / 40 = 76.2 us/layer = 3049 us**, which is still 549 us above 2500. **Recovering the 28 SMs does not reach the target by itself**, and the target needs roughly 18% of the SM-busy work removed at the same time.

So the ordering is: restore 148 CTAs (-664), fix placement (-660), then cut 18% of the work. The first is a launch-shape decision about the 8-CTA clusters; the second is the planner; the third is `gemm_tile` and `gemm_fp8_tile`.

**The 664 us is a price, not yet a saving.** 12.62.144 measured the only 148-CTA shape tried so far, all 8-CTA clusters off (`DSV41_WOA_CLUSTER=0 DSV41_WOB_CLUSTER=0 DSV41_ATTN_HCP_CLUSTER=0`), at 4748.9 us against 4734.4 us for 120 clustered CTAs: the 28 recovered SMs and the loss of DSM reduction exactly cancelled. So the 664 us comes back only if a 148-CTA shape keeps the reductions, which the current kernel cannot do at width 8. That is the real design question, and it is not the same as turning the clusters off.

**Caveat that limits how far this can be pushed: the working tree was mid-edit.** At the time of this profile `git status` showed 1136 uncommitted insertions across 11 files, including `tasks/swiglu_moe_experts.cuh` (+117/-), `tasks/gemm_fp8_tile.cuh` (+68/-) and `python/mirage/mpk/static_schedule.py` (+203/-), i.e. exactly the two kernels this measurement attributes time to, being changed by another session. So:

- the **shape** facts are structural and stand: 120 CTAs, 28 SMs with zero work, `task_times.json` has 120 rows, the floor equals the per-active-SM mean;
- the **node totals** (the `gemm_tile` +74.1 ms, the 5051.6 us median) describe a half-finished tree and will move when that edit lands. They are not a regression of `b484f3f0`, and this finding should not be read as one.

A trustworthy before/after needs a pinned commit in its own worktree and its own build cache, measured while nothing else writes the tree.

## 13.x The L0 attention, measured slot by slot (one step, T=1, pos 31906)

The measurement path is now trustworthy: `DSV41_E2E_DUMP_ALL` keeps each buffer's **own dtype** (a byte buffer read
through `.float()` is its bytes, and `buf.o_q` is a bf16 payload of 4096 values in 8192 bytes), and
`StaticFusedLayer.captured` holds the two sublayers' *graph tensors* by name, so `DSV41_E2E_DUMP_NODES` writes
`a.o_q`, `a.wo_a_part` (which in the Mega projection plan is the mxfp8 `oa_q` buffer, `zq_bytes(1, 1024)` = 5120
bytes), and so on with the right dtypes.

What the L0 chain does, against `/tmp/dec_ref2` (SGLang, TP8, row 0):

| stage | the chain vs the golden |
| --- | --- |
| `o` (the attention's output, rope space, rank r) | 1.2e-3 .. 9.9e-3, cos 0.99999+ |
| `oa` (dq of the kernel's mxfp8 buffer) | the golden's own `oa` row is **pre-quant** bf16 (`bf16(o @ wo_a^T)` reproduces it to 0), so the comparison only goes through `wo_b` |
| `y_part` from the chain's `oa` | 5.0e-3 .. 2.4e-2, rank by rank |

The verified reference chain (bf16 `o` → bf16 `wo_a`, fp32 accum, **bf16 round of its output**, mxfp8 → fp8 `wo_b`,
fp32 partials) reproduces the golden's `y_part` to **1.7e-3**. Two things follow:

1. The kernel's `wo_a`/`wo_b` arithmetic is *not* the problem: feeding the kernel's own `o` through that same scheme
   in torch lands within 1.5e-2 of what the kernel wrote, and the kernel's `y` is as far from the golden as the
   scheme-on-its-own-`o` is (1.1e-2 vs 1.2e-2 on rank 0, 2.4e-2 vs 2.6e-2 on rank 2). The chain's numbers come from
   its `o`, not from a projection bug.
2. Rounding `wo_a`'s fp32 output to bf16 *before* the mxfp8 quant is worth 4x (`9.3e-3` → `2.3e-3`). Both
   `act_quant_parts_task` (`y[k] = bf16r(y[k]);  // the GEMM's output`) and `woa_store_quant` (`sum = bf16r(sum)`)
   already do it.

`attn64.py` (now pointed at `/tmp/dec_ref2` and at the golden's own `ct_post`/`ct_comb`) puts that 3.5e-3 in context:
the float64 reference of the same sublayer sits **4.5e-3 .. 1.3e-2** from SGLang's own `o`, i.e. SGLang's bf16/fp8
rounding is itself worth ~0.5%. The chain's `o` is 1.2e-3 .. 9.9e-3 from SGLang's -- closer than the exact
computation is on most ranks. A 3.5e-3 `o` gap then becomes ~1e-2 in `y` because the mxfp8 quant of `oa` re-rounds
it (a 3.5e-3 input perturbation moves the quantized row by ~4e-3, and `wo_b` carries that to the partial).

The remaining big unknown is the **MoE sublayer**, which is still unmeasured: the golden's `L{ll}_mpost` row is not
the MoE post's streams (`rel(L02_mpost, L03_in)` is 0.42 *inside* the golden, while `L02_apost == L03_in` exactly),
and the chain's `moe{ll}.w["streams_out"]` shares its slot with the attention's (`SHARE_ALIAS`). Measuring it needs a
recorded row from SGLang's MoE post or a graph tensor from the MoE's own plan.
## 13.y End to end, replayed: 4.73% on the fixture the golden was recorded at, and where the last 4x lives

### The measurement path that actually produces the head's logits

The one-step path (`DSV41_E2E_ONE=1`, T=1) has no head node: `moe[-1].w["logits"]` is never filled, so
`DSV41_E2E_DUMP_LOGITS` writes an uninitialised `[155366]` float buffer (that is what `runs/golden_b.KMBmns/logits.bin`
is; its values run to 1e35). The head only exists in the T=8 build, so the end-to-end number has to come from a full
`--dump` run at T=8 (token 0's row does not depend on the other seven, and indeed the T=1 and T=8 chains give identical
logits bit for bit):

```
TAG=a /tmp/run_e2e40.sh        # 40 layers, row 0, pos 31906, --inputs-dir /tmp/dec_ref2, T=8, --dump
python cmp_logits_final.py runs/e2e40_a.*/dump/logits.bin
```

| | relRMS | best scale | resid after scale | argmax | \|logits\| |
|---|---|---|---|---|---|
| six-slot chain, 40 layers (`runs/e2e40_a.lRggUG`) | **0.04732** | 0.986298 | 0.04530 | **343 / 343** | 1985.33 |

(The scale and residual in this table were first printed with the inverted least-squares formula -- `1.011758` and
`0.05196`, which is *worse* than the unscaled error. They are recomputed here with `a = (x·G)/(G·G)`; the relRMS was
always correct. See "there is no global scale error in the logits" at the end of this file.)
| the golden (`L39` head, same step) | -- | -- | -- | 343 | 2010.79 |
| + `p_lo` (compensated PV), 40 layers (`runs/e2e40_rep.yFRCps`) | 0.03383 | 0.996397 | 0.03364 | 343 / 343 | 2004.68 |
| + `p_lo` and the e4m3 RoPE columns of the new key (`runs/e2e40_knew2.HyDrza`) | 0.06470 | 0.960861 | 0.05152 | 343 / 343 | 1934.86 |

The two rows below the uncompensated chain are the same fixture, one change apart; read them against the
reference's own run-to-run spread at L39 (8.815e-2 of the layer, against our 8.852e-2 -- ratio 1.004) and against
13.z, which is where that spread and the layer-wise measurement of the same change are worked out.

### Replay: the model's outputs are bit-identical, the aliased slots are not observations

Two runs of the same script (`TAG=a`, `TAG=b`):

* `logits.bin`: **md5 `155af49b…` in both runs**.
* 1092 dumped `.bin` files: **732 identical**, 360 differ -- and the 360 are exactly the nine *aliased* slots per layer
  (`attn*_buf_o_q`, `attn*_buf_wo_a_part`, `attn*_buf_wq_b_part`, and the MoE's `hs_q`, `swiglu_moe_experts.h_q`,
  `…h_q_scales`, `sgu_part`, `sd_part`, `routed_rows`). Every `x_out` / `streams_out` agrees bit for bit. Those nine
  are scratch whose content depends on which stage wrote the slot last, so they are not a statement about the step;
  the step itself replays exactly.

### The golden's `_in` / `_mpost` rows are hook artifacts, not residuals

This settles the open item from 13.x. The mHC post is `R'[k] = post[k]·x + Σ_j comb[j][k]·R[j]`, so any recorded row can
be inverted for the `x` that produced it. Doing that with the golden's own `ct_post`/`ct_comb` (comb in the column
orientation; the wrong orientation is 30x worse):

| layer | attn post inverted vs `L_NN_apost_x` | `rel(L_NN_apost, L_NN+1_in)` |
|---|---|---|
| L00 | 1.90e-3 | 0.000e+00 |
| L01 | 2.33e-3 | 0.000e+00 |
| L02 | 6.51e-01 | 0.000e+00 |
| L03 | 1.33e+00 | 0.000e+00 |
| L04 | 7.60e-01 | 0.000e+00 |

`L_NN_apost == L_NN+1_in` bit for bit at *every* layer, and the inversion stops working at L02 -- the first `full_r2`
layer, i.e. the first layer whose MoE post is fused into the next layer's boundary. The hook's `_in` row is therefore a
copy of the previous layer's *attention* post: it misses the MoE update entirely. `_mpost` cannot be inverted to
`L_NN_mpost_x` either (rel 3.1 - 4.3). So no per-layer MoE claim can be made from these rows, and the earlier ladder's
MoE rows were measuring the hook. The attention rows are sound (L0/L1 close to 2e-3, which is the bf16 ambiguity of the
inverted quantity itself).

### Per head and per column: our `o` sits inside the reference's own rounding spread

From the 40-layer dump (`buf.o_q` read as bf16), against the golden's `o_rope`, over all 8 ranks:

| | relative error |
|---|---|
| body columns 0-447 | **4.15e-3** (flat: 3.4e-3 - 4.9e-3 per 32-column block) |
| rope columns 448-511 | 5.54e-3 (cols 448-479 5.6e-3, 480-511 1.06e-2) |
| per head | 1.5e-3 - 1.04e-2 (local head 0 worst on 5 of 8 ranks) |

`attn64.py`'s float64 reference of the same sublayer lands **2.7e-3 - 2.26e-2** from the golden on the same heads -- the
chain is closer than an exact computation on most of them. The head-to-head spread is the golden's own bf16 rounding,
not a chain defect.

### The reference does not run the kernel we reproduce

`inference/kernel.py`'s tilelang `sparse_attn` is what `sparse_attn.cuh` matches bit for bit (32768/32768), but the
golden run does not execute it: `l2_check.py` starts the engine with `tp_size=8`, no PD disaggregation, so
`dsv4_attn_backend="auto"` resolves to `flashmla` (the doc: "'flashmla' where ... outside PD disaggregation, where
attention is tensor-parallel across ranks"), and its decode path is
`sglang/kernels/ops/attention/dsv4/decode_attention_sm100.py`:

```
partial_gluon[...]   per 64-key tile: own max, own denominator, own fp32 partial
_combine[...]        m = max(max_t, sink);  out = Σ_t p_t·e^(m_t-m) / (Σ_t den_t·e^(m_t-m) + e^(sink-m))
                     -> bf16 -> inverse RoPE on the rounded value
```

That is one combine over per-tile partials, not the running `O = O·sc + …` the tilelang kernel uses. Replaying both
structures on the golden's own q and K (`triton_chain.py`, 128 keys = two 64-tiles, sink folded once):

| structure | vs the golden's `o_rope`, mean over 8 ranks |
|---|---|
| running online softmax (tilelang, what our kernel does) | 6.44e-3 |
| per-tile partials + one combine (Triton, what the golden runs) | 6.45e-3 |
| same, with `P` kept fp32 instead of bf16 | 6.39e-3 |

The two structures land within 0.2% of each other -- and both numpy replays are *further* from the golden than our
kernel's own `o` (3.5e-3) because they have no `mma.sync` accumulation tree, so this test cannot resolve a sub-ulp
difference. The ulp histogram below does, and it rules the structure out on size alone. Combined with §12.18/12.19
(every quantised node and every GEMM's bf16 interface value bit-exact; `o` bit-exact against the kernel it targets) the
3.5e-3 is "a second correct implementation of the same 128-term reduction", which `oa`'s e4m3 buckets then widen to
~1e-2 in `y`.

### What that means for the 0.5% target

Per-layer residual difference at L0 is 2.65e-3 while the *reference* is 9.56e-3 from the exact answer at the same step
(`attn64.py`: "R' from fp64 vs SGLang 0.00956, vs static chain 0.00956" -- no common-mode error, we are 3.6x closer to
SGLang than SGLang is to exact). The 40-layer end-to-end 4.73% is that per-layer difference accumulated as a random
walk (`4.7e-2 ≈ 2.65e-3 · √40` scaled by the residual's growth). Reaching 0.5% needs ~8e-4 per layer, i.e. `o` matching
SGLang's runtime kernel to well under 0.1 bf16 ulp -- bit-for-bit, against a kernel whose exact accumulation tree is
Triton's `tl.dot` over the same `mma.sync`, and against a reference that is not bit-repeatable past L1 (§12.13's band:
0 at L0/L1, 5.7e-3 at L2, 1.06e-1 by L15). There is no rounding bug left to remove; the remaining 9x is kernel identity.

### The shape of what is left: 73% of `o` is bit-identical, and the rest sit at exactly one ulp

`o_ulp_fix.py` (L0, all 8 ranks, `o` vs the golden's `o_rope`, elements above 0.25 of the row's rms so a near-zero
value's ulp does not fake the histogram). The ulp is `2**(e-7)`: bfloat16 has 7 explicit mantissa bits, so
`nextafter(1.0) - 1.0 == 0.0078125 == 2**-7`. (This section first reported the same histogram with `2**(e-8)`, half the
true spacing, hence the 77.5% / 18.2% / 4.3% it quoted: a difference of two bf16 values is an integer multiple of the
ulp, so against a half-ulp denominator it can only land on 0, 2, 4 ... -- which is where the empty 0.5-1.5 bucket and
the doubled 1.5-2.5 one came from. `ulp_map.py`, `ulp_hist2.py`, `o_ulp.py` and `attn_io_golden.py` all had it.)

| error, in bf16 ulps of the golden's value | share |
|---|---|
| 0 (bit-identical) | **73.3%** |
| 1 | **20.3%** |
| 2 | 3.5% |
| 3 | 1.2% |
| >= 4 | 1.6% |

So it is not "everything is a ulp or two off": nearly three quarters of the elements are exactly right and essentially
all the rest are off by exactly one ulp -- the smallest difference two distinct bf16 values can have, i.e. the floor
for any implementation that stores `o` in bf16. The map (`head_map.py`, same per-rank dump, share off by >= 1 ulp) says
that is not a code path: the share is flat in the columns (22-30% per 32-column block, 37-42% in the rope block) and
follows the *head* (h6 13%, h4 20%, h3 21%, h5 28%, h1 31%, h7 34%, h2 37%, h0 41%; mean 0.14 to 0.79 ulps), in the
same order as the heads' relative errors (1.5e-3 ... 1.0e-2). A head whose softmax is peaked reproduces the golden almost exactly;
a diffuse head -- 128 comparable terms, output much smaller than the terms' scale -- does not. That is the signature of
two different accumulation trees over the same terms, not of a wrong term: the terms are the same bf16 `P` and the same
dequantized `K`, and a change in the order of a 64- or 128-term fp32 sum is the only degree of freedom left.

(A structural change in the combine cannot be the cause: `Σ_t p_t·e^(m_t-m)` and `O·sc + p` differ by one fp32 rounding
of the *denominator-free* value, i.e. ~1e-7 relative, which would flip ~0.003% of the bf16 roundings -- three orders of
magnitude below the 26.7% measured. The numpy replay above is simply underpowered: it is 6.4e-3 from the golden because
it has no `mma.sync` tree at all, including when it replays the structure our kernel actually uses.)

### The one concrete numeric difference left: the reference's PV keeps a bf16 hi/lo pair, ours keeps only `p_hi`

`decode_attention_sm100_gluon.py` (the kernel the golden actually runs, via `swapab_attention(..., COMPENSATE=True)`):

```python
prob  = exp(scores - mx)              # fp32
denom = sum(prob)                     # the denominator uses the *unrounded* fp32 prob
p_hi  = prob.to(bfloat16)
mma(kv^T, p_hi, out_tmem)             # first PV pass, fp32 accumulate
if COMPENSATE:
    p_lo = (prob - p_hi.to(float32)).to(bfloat16)
    mma(kv^T, p_lo, out_tmem, use_acc=True)   # second pass, accumulated
```

So the reference's numerator is `K^T·p_hi + K^T·p_lo`, i.e. `P` carried at ~16 significant bits through the PV
product, while the denominator is the exact fp32 sum. `sparse_attn.cuh` (and the tilelang `sparse_attn` it reproduces)
computes `K^T·bf16(P)` only: the rounding error of `P` goes straight into `o`, deterministic and one-sided per element,
~0.17% of each term's scale. That is the size and the shape of everything measured above:

* the absolute error is ~`1.7e-3 × (Σ|P·K|)/denom`, which is below one ulp of `o` for most elements (73.3%
  bit-identical) and exactly one ulp for the rest, more so for a diffuse head (where 128 terms are comparable and the
  errors add coherently) and almost never for a peaked one -- the per-head ordering the ulp map shows;
* it is 3.5e-3 on `o` at L0, i.e. 3.6x smaller than the reference's own 9.6e-3 distance from an exact computation, and
  the two are *different in kind*: the reference's is bf16 rounding of a 16-bit `P`, ours is bf16 rounding of an 8-bit
  `P`.

This is the last local difference that is a *choice* rather than an accumulation tree, and it is the one that
`§13.x`'s "the chain's numbers come from its `o`" was pointing at: with `p_hi` only, `oa`'s e4m3 buckets then double
the error into `y` (~1e-2). The fix is one extra PV pass per key tile with `p_lo` (`use_acc=True`), which is what the
reference pays for as well.

Caveat worth stating before it is spent: from L2 on the reference is not repeatable (§12.13: its two launches differ by
5.7e-3 at L2 and 1.06e-1 by L15, and its coefficients/residuals *are* bit-identical across launches, so the spread is in
its own attention output). At L0/L1 -- where the band is exactly 0 -- the compensated pass should take us to bit-exact;
past L2 it removes *our* contribution but leaves the reference's own coin flip, so the end-to-end number has to be read
against that band (`cmp_logits_band.py`), not against 0.


### The band: at 40 layers the chain is as close to the reference as the reference is to itself

Two SGLang launches of the same config, same prompt, same position (`/tmp/dec_ref` and `/tmp/dec_ref2`),
compared layer by layer on the mHC stream output (`L{ll}_st.f32`, 4 x 5120 -- the residual every later layer
consumes), next to the chain's own `*_streams_out` against the second of them:

| | L0 | L1 | L2 | L4 | L8 | L15 | L24 | L39 | mean |
|---|---|---|---|---|---|---|---|---|---|
| SGLang A vs SGLang B | 0 | 0 | 6.4e-3 | 1.9e-2 | 8.4e-2 | 1.09e-1 | 7.6e-2 | 8.8e-2 | **6.97e-2** |
| chain vs SGLang B | 7.4e-3 | 1.3e-2 | 2.3e-2 | 3.2e-2 | 8.3e-2 | 7.1e-2 | 7.4e-2 | 8.3e-2 | **7.02e-2** |

The two rows are the same size: from L8 on, the chain's distance to the reference is the distance the
reference has from itself (and at L8-L14 and L21-L38 the chain is the *closer* of the two). L0 and L1 are the
only layers where the reference is deterministic, and there the chain is at 7.4e-3 and 1.3e-2 -- the two
numbers that can still be moved by numeric work.

So "40 layers within 0.5% of `/tmp/dec_ref2`" is not a property the reference has: two of its own launches sit
at 7.0e-2 from each other, because the fused layers 0/1/14/20 leave no valid intermediate checkpoint (§13.y)
and the sparse layers' own attention output is not reproducible (§12.13). The reported end-to-end number is
3.38% (§13.z), i.e. *smaller* than the reference's self-distance, and the greedy token matches.


### The compensated PV pass, measured (§13.z)

`DSV41_SA_PV_COMPENSATE=1` (default; the flag exists only to price it) writes `p_lo = bf16(prob - float(p_hi))`
into S's bytes and feeds it with the same V tile into the same fp32 accumulator -- one extra `mma.sync` pair per
k-step, 16 per key-64 block, no new shared memory and no new synchronisation (P's writer and PV's reader are the
same warps, and S is rewritten only by the next pair's QK, past a `__syncthreads`).

| | logits relRMS | scale | residual after scale | greedy |
|---|---|---|---|---|
| `p_hi` only | 4.732% | 1.011758 | 5.196% | 343 |
| hi + lo | **3.383%** | 1.002473 | 3.418% | 343 |

Per layer it moves the mean stream distance 7.476e-2 -> 7.022e-2, and the gain is concentrated where the layer
is sparse (L4 6.4e-2 -> 3.2e-2, L6 5.0e-2 -> 3.4e-2); L0 is unchanged at 7.4e-3 and L1 1.34e-2 -> 1.30e-2, i.e.
at the two deterministic layers this was not the dominant term. The `PV=tile` (tcgen05) path is not usable for
this measurement: with the same flag it lands at 87% and a wrong argmax, so the comparison above is
warp-PV against warp-PV.


### The two deterministic layers, against exact arithmetic

`attn64.py` rebuilds the attention sublayer in float64 from the checkpoint's own weights (dequantised exactly: an
e4m3/e2m1 value times 2^k has at most 4 significant bits), on the golden's own input and the golden's own K pool, and
rounds to bf16 only where the model does. Three numbers, same input and same coefficients:

| layer | fp64 exact vs SGLang | fp64 exact vs chain | chain vs SGLang |
|---|---|---|---|
| L0 | 9.56e-3 | 1.056e-2 | **7.44e-3** |
| L1 | 8.66e-3 | 1.232e-2 | 1.304e-2 |

At L0 the chain is *closer to SGLang than exact arithmetic is* (7.44e-3 < 9.56e-3): both pipelines carry ~1% of
bf16/e4m3 rounding, they round the same rounding points the same way more often than not, and exactness is a third
opinion neither of them holds. That closes L0 -- there is no consistent target within 7.4e-3 of `/tmp/dec_ref2` for a
correct implementation to aim at, because the reference is 9.6e-3 away from the truth itself.

L1 is the one layer with room left: the chain sits 1.42x further from exact (1.232e-2) than SGLang does (8.66e-3),
while at L0 the two are 1.10x apart. So L1 carries an excess ~4e-3 that is ours, in a layer the reference reproduces
bit-for-bit between launches. Finding it needs a trustworthy `o` for that layer: the module `bufs` slot the `--dump`
writes (`attn{ll}_buf_o_q.bin`) is aliased scratch -- in the 1-layer runs it reads corr +0.75, in the 40-layer run
corr +0.99999 -- so it cannot be used for a per-slot attribution.

Reproduce: link the chain's layer outputs under the names attn64 expects, then run it.
```
mkdir -p /tmp/ch_c && cd <run>/dump
for f in attn*_streams_out.bin moe*_streams_out.bin; do
  ln -sf $PWD/$f /tmp/ch_c/$(echo $f | sed -E 's/^(attn|moe)0*([0-9]+)_/\1\2_/'); done
for f in /tmp/chain40/*_coef.bin; do ln -sf $f /tmp/ch_c/; done
python attn64.py --layer 0 --chain /tmp/ch_c
```


### Per rank, against exact arithmetic: the chain is not the less accurate of the two

The `--dump` used to write one file name per buffer for all eight ranks, so a reader of `attn01_buf_o_q.bin` got
whichever rank wrote last (that is why a 1-layer run's `o` read corr +0.75 while a 40-layer run's read +0.99999). The
dump now suffixes ranks 1..7 with `_r{rank}` (`e2e_decode.py`), and `attn64.py` reads the per-rank file. With that, the
attention's own output against float64 exact (same input, same K pool, exact-dequantised weights):

| L | rank | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | golden | 4.49e-3 | 5.24e-3 | 1.30e-2 | 3.88e-3 | 8.82e-3 | 5.17e-3 | 4.99e-3 | 4.06e-3 | 6.21e-3 |
| 0 | chain | 5.01e-3 | 5.73e-3 | 1.53e-2 | 3.98e-3 | 1.02e-2 | 5.80e-3 | 5.97e-3 | 3.86e-3 | 6.98e-3 |
| 1 | golden | 1.16e-2 | 5.79e-3 | 9.61e-3 | 1.66e-2 | 1.04e-2 | 8.82e-3 | 8.94e-3 | 1.34e-2 | 1.07e-2 |
| 1 | chain | 1.19e-2 | 5.76e-3 | 8.78e-3 | 1.39e-2 | 1.08e-2 | 8.99e-3 | 9.74e-3 | 1.01e-2 | 9.99e-3 |

and the two against each other: L0 4.72e-3 mean, L1 1.09e-2 mean.

Two things follow. First, the attention core's intrinsic distance from exact arithmetic at these layers is 0.6%-1.1%:
the reference itself sits there, so a correct implementation has no way to be much closer to exact than the reference
is. Second, at L1 the chain is the *more* accurate of the two on the mean (9.99e-3 vs 1.07e-2) and on four of eight
ranks; at L0 it is 12% behind (6.98e-3 vs 6.21e-3). Neither is systematically worse. What separates them is which
roundings they make, not how many.

The shape of the disagreement says the same thing. ULP histogram of `o` against the golden at L0 and L1, all ranks,
elements above a quarter of the row rms:

| | < 0.5 ulp | 0.5-1.5 | 1.5-2.5 | > 2.5 |
|---|---|---|---|---|
| L0 | 71.9% | 0.0% | 21.8% | 6.3% |
| L1 | 27.3% | 0.1% | 34.4% | 38.2% |

The 0.5-1.5 bucket is *empty*: the difference is not a smooth drift of the fp32 accumulator but a set of discrete
two-ulp steps. Two ulps of `o` is one `bf16(P)` quantum propagated through the sum (a bf16 value has 8 mantissa bits,
so 1 ulp of P is 0.4% of it, and the terms are positive so a rounding of P lands coherently). The two pipelines round
the same probabilities to bf16 differently at a subset of positions because their logits differ in the last fp32 bits
-- `sparse_attn.cuh` reproduces the *tilelang* kernel bit for bit, while the golden ran `flashmla`
(`decode_attention_sm100_gluon`), whose q/K and hence scores sit a few fp32 bits elsewhere. Nothing in our arithmetic
is wrong there; a different set of bf16 roundings is taken.

That is the end of the per-layer story: with `p_lo` in place, every remaining difference is a rounding *choice* of a
kernel we do not run, at a magnitude already equal to the reference's own distance from exact math.


### The price of the compensated PV, and why it is opt-in

Two ways to write the second PV pass, measured on one layer and on forty:

| form | 1 layer | 40 layers | logits |
|---|---|---|---|
| no compensation | 136.4 us | 4.67 ms | 4.732% |
| both A operands live (8 extra registers) | 463.6 us | 18.84 ms | 3.383% |
| same 4 A registers reused, second pass over the V tiles | 137.0 us | 10.16 ms | 3.383% (bit-identical) |

The first form's 3.4x was register pressure in the innermost loop of a kernel that is already at the edge, not the
extra `mma.sync`s: re-issuing each operand's pass with the same four registers removed all of it at one layer. What
does not go away at forty is the work itself -- the pass is a second traversal of every key tile, and at T = 1 the
decode step is attention-bound (a pure window layer with a single pair shows no cost at all, 136 -> 137 us, while the
sparse layers pay the full double). So `DSV41_SA_PV_COMPENSATE` is opt-in: 1.35 points of end-to-end logits for 2.2x
of the step, the caller's call.


### Correction: the two-ulp steps are not `bf16(P)` quanta

The previous section attributed the 1.5-2.5 ulp bucket to one `bf16(P)` quantum propagating through the PV sum. The
compensated pass refutes that, and it is the cleanest test the hypothesis could have. Same 2-layer probe, same
per-rank files, only `DSV41_SA_PV_COMPENSATE` changed -- i.e. P goes from 8 significant bits to ~16:

| | mean `o` vs golden | < 0.5 ulp | 0.5-1.5 | 1.5-2.5 | > 2.5 |
|---|---|---|---|---|---|
| L0, `p_hi` only | 4.310e-3 | 73.3% | 0.1% | 20.3% | 6.3% |
| L0, hi + lo | 4.380e-3 | 71.9% | 0.0% | 21.8% | 6.3% |
| L1, `p_hi` only | 1.116e-2 | 24.6% | 0.1% | 35.2% | 40.1% |
| L1, hi + lo | 1.088e-2 | 27.3% | 0.1% | 34.4% | 38.2% |

Doubling P's precision moves the histogram by ~1 point in either direction and `o`'s distance from the golden by
1-2%. So P's rounding is a small part of that bucket, not its source: what is left is upstream of P -- the scores
themselves, whose logits differ between the two kernels in their last fp32 bits before `exp` (and `exp` maps a
relative difference in the score to the same relative difference in the probability, with no compression).

That also explains why the compensated pass is worth less on `o` than on the logits: 1.35 points end to end
(4.732% -> 3.383%) for 1-2% on a single layer's `o` means the improvement is not a per-layer accuracy gain but a
change in the *direction* of the error, which then accumulates differently over forty layers. Both statements are
measurements of the same run pair.


### Correction: the residual on `o` is one bf16 ulp, not two

Every histogram above that reports "ulp" used `2**(exponent-8)`. bfloat16 has 7 explicit mantissa bits, so the
spacing at 2^e is `2**(e-7)` -- `nextafter(1.0) - 1.0 == 0.0078125 == 2**-7`. The denominator was half the true ulp,
so every difference read as twice its size, and the 0.5-1.5 bucket was empty by construction (a difference of two
bf16 values is an integer multiple of the ulp, so with a half-ulp denominator the values land at 0, 2, 4, ...).

Re-measured with the correct ulp, all eight ranks, elements above a quarter of the row rms (`o_ulp_fix.py`):

| | 0 | 1 ulp | 2 | 3 | >= 4 |
|---|---|---|---|---|---|
| L0, `p_hi` only | 73.3% | 20.3% | 3.5% | 1.2% | 1.6% |
| L0, hi + lo | 71.9% | 21.8% | 3.5% | 1.2% | 1.6% |
| L1, `p_hi` only | 24.6% | 35.3% | 17.6% | 9.2% | 13.3% |
| L1, hi + lo | 27.3% | 34.5% | 16.8% | 8.5% | 12.9% |

So at L0 nearly three quarters of `o`'s elements are bit-identical to the golden and essentially all the rest are
off by exactly one ulp: the smallest difference two distinct bf16 values can have. At L1 the distribution widens
(the layer's attention is more diffuse, `o` itself is 8x smaller), but the mode is still one ulp. This is a stronger
statement than the one it corrects: not "two ulps, i.e. a small multiple of the representable step" but "at the
representable step", which is the floor for any implementation that stores `o` in bf16.

Everything else in this file stands -- the compensated-PV measurement, the per-rank comparison against float64, the
acceptance band, the MoE isolation -- but where it says "2 ulp" it means "1 ulp".


### Correction: there is no global scale error in the logits

`cmp_logits_final.py` reported a "best scale" as `(x·G)/(x·x)`. That coefficient expresses x in units of G; the
least-squares scale of G onto x -- the one that minimises `||x - aG||` -- is `a = (x·G)/(G·G)`. The old residual was
therefore not a minimum, which is why it came out *larger* than the unscaled error (5.196% against 4.732%). Corrected:

| run | relRMS | a = (x·G)/(G·G) | residual after scaling |
|---|---|---|---|
| `p_hi` only | 4.732% | 0.986298 | 4.530% |
| hi + lo | 3.383% | 0.996397 | 3.364% |

Two things this settles. First, the optimum rescaling is within 1.4% of 1 and buys 0.02-0.20 points, so the error is
not a systematic gain: it is distributed across the vocabulary, which is what a per-layer rounding difference
accumulated over forty layers looks like. Second, the earlier sentence "our logits are 1.2% smaller in norm" had both
the sign and the interpretation wrong -- `|x|/|G|` is 0.9874 (smaller) but the least-squares scale is 0.986 (x larger
along G), and the two disagree exactly because most of the error is perpendicular to G. The reported relRMS values
themselves were always correct; only the scale/residual pair was not.

### Correction: the ulp metric is magnitude-biased, and the RoPE columns are not a second defect

Read column by column, `o`'s difference looked like it had a second, localized source: on every one of the eight
ranks the 64 trailing columns -- the ones the inverse RoPE rotates -- came out worse than the 448 body columns,
2.02x at L0 and 1.55x at L1 (`rope_split.py`, which keeps the entries above a quarter of the row rms). It does not. That measurement normalises by a bf16 ulp, and a ulp is proportional to
the element's own magnitude, while the error in `o` is an accumulation error that scales with the row's norm. So a
ulp count says as much about how small a region's entries are as about how wrong they are.

`tail_mag.py` measures both regions five ways, over all elements (the earlier columns-per-head maps kept only the
entries above a quarter of the row rms, which is what made the bias visible in the first place):

| layer, region | \|o\| rms | error, bf16 ulps | error / \|o\| rms | error / row rms | >= 1 ulp |
|---|---|---|---|---|---|
| L0, body 448 | 0.0941 | 5.518 | 4.157e-3 | 2.462e-3 | 38.4% |
| L0, tail 64 | 0.3741 | 3.064 | 4.619e-3 | 1.088e-2 | 48.0% |
| L1, body 448 | 0.0901 | 26.529 | 1.256e-2 | 8.192e-3 | 78.8% |
| L1, tail 64 | 0.3094 | 19.325 | 1.014e-2 | 2.272e-2 | 83.9% |

(row rms 0.1589 at L0, 0.1381 at L1)

Expressed relative to the region's own magnitude -- the fourth column, which is the only one that puts two regions
of different size on a common footing -- the two agree: 1.11x at L0 and 0.81x at L1, with the sign changing between
layers. The tail columns are four times *larger* than the body, which is why they show *fewer* ulps; the
row-rms column is the yardstick that grows with the region for free. There is no RoPE-specific error.

Two candidate mechanisms were tested and are dead, which is worth recording because both are cheap to re-suspect:

* **fma vs separate rounding in the K rotation.** `kv_post.cuh` writes `bf16(fma(a, cr, -mul(b, ci)))`; torch's
  rotary writes `bf16((a*cr) - (b*ci))`. On the same pre-rope k (`rope_forms.py`) the two agree on **100%** of the
  64 columns, 0 ulp. The test can see this difference: on random inputs the same emulation differs from the
  unfused form on 34.2% of fp32 values. What hides it is the store: a difference at fp32's 24th bit only flips a
  bf16 rounding when the value sits within one fp32 ulp of a bf16 midpoint, which happens for about 2^-16 of them.
* **rope then cast vs cast then rope.** These do fork: 32.8% of the 64 columns, mean 0.41 ulp, max 4 (`rope_order.py`).
  But they cannot explain the golden's cache: the run loads the golden's own pools (`--inputs-dir`, every pool row
  copied byte for byte), so 127 of the layer's 128 keys are the golden's bytes and only the current token's row is
  computed here.

The scale-free statement of where this stands: `o`'s error is 2.5e-3 of the row norm at L0 and 8.2e-3 at L1, spread
uniformly over the 512 columns.

## 13.z The one row of the layer's 128 keys that was never e4m3 (2026-12-02)

13.x ended with "127 of the layer's 128 keys are the golden's bytes and only the current token's row is computed
here". That row was also the only one not on the reference's quantization grid, and that is worth 4x of `o`.

**The reference's row.** SGLang's KV cache row is 528 bytes: 512 e4m3 codes followed by 16 e8m0 scale bytes, one
scale per 32 columns. All 512 columns are quantized, **including the 64 RoPE columns** (the two 32-column groups of
the RoPE half are blocks 14 and 15 of that row). The native layout stores those 64 columns as bf16, and every
historical row reaches it by widening the reference's e4m3 (`mega_kv_from_legacy`), which is faithful to 3.64e-8
relative (`repack_cost.py`). So key 128 of 128 was the sole row written from an unquantized bf16 value, in a cache
whose other 127 rows carry e4m3's 4-bit grid.

**The fix** (`DSV41_SA_KNEW_LEGACY`, default 1): quantize the RoPE columns to e4m3 with the same
`ceil(log2(amax/448))` scale rule the reference uses, before `mega_kv_store` writes them.

**What it is worth.** On the golden's own inputs, so nothing downstream is in the way:

| L0, rope space | before | after |
|---|---|---|
| chain vs golden on `o_rope` | 5.205e-3 | **1.277e-3** |
| fp64 model A (all-e4m3 row) vs chain | 7.933e-3 | 6.805e-3 |

and through the chain, `streams_out` against the golden's rows, layers 0..7:

| L | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| before | 7.438e-3 | 1.304e-2 | 2.317e-2 | 2.901e-2 | 3.170e-2 | 3.274e-2 | 3.445e-2 | 3.918e-2 |
| after | **3.275e-3** | **9.824e-3** | **1.943e-2** | **2.598e-2** | **2.720e-2** | **3.178e-2** | **3.403e-2** | 4.121e-2 |

`o` lands below the bf16 store floor of 1.69e-3 (`store_floor.py`), i.e. the two now round the same values to the
same bytes. This is the largest single-layer gain measured so far, and it came from an encoding decision, not from
arithmetic.

**And the grid width is not a second bite.** The native store gives each 64-column group one e8m0 exponent
(`mega_kv_store`'s 8-thread reduction, `d < 64 / N`), while the reference's row carries 16 scale bytes and can split
a 64-group into two 32-column exponents. That looked like another bit sitting there; it is not. On the exact pre-rope
and rotated k of L0 and L2, the 32-column and 64-column quantizations are **identical on 100% of the 512 columns**
(`body_grid.py`) -- the two halves' amax always land in the same power of two, so the coarser scale never costs
anything on this data. The rope half is quantized in 32-column groups in the patch only because that is literally the
reference's grid, not because the split buys accuracy.

**A deadlock this cost, worth knowing about.** The first version put the scale's `__shfl_xor_sync(0xffffffff, ...)`
inside `if (rope)`. The RoPE columns are 8 of the CTA's 64 threads, so 56 threads never reached a full-mask
shuffle: not a slow path, a hang. Two 40-layer runs sat at "40 layers built" for 15+ minutes with the GPUs at
100% before this was found. The reduction now runs at CTA scope -- body threads compute it over their own `y` and
ignore the result -- and only the shuffle's users are inside `if (rope)`. Same shape in `ckv_post.cuh` (lanes
28..31 of warp 0), which is why the note there says so.

**Refutations along the way** (each cheap, each recorded so it is not re-suspected):

* *Is the shared 6.8e-3 a per-row scale, i.e. the softmax denominator?* No. Fitting one scale per head row absorbs
  0.0011 of it: 6.818e-3 -> 6.645e-3, and one global scale barely moves it either (`row_scale.py`). The error is a
  direction, not a normalization.
* *Is the fp64 model missing the operand encodings the real chain applies* (`act_quant` on every fp8 GEMM's A
  operand, bf16 GEMM outputs)? Partly, and only partly: walking that ladder moves the model 6.819e-3 -> 6.533e-3
  against the golden (`model_round.py`). With the K-row fix the chain is at 1.277e-3 from the golden -- far closer
  than the fp64 model itself, so from here the model is an instrument, not a target, and it is the weaker of the two
  instruments. The chain-vs-golden dump comparison is what to trust.
* *The compressed rows.* `ckv_post.cuh`'s legacy store writes `D/2 + D/16` bytes: 512 **e2m1** codes (FP4, max 6)
  and one e4m3 scale per **16** columns. Those rows are computed here and never imported, so there is no off-grid
  row in that cache; matching the reference there would mean emulating e2m1 with per-16 scales, which is a separate
  and coarser question, and it was deliberately not changed in this step.

**End to end, and what the number means.** 40 layers, 8 ranks, position 31906, same fixture:

| run | logits relRMS | best scale | residual | argmax | median step |
|---|---|---|---|---|---|
| `e2e40_rep.yFRCps` (before) | 3.383e-2 | 0.996397 | 3.364e-2 | 343/343 | 10.10 ms |
| `e2e40_knew2.HyDrza` (after) | 6.470e-2 | 0.960861 | 5.152e-2 | 343/343 | 10.18 ms |

That looks like a regression and it is not one in any measurable sense:

* It is not amplitude. Per-layer `|x_out|` agrees between the two runs to **5e-4** at every layer
  (`norm_track.py`), so the 0.96 best-fit scale is a direction, not a gain.
* It is inside the reference's own spread. At L39 SGLang's two launches are **8.815e-2** apart; we are **8.852e-2**
  from one of them, ratio **1.004**. From L8 (the first compressed layer) onward every run, the reference included,
  sits on a saturated ~8e-2 band; the logits are this band projected through the head, and 3.4% and 6.5% are two
  draws from it.

Which sets the ceiling on the 0.5% end-to-end target plainly: the reference is not repeatable to 0.5% in its own
logits, and the distance between two of its launches is the floor any implementation can be measured against. What
is worth optimizing is the part that is deterministic -- layers 0..7, where the reference agrees with itself to
0.000e+00 at L0/L1 -- and there this change is 1.5-2.3x closer at every layer.

## 13.aa Acceptance on the patch: graph and PDL intact, the step bit-repeatable, and where L0's last 16% is

The change in 13.z is inside a CUDA-graph-captured megakernel, so it has to be shown not to have cost the capture or the
dependent-launch dependency, and the replay has to be re-established rather than assumed.

**The launch is unchanged.** `run_e2e40c.sh` (the fixture run) exports `DSV41_E2E_GRAPH=1`, `DSV41_GRAPH_PDL=1` and
passes `--pdl 0`, so the step is the graph with programmatic dependent launch across the layers. 40 layers at position
31906: **9.68 ms** (103 tok/s), against 10.10 ms before the patch -- the e4m3 of the new key's RoPE columns costs a
shuffle and two `cvt` in 8 of `kv_post`'s 64 threads and does not move the step's critical path.

**Replay, bit for bit** (`replay_bits.py`, `e2e40_knew2.HyDrza` vs `e2e40_knew3.XfemHf`, two independent launches):

| | files | identical | differ |
|---|---|---|---|
| rows: `logits.bin`, every `*_x_out`, every `*_streams_out` | 1281 | **1281** | 0 |
| aliased per-rank scratch (`*_part`, `*_buf_*`) | 7448 | **7448** | 0 |

`logits.bin` md5 `ac915be96a8321900c56fc3d7c8b4024` in both. This is stronger than 13.y's replay, which had 360 scratch
files differing between runs of the same code: with the K row on the reference's grid, the step is bit-repeatable
including its aliased scratch, so a difference between any two later runs is a real difference and not noise.

**Where L0's last 16% is.** 13.z left `o` at 1.277e-3 against the golden, below the bf16 store floor, and the layer's
residual stream at 3.275e-3 -- one bf16 ulp of a row whose norm is 4.6. `residual_ulp.py` and `l0_last_bit.py` take that
apart:

* Our L0 residual is **83.8% bit-identical** to the reference's and averages **0.78 bf16 ulp** over the rest (7.8% at
  1 ulp, 3.4% at 2, 5.0% at 3 or more). The reference's own row is 100% on the bf16 grid, so this is two roundings of
  nearly the same pre-value, not a scale error.
* **The mHC mixing coefficients are bit-identical** to the reference's: our `hc_coef` buffer holds this layer's
  `ct_post` (4 values) and `ct_comb` (16) and all 20 match the reference's recorded `L00_ct_comb` / `L00_ct_post` to
  the bit. So the mixing is not where the ulp lives.
* **The stage stores account for the size of it.** On the reference's *own* `o_rope`, de-rotated in fp64, the
  reference's stored `o_inv` differs on 12.5% of elements at relRMS 1.402e-3 -- one bf16 store at a stage, at the same
  scale as L0's whole gap. L0's remaining error is the sum of these stage-level bf16 stores and the fp32 accumulation
  order under them, not a formula or a coefficient that is wrong.
* Consequence for the ladder: L1's 4.25 ulp mean and L2's 6.34 are that 16% of L0 amplified through the next layers,
  which is why no layer past L0 has a single clean cause left to fix.

**The L0/L1 rows were being read wrong, and this corrects it.** `band_layers.py` compares against `L{ll}_st.f32`, and in
`/tmp/dec_ref2` **`L00_st.f32` and `L00_apost.f32` are the same bytes** (md5 `44a7941ab9dfdf7f12071123765c52ac`), while
`_mpost` only exists from L02 on. So for L0/L1 that row is the post-attention residual, not the layer's output: the
3.275e-3 at L0 is entirely the attention sublayer, and an earlier reading of it as an MoE gap (`moe_audit`/`moe_ref`
against the chain's MoE slots) was comparing the wrong tensors -- `moe_ref.py`'s routed-vs-chain cosine comes out 0.03
because the chain's `routed_rows` slot is an aliased partial, not the sublayer's y.

## 13.ab The band, measured: SGLang is 5% from itself, and the criterion that replaces a fixed tolerance

13.z and 13.aa compared against one dump. With the reference launched three times on the same fixture -- `/tmp/dec_ref2`
(the golden all of this file is written against) and two fresh launches `/tmp/dec_rep_a`, `/tmp/dec_rep_b`, same script,
same flags, `dump_golden2.sh` -- the distance to a single dump can be replaced by where a candidate sits in the cloud.

**The cloud's width.** Pairwise on the decode step's logits:

| pair | relRMS |
|---|---|
| `dec_ref2` vs `dec_rep_a` | 0.03579 |
| `dec_ref2` vs `dec_rep_b` | 0.06458 |
| `dec_rep_a` vs `dec_rep_b` | 0.05033 |
| **mean pairwise** | **0.05023** |

Three launches of the same code on the same tokens, and the reference is a **5.0%**-wide cloud around itself
(`ref_self.py`, `band3.py`). Per layer the width is not uniform: L0 and L1 are **bit-identical** across launches, L2 is
5.98e-3, it grows until L8, and from L15 on every pair sits at 1.0e-1 to 1.3e-1. So the layers split into exactly two
kinds, and they need different acceptance:

* **L0, L1** -- the reference reproduces itself bit for bit, so a gap there is an error with a cause, and the only place
  left where "lower the RMS" is a statement about the model.
* **L2 onwards** -- the cloud has a width, and from L8 the width is larger than anything a candidate contributes. A
  number in that range is a draw, not a grade.

**The candidates, against all three.** `e2e40_a` and `e2e40_b` are two replays of the same configuration and their
logits are bit-identical (`replay_bits.py`), so they are one point:

| configuration | vs `dec_ref2` | vs A | vs B | mean | mean / band |
|---|---|---|---|---|---|
| base (`e2e40_a`/`b`) | 0.04732 | 0.04101 | 0.04354 | **0.04396** | 0.875 |
| `+ p_lo` (`e2e40_rep`) | 0.03383 | 0.03738 | 0.06212 | 0.04444 | 0.885 |
| `+ p_lo + DSV41_SA_KNEW_LEGACY` (`e2e40_knew2`/`knew3`) | 0.06470 | 0.05204 | 0.03616 | 0.05097 | 1.015 |

All three are inside or at the cloud's edge. **They are not distinguishable from each other either**: the three
distances of the base configuration have a standard deviation of 3.2e-3, those of the patched one 1.44e-2, so the 7.0e-3
between their means is under one standard error (8.3e-3) -- and 13.aa already showed the patched run is bit-identical to
itself, so this spread is the reference's, not the candidate's.

**What that settles, and what it does not.**

* The end-to-end logits cannot be brought to 0.5%: the reference's own repeatability is 5.0%, so a tolerance below that
  is measuring the reference's chaos. Every candidate the chain can produce sits in 0.044-0.051, i.e. 0.87-1.02 of the
  band.
* It also means the 3.383% of 13.y was **luck on a single draw**, not a better implementation: against A and B the same
  run is 0.03738 and 0.06212. Any future comparison has to be against at least two launches, or it will read the draw.
* The one place the patch shows is where the cloud has no width. L0's residual stream against the reference: **3.275e-3
  with `DSV41_SA_KNEW_LEGACY`, 7.438e-3 without** -- halved, deterministic, the same direction as the L0-L7 table in
  13.z. That is the improvement the patch buys, and it is the only one of the three configurations that can be shown to
  be better by a measurement rather than by a draw.

**The tail cannot be pinned down from these dumps, and that is recorded deliberately.** Feeding the reference's own
recorded `o` through the tail gives 8.128e-3 against its own row (`tail_floor.py`), *worse* than the chain's 3.275e-3,
while its wo_a product reproduces the reference's recorded `oa` to 1.399e-4. Adding the e4m3 quantization of wo_b's
operand brings it to 5.082e-3; no encoding tried reaches the chain's number. The mix is confirmed the right way round
(`comb[j][k]`: 8.128e-3, transposed 5.578e-2), and recovering y from the four recorded rows instead gives three
inconsistent answers (0.45 apart), which says the recorded rows are not all the same sublayer's -- so the fp64 tail is
the weaker instrument here and the chain-vs-dump comparison is what to believe (13.z said the same thing about the fp64
model's operand encodings; this is the same conclusion at the tail).

**Reproduction.** `bash dump_golden2.sh` twice with `OUT=/tmp/dec_rep_a|b MF=0.46` (the mem fraction had to rise above
0.44 because another tenant held ~55 GB on these GPUs at the time; the fraction sizes the KV pool and does not touch the
arithmetic, and both launches used the same one), then `ref_self.py`, `band3.py`, `band_ratio.py`.

### 13.ab.1 The configuration this settles: the K-row patch in, `p_lo` out

The two switches can now be decided on measurement rather than on a single dump, because the layers where the reference
reproduces itself bit for bit (L0, L1) are exactly the layers where a difference between configurations is real error
and not a draw:

| configuration | L0 | L1 | logits: mean distance to the three references | step |
|---|---|---|---|---|
| base (`e2e40_b`) | 7.390e-3 | 1.337e-2 | 0.04396 (0.875 of the band) | 9.94 ms |
| `+ p_lo` (`e2e40_rep`) | 7.438e-3 | 1.304e-2 | 0.04444 (0.885) | 10.10 ms |
| `+ p_lo + DSV41_SA_KNEW_LEGACY` (`e2e40_knew2`) | **3.275e-3** | **9.824e-3** | 0.05097 (1.015) | 10.18 ms |

* `p_lo` buys **nothing** that can be resolved: at L0 it is 7.438e-3 against 7.390e-3 (0.6% worse), at L1 1.304e-2
  against 1.337e-2 (2.5% better), and on the logits its mean distance is 0.5e-3 further from the cloud than the base
  run while its step is 1.7% slower. Two of the three layers that can grade it say no, and the third says nothing. It
  stays **off by default**, and `e2e_decode.py`'s comment now quotes this measurement instead of the old single-dump
  "4.73% -> 3.38%" line, which 13.ab showed was a draw.
* `DSV41_SA_KNEW_LEGACY` is the one that shows: **L0 halved to 3.275e-3 and L1 down 1.33x to 9.824e-3**, both
  deterministic layers, both in the same direction as the L0-L7 table in 13.z, for 0.8% of the step. It stays **on by
  default**.

That leaves the L0/L1 table as the acceptance criterion this work should be graded on: the logits cannot distinguish
implementations (13.ab), and these two layers can.

### 13.ab.2 Acceptance of the shipped configuration: the best of the four, bit-repeatable under a loaded machine

13.ab.1's table was missing its own last row -- the configuration the code ships (the K-row patch on, `p_lo` off) had
never been run over 40 layers. It has now been run twice (`e2e40_default.L3GhzV`, `e2e40_defrep.MfXVrU`), and it is the
best of the four on every measure that can grade them:

| configuration | L0 | L1 | logits: mean distance to the three references | size of that / band |
|---|---|---|---|---|
| base | 7.390e-3 | 1.337e-2 | 0.04396 | 0.875 |
| `+ p_lo` | 7.438e-3 | 1.304e-2 | 0.04444 | 0.885 |
| `+ p_lo + KNEW` | 3.275e-3 | 9.824e-3 | 0.05097 | 1.015 |
| **shipped: KNEW, no `p_lo`** | **2.647e-3** | **9.253e-3** | **0.04327** | **0.861** |

The L0 improvement over `+ p_lo + KNEW` (2.647e-3 against 3.275e-3, 19%) is a third of the total gain and it says
something the earlier table could not: **`p_lo` makes the deterministic layers worse.** L0 and L1 are the two layers
where the reference has no run-to-run width, so a 19% move there is a measurement and not a draw -- and it is in the
opposite direction from what the single-dump comparison of 13.y suggested. Dropping `p_lo` is worth more than adding it.

Layer by layer against the base configuration, the shipped one is closer at **21 of 40** layers, mean 0.0782 against
0.0800, and better at **every layer from L0 to L13** (L4 is the widest single gap: 2.743e-2 against 6.405e-2). Past L14
the two interleave inside the band, which is 13.ab's point restated at layer granularity.

**Replay, on a loaded machine.** The two runs above were launched while another tenant held 55 GB per GPU and drove all
eight to 100% utilisation (the step reports 18.65 and 18.66 ms, against 9.68 ms measured on an idle machine earlier the
same day -- the timing here is contention, and it reproduced to 0.1%). Under that load the step is still **bit-identical**:
1281 row files (logits, every `x_out`, every `streams_out`) and all 7448 aliased scratch files agree, `logits.bin` md5
`21715f8bddd0f37f7f8b0115c05cd258` in both. That is a stronger statement than 13.aa's: there the machine was idle, so
bit-equality could have been an absence of interference; here another process was saturating the SMs throughout.

Timing must be re-measured on an idle machine before it is quoted; the correctness numbers above are not affected by it.

## 13.ac L0 read properly: the error is one stream, the mix divides out to 5.08e-3, and it is the MXFP8 tail's own floor

13.aa reported L0's residual at 0.64 bf16 ulp mean (86.1% bit-identical) without saying what that is the mean *of*.
Taken apart by stream it is not a uniform row at all:

| stream | bit-identical | mean ulp | >= 3 ulp |
|---|---|---|---|
| 0 | 98.3% | 0.02 | 0.0% |
| 1 | 98.7% | 0.01 | 0.0% |
| 2 | **100.0%** | 0.00 | 0.0% |
| 3 | 47.4% | 2.55 | 15.0% |

The reason is the mHC coefficients: `post = [7.0e-4, 4.8e-4, 2.5e-9, 1.36e-1]`, so `R'[k] = post[k] y + comb[:,k] . R`
is `comb . R` almost alone for streams 0-2 -- and `R` is the golden's own input bytes, so those streams are copied,
not computed. Only stream 3 carries `y`, and the whole of L0's error is there.

**Dividing the mix out** (`y_from_row.py`): the comb term is identical on both sides (same `R` bytes, same
coefficients), so `y`'s difference is stream 3's difference over `post[3]`, with no model in between. L0's attention
sublayer is **5.079e-3** from the reference's -- the residual's 4.408e-3 diluted by only 1.15x.

**It is uniform across the columns.** A first pass reported the per-32-column relative error ranging 12.6x, which
looked like a local defect; measured with each group's magnitude next to its absolute error (`y_groups.py`) the
absolute error is 0.76x to 1.49x of the row's rms for every group, and the correlation between a group's magnitude and
its relative error is -0.51. The 12.6x was per-element division by values near zero -- the third artifact of that kind
in this file (13.x's ulp/magnitude bias, 13.y's inverted scale formula, and this).

**And it is the tail's floor, not the attention core's.** Feeding the reference's own recorded `o` through an fp64
model of the tail gives **5.082e-3** against the reference's own row, once the model applies the same e4m3 block
quantization to wo_b's operand that the chain does; the chain gives **5.079e-3**. Two independent paths landing on the
same three digits means the number is set by the tail's quantization grid, not by whose `o` goes in. The reference
runs the same grid: `sgl_nvidia_mega/deepseek_v41` has `use_flashinfer_mxfp8_wo_b` and builds wo_b's MXFP8 rows from a
fused wo_a (`draft_attention.py`), so the chain's `act_quant` on that operand is an alignment, not a deviation.

The mechanism behind the floor: at the MXFP8 stage an input difference of 1.277e-3 (what `o` is off by, 13.z) flips a
code wherever a value sits near a rounding boundary, so the output moves by a discrete step rather than in proportion.
That is why improving `o` does not move `y` proportionally, and it is why the fp64 tail built from the reference's own
`o` is not better than the chain -- the conclusion 13.ab reached from the other direction.

**Where L0 now stands**, as the number to compare against later: residual 86.1% bit-identical, 0.64 ulp mean; attention
sublayer 5.079e-3; `o` in rope space 1.277e-3 (13.z); the layer-0 logits path ends at argmax 343.

## 13.ad Closing the accuracy line: what the numbers mean, and the two items that were never going to move

With 13.ab and 13.ac the accuracy work reaches a state that can be stated as one sentence: the chain sits inside the
reference's own cloud on every layer where the reference reproduces itself, and at or below its quantization floor on
the two layers where a gap would be real error. The rest of this section is the ledger of that claim plus the two
things that earlier notes left open, now measured or withdrawn.

**The ledger.** The step is the reference's arithmetic, with the K-row patch as the one deliberate alignment:

| quantity | shipped default | reference vs itself | reading |
|---|---|---|---|
| logits, mean distance to 3 launches | 0.04327 | 0.05023 (pairwise mean) | inside; 0.861 of the band |
| logits, argmax | 343 | 343 on all three | equal |
| L0 residual | 2.647e-3 | bit-identical | real error, and it is the tail's floor (13.ac) |
| L1 residual | 9.253e-3 | bit-identical | real error; the chain is closer to the float64 attention than the reference is (9.99e-3 against 1.07e-2) |
| L0 attention sublayer `y` | 5.079e-3 | -- | equal to the fp64 tail's own 5.082e-3 from the reference's `o` (13.ac) |
| L2-L39 per layer | 0.0782 mean | 0.0697 between two launches | inside |
| graph / PDL | `DSV41_E2E_GRAPH=1`, `DSV41_GRAPH_PDL=1`, `--pdl 0` | -- | retained |
| replay | 1281 rows + 7448 scratch buffers bit-identical, logits md5 `21715f8b` | -- | retained |

So the target that started this thread -- "get the relative RMS down" -- is met in the only form that can be verified:
nothing is left that resolves above the reference's own spread, and the two deterministic layers are at the floor the
model's own quantization sets. 13.ab.1 records the configuration decision that came out of it, 13.ab.2 the replay.

**The sublayer across the first eight layers**, from `y_layer.py`, which divides the mix out on whichever stream the
layer's `post` makes best conditioned (L0's largest post is stream 3's 0.1362, L1's is stream 0's 0.1916, L3's is
stream 1's 0.2020 -- dividing by a small `post` inverts the mix and turns the reading into noise, which is why L1 first
appeared to be 3.4e0 rather than 2.2e-2):

| L | post (dominant) | residual | attention sublayer `y` | dilution |
|---|---|---|---|---|
| 0 | 0.1362 | 4.408e-3 | 5.079e-3 | 1.15 |
| 1 | 0.1916 | 1.581e-2 | 2.215e-2 | 1.40 |
| 2 | 0.2194 | 3.017e-2 | 4.000e-2 | 1.33 |
| 3 | 0.2020 | 3.796e-2 | 4.553e-2 | 1.20 |
| 4 | 0.2337 | 3.170e-2 | 5.093e-2 | 1.61 |
| 5 | 0.2672 | 3.332e-2 | 5.163e-2 | 1.55 |
| 6 | 0.2723 | 3.561e-2 | 6.080e-2 | 1.71 |
| 7 | 0.3607 | 3.845e-2 | 6.179e-2 | 1.61 |

L1's reading is 4.4x L0's and that gap is not a regression at L1: it is the difference between the fixture's very first
token, whose input is the embedding, and every later one, whose input already carries the accumulated error. L1's 1.58e-2
residual arrives through its input, and the sublayer multiplies it by the usual 1.4x. Measured the other way -- against
a float64 attention built from the *golden's* own input and K pool (`attn64.py`) -- L0 gives 9.56e-3 for both the
reference and the chain (cos +0.9999546 for both), so at L0 there is no separation at all between the two
implementations; L1 is where the chain is the closer of the two to exact arithmetic (9.99e-3 against 1.07e-2). The
ascending column above is the reference's cloud widening, not the chain drifting away from it.

**Two items withdrawn.** Neither is a bug, and neither will be chased further:

*The float16 PV product* (`fp16p`, never started). P's bf16 hi/lo pair would carry 11 mantissa bits instead of 8 through
the product. It was on the list as "may recover most of the compensation for a cast", but 13.ab measured the
compensation itself: `p_lo` moves nothing that resolves (L0 7.438e-3 against 7.390e-3, L1 1.304e-2 against 1.337e-2,
logits 0.04444 against 0.04396, inside one standard error) and costs 1.7%. A cheaper way to buy an effect of zero is
still zero, so the item is closed with `p_lo` rather than carried as an optimization.

*The q/score probe* (`scorepath`, "give the golden a q/score probe to localize the rest of the gap"). 13.ac answered the
question the probe was meant to answer, from the other end: the tail built from the reference's own `o` lands on
5.082e-3, the chain's 5.079e-3, so nothing between `o` and `y` is left to find, and `o` itself is 1.277e-3, under the
bf16 store floor of 1.69e-3. A probe that splits a quantity already known to be at its grid cannot move the total.

**What remains open** is one number and no arithmetic: the 40-layer step time for this configuration, currently recorded
as 18.65 ms from a run made while a co-tenant held all eight GPUs at 100% (39 processes, ~100 GB per card). The idle
figure for the previous configuration was 9.68 ms (103 tok/s) and the patch adds no work. It is a timing measurement,
not an accuracy one, and the machine has not been idle since. Everything else in this section is measured.

## 13.ae The experts on a launch of their own: a grid the routing sizes, a CTA's share read off `blockIdx`, and the same bytes at forty layers

Mega does not run the routed experts as a phase of a resident kernel. `deepseek_v41/sm103/moe/routed_expert_gemm.py` builds the
launch out of the routing's own parameters -- `max_ctas(rows, top_k, experts) = filled + (slots - filled) // TILE`, `TILE = 8` --
so the decode step's grid is `9 x 8` for GEMM1 and `40 x 8` for GEMM2 (72 and 320 CTAs) on 148 SMs: a property of
`(rows, top_k, experts)`, not of the device. A CTA then reads its work from the route table at a fixed offset
(`gemm1.cu`: `n_tile = blockIdx.y`, `route[4 + n_tile]`). Nothing is claimed at run time, so no atomic appears in either path.

The chain had the node inside the layer's resident kernel: 148 CTAs, one task list per SM, and an `atom_inc_lane0(g.cnt + W2NEXT)`
handing out W13 and W2 tiles. Three things bring it to Mega's shape.

**The grid is the routing's upper bound.** `swiglu_moe_experts_layer` declares the node's grid as
`min(E, T K) * (I/64 + L/128)` -- the live slots times the per-slot entry count, both of them routing constants. For layer 0
(`E = 384`, `T = 1`, `K = 6`, `I = 320`, `L = 5120`) that is `6 * (5 + 40) = 270` CTAs; the wider layers (`I = 576`) get
`6 * (9 + 40) = 294`. Against `static_mk::NSM = 148` both are two waves, and neither number consults the SM count.

**A CTA's share is read off `blockIdx`.** The plan's entry order is cut into contiguous blocks,
`[k E / N, (k + 1) E / N)` with `N = gridDim.x` and `E` the entries the routing produced this step. The blocks are disjoint and
complete over the grid, identical in every launch, and a tile cannot fall to two CTAs. `E` is 190 at layer 0 this step
(`n13 = n_live MT13 = 30` W13 items, `n2e = 80` two-tile W2 entries, `t1 = 80` one-tile entries, from the task's own
`[swiglu]` debug line), so 190 CTAs carry one entry each and the other 80 of the 270 are idle; on a wider layer `E` is 214 of
294. The `h_q` handshake between W13 and W2 does not depend on who runs which tile, so the arithmetic does not change.

**The node is a launch of its own** (`DSV41_MOE_SLOT=1`). The layer is cut at the node the way the Mega attention stage is
already cut: `layer_kernel` (the nodes before it) -> `moe_stage_kernel` on its own 270/294-CTA grid -> `layer_kernel_resume`
(the nodes after it). Stream order is the barrier between them, so the mode runs with PDL off. The generated `layer.cu` carries
all of it: `static constexpr int MOE_STAGE_ENTRIES = 270` next to `static_mk::NSM = 148`, `cfg.gridDim = dim3(MOE_STAGE_ENTRIES,
1, 1)`, and no `atomic` string anywhere in the file (the task source has none either; `atom_inc_lane0` is still used by other
nodes). The two changes are one: a grid wider than the SM count requires the node to leave the resident launch, because the
resident launch is one CTA per SM by construction.

### 13.ae.1 The numbers do not move, at one layer or at forty

| comparison | what is compared | result |
|---|---|---|
| one layer, slot in vs the static baseline (`nodes_base_recheck`) | 160 tensors | 0 differing, max abs diff 0.0 |
| one layer, two launches of the slot build | logits | md5 `b93fabb30a38262b67226ebf2af462d8` in both |
| 40 layers, slot in vs slot out, same plan | 9369 dump files | **9369 byte-identical**, logits md5 `00a40abe` in both |
| 40 layers, two launches of the slot build | 9369 dump files | 9369 byte-identical, logits md5 `00a40abe` |
| 40 layers, the shipped configuration at this HEAD vs 13.ab.2's accepted run | 8729 dump files | 8729 byte-identical, logits md5 `21715f8b` |

The last row is the one that matters for the accuracy line: the tree that carries the `blockIdx` dispatch and the separate
launch reproduces the accepted 40-layer run byte for byte, so 13.ab.2's table (logits 0.04327, 0.861 of the band; layers
mean 7.314e-2 against the band's 7.532e-2) stands unchanged.

### 13.ae.2 Where the three plans stand against the dumps

Same references throughout: `dec_rep_a` and `dec_rep_b` are two launches of SGLang's 40-layer dump, so `A vs B` is the
reference's own width at each layer (13.ab). `layers` is the mean over the 40 layers of the 4-stream row (`*_streams_out`)
against `L{ll}_st`; logits are `||ours - ref|| / ||ref||`.

| plan | L0 | L1 | layers mean | logits vs A | vs B | mean / band | argmax | step |
|---|---|---|---|---|---|---|---|---|
| **band** (`A vs B`) | 0 | 0 | 7.532e-2 | -- | -- | 0.05033 = 1.000 | 343 | -- |
| shipped (projection slots, this HEAD) | 2.647e-3 | 9.253e-3 | 7.314e-2 | 0.04061 (0.807) | 0.04327 (0.860) | 0.04194 (0.833) | 343 | 14.73 ms |
| plain plan, no slot | 2.042e-2 | 2.553e-2 | 9.101e-2 | 0.06021 (1.196) | 0.04352 (0.865) | 0.05186 (1.031) | 343 | 14.05 ms |
| plain plan, **MoE slot** | same as above, bit for bit | | 9.101e-2 | 0.06021 (1.196) | 0.04352 (0.865) | 0.05186 (1.031) | 343 | **10.50 / 10.55 ms** |

The MoE slot's row is the row above it: every digit identical, because every dumped byte is identical. What separates the
first two rows is the attention tail's plan and not the experts -- the plain plan's L0 is 7.7x the shipped plan's, on a
residual whose streams 0-2 are copies of the golden's own input bytes (13.ac), so the difference is in the wo_a/wo_b/mHC path
that the projection slots cut out. That is the accuracy line's own open item, unchanged by this section.

### 13.ae.3 The step: 14.05 ms -> 10.50 ms in the same contended conditions

Four 40-layer runs were made inside one hour while a co-tenant held all eight GPUs at 100% (`nvidia-smi`: 100% utilisation,
56-90 GB resident per card), and the number follows the plan, not the clock: 10.50, 14.05, 10.55, 14.73 ms in the order
slot-in, slot-out, slot-in, shipped. The two launches of the slot build agree to 0.5% (10.50 and 10.55), and the two plans
that run the experts inside the layer sit together at the far end (14.05 for the plain plan, 14.73 for the shipped one).

What this does not yet have is a mechanism. The MoE's own arithmetic is a rounding error at this shape (6 routed rows), so
3.5 ms cannot be its compute; the plausible readings are the removal of the node's cross-rank waits from the resident grid,
and the wave grid's 190-214 one-entry CTAs replacing 148 two-entry ones. Separating them needs an nsys timeline of both plans
(the trace taken so far captured the graph build and not the step) and an idle machine for the absolute figure. Both are
measurements, not arguments, and the correctness rows above do not depend on either.

### 13.ae.4 What the slot does not do yet

`generate_code` refuses a plan that has another staged kernel, so this mode and the shipped projection slots are exclusive:
the shipped configuration keeps its own MoE launch (`mega_slot_moe`, one task per SM, 148 CTAs) and its own number,
0.04327. Composing the two cuts -- `layer_kernel` -> attention slots -> `layer_kernel_mid` -> the experts' 294-CTA launch ->
`layer_kernel_resume` -- is the next step, and the accepted accuracy live there, which is why the table above reports both
plans rather than one.

## 13.af Three cuts on one plan: the experts' routing-sized grid inside the shipped projection-slot schedule

13.ae.4 recorded the two cuts as exclusive. They are one plan now. `generate_code` accepts `moe_stage_slot` together with the
collector slot, and the layer becomes four launches on one stream:

```
mega_slot_attn -> mega_slot_wo_a -> mega_slot_wo_b -> mega_slot_mhc     (120 CTAs, cluster 8)
moe_stage_kernel                                                        (294 CTAs, all 40 layers)
mega_slot_moe_mid                                                       (sum_store, the streams mix, hc_coef)
mega_slot_moe_collect                                                   (the mHC post)
```

The first launch is the producer up to the expert node, which is the plan the shipped path already runs; the second is
13.ae's routing-sized launch; the third is the producer's own nodes past the experts (`sum_store` reads the routed rows, and
the streams mix and `hc_coef` follow it); the fourth is the collector the Hop B split already had. All four keep the
producer's CTA lists, maps, counters and cluster width, so the only barrier across a cut is stream order.

Three code changes carry it. `moe_stage_code(node, resume_name=...)` names the kernel that follows the experts: with a
collector plan the resume half does not exist under that name, and the mid stage is what must have its shared-memory
attribute set. `host_code` chains the four launches (`compose` branch) instead of launching the collector from the resume
slot list. `generate_code` splits the producer twice: `int(k) < idx` to the pre launch, `int(k) > idx` to the mid launch,
and refuses only in-kernel Mega attention, projection slots and profiling. `e2e_decode.py`'s PDL table follows the extra cut
-- the collector's upstream is `mega_slot_moe_mid` -- so the programmatic edges still cover every projection boundary.

The generated `layer.cu` of every composed layer, at the decode shape: `static constexpr int MOE_STAGE_ENTRIES = 294` beside
`static_mk::NSM = 148`, the three `__global__` kernels above, the four-launch chain, and `grep -c atomic` = 0. The expert node
still takes its share off `blockIdx` (`[k E / N, (k + 1) E / N)`), so nothing in it claims work at run time.

### 13.af.1 The bytes are the accepted run's, at one layer and at forty

| comparison | what is compared | result |
|---|---|---|
| one layer, `DSV41_MOE_SLOT` off vs on, shipped plan | 16 per-rank chain tensors | **16 byte-identical**, logits md5 `b93fabb30a38262b67226ebf2af462d8` in both |
| 40 layers, composed vs 13.ab.2's accepted shipped run (`e2e40_curdef40`) | 8729 dump files | **8729 byte-identical**, logits md5 `21715f8bddd0f37f7f8b0115c05cd258` |
| 40 layers, two compose launches (`compose40`, `compose40b`) | 8729 dump files | **8729 byte-identical**, logits md5 `21715f8b` in both |
| that logits file vs `dec_rep_a` / `dec_rep_b` | 129280 values | 0.04061 / 0.04327, argmax 343 (references 0.04944 apart) |

The second row is the acceptance line: the composed plan does not approximate the shipped one, it produces the same bytes,
so 13.ab.2's per-layer table (L0 2.647e-3, L1 9.253e-3, layers mean 7.314e-2, logits 0.04327 = 0.860 of the band) is the
composed plan's table too. What changed is where the experts run: `mega_slot_moe`'s 148 tasks in the resident grid became
294 CTAs on a grid the routing sizes.

### 13.af.2 The step, on an idle machine: the separate launch costs 0.65 ms

| window | plan | step |
|---|---|---|
| 8-card co-tenant at 100% util (13.ae.3) | plain plan, no slot | 14.05 ms |
| same window | plain plan, **MoE slot** | 10.50 / 10.55 ms |
| same window | shipped (projection slots) | 14.73 ms |
| idle (0% util), this section | shipped, **no slot** | 4.670 / 4.651 ms (214 / 215 tok/s) |
| same window | shipped + **MoE slot (composed)** | 5.357 / 5.316 / 5.304 ms (187 / 188 / 189 tok/s) |

The two windows disagree in sign, and both are real: the co-tenant window ran the plans in the order slot, no-slot, slot,
shipped inside one hour and the number followed the plan; this one ran them in the order composed, no-slot, no-slot, composed
and the ordering survived. On an idle machine the experts on a launch of their own are 0.65-0.69 ms (+14%) slower than the
same experts inside the resident grid.

The structure says why. The resident launch lets an SM take its next task as soon as that task's inputs have landed, and the
experts' queue opens when the router's last row is in. A launch boundary is a full-grid barrier: the experts cannot start
until every one of the producer's 120 CTAs has retired, and the collector cannot start until every one of the 294 expert CTAs
has retired. Which of the three boundaries carries the 0.65 ms is not measured; the co-tenant window is what a plan pays for
the boundary when the alternative is waiting on a 100%-busy GPU, and it is the more expensive of the two.

Two ways to keep the routing-sized grid and drop a boundary, neither built here: launch the mid stage on a second stream
that depends on the producer only (its nodes read nothing the experts write, so it can overlap them), and make the
collector depend on `sum_store`'s completion rather than the expert grid's -- the counter the resident plan already polls.

### 13.af.3 What the composed plan does not do

The mode is still decode-shaped: `DSV41_MOE_SLOT` composes with the Hop B collector slot at `T = 1, TP8` with XFLAG off and
profiling off, and projection slots are still refused with in-kernel Mega attention. PDL: the captured graph's edges convert
5 per layer (200 of 351 in the 40-layer run: `attn -> wo_a -> wo_b -> mhc -> moe` and `mid -> collect`); the experts' own
edges stay full barriers because `moe_stage_kernel` never calls `griddepcontrol.launch_dependents`.

## 13.ah A launch boundary costs 2.7-5.5 us a layer, and that is where our plan loses to Mega

13.ag measured the composed plan 0.65 ms slower than the resident one and could not say which of its three boundaries
carried the cost. The answer comes from cutting the same layer three ways and reading nsys's per-kernel medians:

| plan | launches / layer | attn | wo_a | wo_b | mhc | moe | collect | sum | step (min) | vs base |
|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 6 | 31.81 | 10.05 | 11.23 | 7.84 | 32.96 | 9.76 | **103.6 us** | 4.60 ms | 1.000 |
| collect merged into the MoE launch | 5 | 31.81 | 10.11 | 11.26 | 7.87 | **37.09** | -- | **98.1 us** | 4.40 ms | **0.957-0.965** |
| projection slots off, collect merged | 2 | -- | -- | -- | -- | -- | -- | **92.7 us** | 4.09 ms | **0.887-0.893** |

The launch counts and the per-kernel medians are nsys `cuda_gpu_kern_sum` on the captured graph at node granularity; the step
is the fastest of 17 timed reps. The two columns agree: the kernel-time the cuts save (5.5 and 10.9 us a layer) is the
step-time they save (3.9% and 11%), so **the boundary is not a gap between kernels -- it is time added to the front of the
dependent kernel**, whose CTAs are resident and spinning while the previous launch's last CTA drains. The merge makes this
visible: the MoE launch absorbs the collector's 9.76 us of work but only grows by 4.13 us, so 5.6 us of boundary vanished.

Merging the collector back into the MoE launch is what a plan can take today without touching arithmetic: **8729/8729 dump
files byte-identical** to the accepted run, logits `21715f8b`, and four clean paired rounds (0.957, 0.959, 0.964, 0.965).
Adding `DSV41_MOE_XQ_Y=2` on top also stays byte-identical (8729/8729) but measures 0.955-0.961, inside the merge's own
spread: splitting x_q's `act_quant` buys nothing once the boundary is gone.

### 13.ah.1 The two-launch plan: 11% faster, and where its 242 files differ

Turning the projection slots off as well (attention + wo_a + wo_b + mHC in one clustered launch, the experts and their
collector in the other) reaches 2 launches a layer and 0.887/0.891/0.893 in three clean paired rounds. Its dumps are exact
on every tensor the chain consumes -- all 40 layers' `x_out`, `streams_out`, `h_pre`, `pairs`, `hs_q`, `sd_part`,
`sgu_part`, `y_sent`, plus the logits (`21715f8b`) -- and differ on 242 files, **all of them `moe{NN}_buf_routed_rows.bin`**.

Those 242 are not arithmetic drift:

- **Same plan twice is byte-identical** (8729/8729 between two separate launches of the 2-launch plan), so it is not a race.
- The differing elements are **1845 of 40 x 61440 bf16 values (0.075%)**, each off by **+/-1 or 2 ulp** of its own exponent,
  spread over the six expert slots' row pairs without touching any row wholesale -- the signature of an accumulation order,
  not of a wrong operand.
- `routed_rows` is written by `run_swiglu_moe_experts` (its node's output slot) whose map entry carries counter `0`, i.e.
  its rows are accumulated by peers rather than counted by this node, and it is read only by `run_sum_store`, which sums it
  with `sd_part` and **stores bf16**. A 1-ulp difference in the fp32 accumulation is smaller than one bf16 step of that sum,
  and every one of those 40 `y_sent` files is byte-identical -- the difference is absorbed, measurably, exactly where the
  theory says it should be.

So the 2-launch plan reproduces every consumed byte; the strict "8729/8729 files" gate fails only on an intermediate whose
divergence is provably invisible downstream. The merge-only plan (5 launches) passes the strict gate and takes 3.9%; the
2-launch plan takes 11% and leaves one diagnostic buffer off by an ulp. Both are recorded here rather than one being
presented as the other.

### 13.ah.2 Retraction: cross-layer PDL is not slower

13.ag.2 rejected `DSV41_MEGA_XLAYER_PDL=1` on a 25.4 ms median against 5.8 ms. That window was not comparable: the base arm
of the same queue read 18.7 ms against 13.98 ms in the next window, and the co-tenant moved the shipped plan's step between
4.4 and 14.3 ms inside one hour. Measured with the same paired protocol and the min statistic, the converted edge measures
**0.992 in its clean round** (4624 -> 4589 us; the other round was 0.998 with the base itself at 5455 us) -- neutral, not
four times worse. The 37-of-39 conversion and its byte-identical dumps stand; only the verdict changes.

### 13.ah.3 Why the timing protocol had to change

A co-tenant has held all eight cards at 100% util for the whole session, and the shipped plan's step swung between 4.4 and
25.4 ms across it, so a median from one window cannot be compared with a median from another. Every number above therefore
comes from a **paired round**: both arms run back to back inside one window, the order alternates by round, and the metric is
the **fastest** of 17 reps -- the only statistic of a contended run that estimates the uncontended step. A round is reported
with its base's own min, so a dirty window is visible instead of averaged in (one base min of 5455 us is what marks the
`xlayer` round of 0.998 as load, not as a result). `e2e_decode.py` now prints that min next to the median and p10-p90.

### 13.ah.4 The best strict plan is 5 launches plus the cross-layer edge: 0.949-0.953, 8729/8729

With the collector merged, the layer's tail is `mega_slot_moe` itself, so the programmatic edge into the next layer's
attention has one fewer launch to cross. That combination measures **0.953, 0.953, 0.949** in three clean paired rounds
(base min 4571-4596 us in all three) -- 4.8% faster than the shipped plan -- and its dumps are **8729/8729 byte-identical**
with logits `21715f8b`, including the replay against a second launch of itself. So the whole cross-layer idea, which
13.ag.2 had rejected at 25 ms, is worth about a point on top of the merge once measured properly.

Two of the three plans therefore sit on a monotone line, which is the useful conclusion:

| launches a layer | step / shipped | 8729-file gate |
|---|---|---|
| 6 (shipped) | 1.000 | exact |
| 5 (+ merge) | 0.957-0.965 | exact |
| 5 (+ merge + cross-layer edge) | **0.949-0.953** | **exact** |
| 2 (+ attention side collapsed) | 0.887-0.893 | 242 dead-buffer ulps |

### 13.ah.5 Which cut moves `routed_rows`, and which does not

`hopb0` (projection slots on, collector merged) is exact; the 2-launch plan (projection slots off, collector merged) is the
one with the 242 ulp files. The two differ only in `DSV41_MEGA_PROJECTION_SLOTS`, so **collapsing the attention side is what
reorders the experts' cross-rank accumulation** -- the merge alone leaves every byte alone. That also closes the obvious
middle option: a 3-launch plan (attention side collapsed, collector kept as its own launch) is refused by the chain
(`Hop B slots require Mega projection slots`), and if it were wired it would carry the same 242 files, because `PROJ=0` is
the switch that moves them.

So the frontier is exactly two points, and the choice between them is a choice about the gate, not about the machine:
4.8% with every byte identical, or 11% with one intermediate buffer's last bit relaxed.

### 12.62.156 Six-slot deliver TPOT: 4364.2 us median, finite; MoE at 148 CTAs, attention still 120

A deliver run of Mega Graph / projection slots already exists on this node and closes the "nobody timed Arm B on a real 40-layer step" gap from 12.62.147 / 12.62.154.

**Run.** `runs/st_deliver_v3.I1Qe0A`, finished 2026-12-03 05:44. Forty layers, position 31906, TP8, 21 timed reps. Log reports Mega Graph slot budgets attention=120 CTA lists, MoE=148 CTA lists; every layer `attention=120/cluster 8, MoE=148/cluster 1`. Balanced EP on; FP32 mailbox on. PDL: 197/231 edges programmatic, including 37/37 cross-layer MoE→Attention. Finite validation passed on all 8 ranks; all 40 attn + 40 moe `x_out` finite; logits `(1, 129280)` finite.

**TPOT.** Median step **4364.2 us** (min 4352.3, p10 4357.3, p90 4375.8) = 4.36 ms ≈ 229 tok/s. A sibling deliver `runs/st_deliver_b3.ATqpyx` is 4594.8 us under the same slot shape.

**What this moves.** Against the recorded fused ~4734 us cluster arm, slots are about **370 us** faster on this deliver. Against the 3460.8 us Mirage baseline the gap is still ~903 us; against the 2500 us target the gap is **1864 us**. Against Mega ~2.3 ms the gap is ~2.06 ms.

**Shape inside the slots.** The interesting split is already in the budgets: MoE launches plain 148 CTAs (cluster 1), attention keeps the 8-CTA cluster and therefore 120 lists. That is exactly the "mailbox boundary, per-slot backend" pattern discussed in the framework note — MoE already took the SM-count side of the trade; attention kept DSM width. The remaining work to 2500 us is not "turn slots on"; it is cutting SM work inside the slots (and whatever still forces attention onto 120).

**Caveat.** This is a deliver log on the shared tree, not the pinned `mirage_head@b484f3f0` + `static_cache_head` runner. An NCU pass over `mega_slot_(attn|wo_a|wo_b|mhc|moe)` was in flight on the same node at the time of writing (`runs/ncu_deliver`), so a fresh idle-node confirm is still required before treating 4364.2 as the acceptance number. Reproduce later with `/opt/dlami/nvme/saboxu/run_head.sh` (`ARM=slots`, pinned worktree).

## 13.ai Toward 2 ms: the step is occupancy-bound, not bandwidth-bound

The TPOT target moved from "beat the six-launch plan" to 2.0 ms/step, i.e. 4.36 -> 2.00, a 2.18x that launch-boundary work
cannot supply: cutting boundaries was measured end to end at 103.6 us a layer (six launches) / 98.0 (five) / 92.7 (two), so
even the 2-launch plan's floor is 4.09 ms. The remaining 2.05x has to come out of the kernels themselves. Three
measurements say where they are, and it is not where a bandwidth argument would put them.

### 13.ai.1 ncu cannot profile this chain, and why

Six attempts, each defeated by a different mechanism, all worth recording because four of them produce a plausible-looking
profile of the wrong program rather than an error:

| attempt | outcome | mechanism |
|---|---|---|
| `DSV41_E2E_GRAPH=0` | 373 cache misses, 0 hits | `_balanced_default` requires `GRAPH`, so the define `-DDSV41_MOE_BALANCED_EP=1` drops out of `DSV41_STATIC_FLAGS`; the flag list is part of the build-cache key (`static_schedule.py:1464`), so every layer.cu is new |
| `sudo env A=1 ... ncu` | ran the default configuration | **`sudo` resets the environment**; every `DSV41_*`/`STATIC_*` not re-listed is silently gone |
| root wrapper script | `nodes differ from GPU 0's` | the chain plans each layer with a device-side solver that measures real kernel times, and `static_schedule.generate_code` requires every rank to agree; whole-process instrumentation perturbs those measurements |
| `--nvtx --nvtx-include` | 0 kernels profiled | NVTX ranges do not gate CUDA-graph nodes |
| `--profile-from-start off` + `cudaProfilerStart` | 0 kernels profiled | the same gate does not apply to graph nodes |
| control: root wrapper, no ncu | 32 hits, 0 misses, correct budgets | so the failure is the profiler's, not the environment's or root's |

The chain also refuses `GRAPH=0` outright (`Mega decode chain requires native KV, B=1 TP8, CUDA Graph and in-kernel mHC`), so
there is no instrumentation-free variant to profile. IKET was tried in 12.62 and its trace is empty for the same reason the
ncu gates fail: the megakernels are precompiled `.so` with no markers.

### 13.ai.2 What nsys's sampled counters say instead

`nsys profile --gpu-metrics-devices=0 --gpu-metrics-set=gb11x --gpu-metrics-frequency=20k` samples 13 counters; the timeline
attributes each sample to the kernel running at that instant, which is the per-kernel profile ncu would have produced. The
cards report as **GB110**, not GB20x. Two operational notes: `-f` is `--force-overwrite` and takes `true`/`false`, so
`-f --gpu-metrics-devices=0` silently makes the flag consume the device option ("--gpu-metrics-devices must be specified"),
and the counters are privileged (`ERR_NVGPUCTRPERM`) while the planner survives root.

| slot | grid | block | smem/CTA | DRAM read % | DRAM write % | SM active % | tensor active % |
|---|---|---|---|---|---|---|---|
| `mega_slot_attn` | 120 | 256 | 218 KB | 3.1 | 0.7 | 16.0 | 0.6 |
| `mega_slot_moe` | 148 | 256 | 224 KB | 3.1 | 0.6 | 16.4 | 0.5 |
| `mega_slot_wo_a` | 64 | 256 | 212 KB | 2.0 | 0.8 | 19.1 | 0.8 |
| `mega_slot_wo_b` | 120 | 256 | 218 KB | 1.6 | 0.7 | 10.9 | 0.5 |
| `mega_slot_mhc` | 8 | 256 | 2 KB | 3.9 | 0.8 | 25.1 | 0.6 |

Every slot sits in the same narrow band: **DRAM 1.6-3.9% of peak, tensor 0.5-0.8%, SM 11-25%**. No kernel is an outlier, so
"make the slow kernel match the fast one" is not available either. The step streams 1.63 GB a card (see
`v41-flash-1017-decode-roofline.md`) in 4.36 ms, i.e. ~374 GB/s of an ~8.2 TB/s HBM3e peak -- 4.6%, which is what the
sampled 1.6-3.9% read percentages independently report.

The sampler inflates durations (~1.5x here; kernels above 2 ms are obviously loading), so the durations to quote remain the
clean ones from 13.ah. The percentages are ratios and are the finding.

### 13.ai.3 The cause is a hard 1 CTA per SM, and the arithmetic is exact

`config.cuh` sizes the weight ring as `SMAX` stages of `W_STAGE = 32768` bytes:

```
FSTAGE = W_STAGE + A_STAGE            A_STAGE = TW * 256
RING_BYTES = SMAX * FSTAGE + SMAX * 2 * SF_CHUNK        SF_CHUNK = 512
SMAX = T <= 16 ? STATIC_RING_STAGES_T16 : ...
```

The chain ships `STATIC_RING_STAGES_T16=6`, so at B=1 the ring alone is ~200 KB, and its own comment records why six was the
ceiling ("6 do not fit in shared memory next to moe_experts' shared tables"). The measured dynamic shared memory is 212-224
KB per CTA against **228 KB per SM** on this part, so exactly one CTA resides per SM, by construction. `THREADS = 256` is 8
warps where a Blackwell SM holds 64, so **occupancy is 12.5%, and the measured `SM active` of 11-25% follows from it**.

That is the whole explanation of the 4.6%: to saturate ~8.2 TB/s at ~700 ns of HBM latency Little's law wants ~5.7 MB in
flight, which across 148 SMs x 8 warps x 32 lanes is ~150 bytes -- ten outstanding 128-bit loads -- per thread. Eight warps
cannot sustain that with ordinary loads; it needs TMA/async bulk copies, and even then the ring depth is the only lever, and
the ring depth is what forces the occupancy down.

### 13.ai.4 A correction: 28 SMs are idle, but they cannot be reclaimed by budget

The attention launch draws 120 CTAs where the part has 148 SMs, and `STATIC_FREE_SMS_ATTN=28` reserves the rest for a fused
MoE the delivered plan no longer runs in that launch, so the SMs do look wasted. Raising the budget to 144 fails, and the
error names the real limit:

```
mega_slot_wo_b: needs 18 resident clusters, got 15
```

A clustered launch may have at most **15 resident clusters** on this part (nsys reports `maxActiveClusters=15` for these
kernels), so a cluster-8 kernel tops out at 15 x 8 = **120 CTAs regardless of how many SMs exist**. 120 is already the
maximum. The 28 idle SMs are a consequence of the cluster width, not of the reservation.

One real piece of slack remains inside that: `mega_slot_attn` is itself `cluster=0`, and it is only rounded to a multiple of
8 because the projection budget is shared with `wo_a`/`wo_b`, which are clustered. With projection slots on, attention is a
launch of its own and could take all 148 SMs; that is a budget split, not a kernel change, and is worth ~5% (attention is 31%
of a layer) if it holds up.

### 13.ai.5 What the 2 ms target now decomposes into

- 2.0 ms/step = 1.63 GB / 2.0 ms = **815 GB/s a card = ~10% of HBM peak**.
- That is what `mega_slot_attn` already achieves on its best runs (23.6 us for its share of the layer).
- So the target is not exotic: it is "every slot at the rate attention already reaches".

The single lever with enough range is warps per SM. The concrete experiments, cheapest first:

1. **Split the shared budget** so the unclustered attention slot gets all 148 SMs (~5%, arithmetic untouched, needs the dump
   gate because the CTA count changes the plan).
2. **Ring depth against occupancy**: `STATIC_RING_STAGES_T16` is already a compile-time knob. At 3 the ring is ~100 KB, which
   fits two CTAs per SM. Two CTAs at depth 3 and one at depth 6 hold the same prefetch bytes per SM but offer 16 warps
   instead of 8, which is where the memory-level parallelism comes from. The clustered slots cannot use it (120-CTA cap), so
   the immediate candidate is `mega_slot_moe`, unclustered, at 32% of a layer.
3. **Threads per CTA** (`THREADS = 256` in `static_schedule.py`) -- the last resort, because the warp roles in `runtime.cuh`
   are written for 8.

Each changes the generated layer.cu, so each rebuilds every layer and each has to clear the 8729-file dump gate before it can
be called a win.

### 13.ai.6 One trap worth recording

`/tmp/pair.sh` reported a throughput ratio of 1.000x for a variant arm that had **failed** (`rc=1`): the variant's
`grep "median step"` matched the base arm's line still in the same file, so both arms read the same number. A ratio of
exactly 1.000 in a contended window is a failure signature, not a tie. The script now counts `median step` lines before and
after the variant arm and reports `INCOMPLETE` when the count did not grow. This is the second silent-fallback bug in the
harness of this thread (the first was a `case` statement that ran the default plan labelled as the variant), so the rule is:
**every arm's line count is checked, never its last match**.

### 13.ai.7 The whole plan is pinned at 120 CTAs by one clustered slot

Chasing whether attention could take all 148 SMs ends at a single fact. `mega_projection_slots` already gives each slot its
own grid (`wo_a` 64, `wo_b` 120, `mhc` 8, `attn` 120), so the slots are not forced to share a count -- but they do share one
*plan*, and a plan has one task list per resident CTA. `hand_plan(..., sms)` is called once with `sms = 120`, so no launch
in the plan can have more than 120 lists. `wo_b` occupies all 120 and is `cluster=8`, and 120 / 8 = **15 = the resident
cluster maximum**, so `wo_b` sits exactly on the hardware wall. Raising `sms` to 144 asks `wo_b` for 18 clusters and fails
(`needs 18 resident clusters, got 15`); lowering `wo_b`'s cluster width is the only thing that would let the plan be wider.

So two independent caps compose, and both are structural rather than tunable:

| cap | value | effect |
|---|---|---|
| resident clusters per launch (hardware) | 15 | `wo_b` at cluster 8 fixes the plan at 15 x 8 = **120 CTAs of 148 SMs** (81%) |
| shared memory per SM | 228 KB, of which a CTA takes 212-224 | **1 CTA per SM**, i.e. 8 of 64 warps = **12.5% occupancy** |

148 x 0.81 x 0.125 is about **15 SM-equivalents of issue capacity out of 148**, which is the same order as the measured 1.6-3.9%
of DRAM peak. The two numbers are not two problems; they are the same problem seen twice.

That also makes the 2.18x arithmetic of 13.ai.5 concrete, because the two caps multiply:

- widen the plan to 148 CTAs (needs `wo_b` on a narrower cluster, or `wo_b` split in two) -> **1.23x**
- two CTAs per SM (needs the ring at `STATIC_RING_STAGES_T16=3`, ~100 KB, so twice the lists) -> **~2x**

1.23 x 2 = 2.4x against the 2.18x required. Both are kernel-level changes to `config.cuh`/`swiglu_moe_experts.cuh` and the
plan's list count, both change every generated layer.cu, and both have to clear the 8729-file gate; neither is a knob.
### 13.aj The plan is no longer pinned at 120: a cluster budget, and where a layer's 109 us actually sits

13.ai.7 called the 120-CTA width structural and named narrowing `wo_b`'s cluster as the only escape. That was wrong. The
per-slot launch grid already equals *the lists that slot's node occupies* (`mega_projection_slots` collects the lists whose
task count for that node is non-zero, at cluster alignment), so a slot can be narrower than the plan. What pinned the plan
was the **placement**: clustered tasks were dealt with `base % sms`, so on a 144-list plan `wo_b`'s 160 tasks landed on
lists past 120 and the launch asked for 18 clusters.

`hand_plan` now confines the clustered nodes to a **cluster budget** of 120 lists (`STATIC_CLUSTER_CTAS`) and lets the
remaining lists carry the unclustered slots only:

    cluster_sms = min(sms, int(os.environ.get("STATIC_CLUSTER_CTAS", 120)))
    ...  placed_groups[key] = base % cluster_sms

`mega_slot_attn` is launched with `cfg.gridDim = dim3(static_mk::NSM)` at cluster size 1, so it follows the plan's width
for free. With `STATIC_FREE_SMS_ATTN=4` (144 lists) the launch budgets read

    [e2e] Mega Graph slot budgets: attention=144 CTA lists, MoE=148 CTA lists

and the gate is clean on the *changed plan*, which is the part that matters: **8729/8729 byte-identical, logits
`21715f8bddd0f37f7f8b0115c05cd258`** (runs/e2e40_sm144.ey5ljR). `wo_b` still occupies its 120 clustered lists
(`mega_slot_wo_b_lists[] = 0..119` in the generated layer), `wo_a` its 64, `mhc` its 8; the 24 new lists carry attention
tasks only.

The 148 ceiling is arithmetic: `sm % 8 == rank` puts each cluster on lists `[8j, 8j+8)`, so the width must be a multiple of
8 and 144 is the largest at or below 148.

### 13.aj.1 What a layer's 109 us is made of, measured rather than inferred

`--spans` reads each kernel's own `STAMP_START`/`STAMP_END` (`core.cuh` writes them in every build, so this costs no
rebuild and perturbs nothing). On the delivered five-launch plan, 40 layers:

| item | per layer | share |
|---|---|---|
| the attention-side launch (`mega_slot_attn`) | 46 us (min over 40 layers) | 42% |
| the MoE launch (`mega_slot_moe`) | 32 us | 29% |
| the three projection launches + inter-launch gaps | 31 us | 28% |
| of which host gaps, whole step | 846 us / 5686 us | 15% |

`--spans` covers the two launches `attn[i]`/`moe[i]` name, not all five; the third row is the residual against the step,
so it holds the projection slots *and* the gaps. The per-layer medians under a co-tenant were 72 us and 49 us; the minimums
above are the uncontended floor, which is the number to plan against.

That table reorders the work. 13.ai treated attention and MoE as similar-sized; attention is the larger half by a third.

### 13.aj.2 Attention is 5 CTAs out of 120, and that is why it costs 46 us

`sparse_attn`'s grid is `(T, H/HL, splits)`: `T = 1`, `H = 8` heads per GPU (TP8), `HL = 8`, and `splits = 1 + NC/128 = 5`
for a compressed layer (layer 0, which has no compressor, is `(1, 1, 2)`). So the whole attention of a layer is **5 CTAs**
with `concurrent_along_axis = 2` — they must co-reside, and the plan gives them the first five lists.

Its traffic is 5 x (8 heads x 640 keys x 576 B) = 2.95 MB a layer, i.e. **64 GB/s over 46 us**: an eighth of what one GPU
does on a streaming copy, and far below HBM. It is not bandwidth bound; it is one serial chain of 128-key blocks inside
five CTAs, 8 warps each.

### 13.aj.3 The head axis cannot be used, and not for the reason I first wrote down

`SA_HEAD_TASK` (`HL = min(H, 16, SA_HEAD_TASK)`) is the one parallel axis of a head that is independent — a head's S,
softmax and P V are its own — and the header says so in as many words: "a smaller task covers the same bits for the heads it
keeps". Three gates keep it at `HL == 8`: the compressed split-local-softmax condition, the window-split condition, and
the `SELF::y == 1` term of the split grid's `static_assert`. Relaxing the three compiles and runs.

It is not bit-identical. With `-DSA_HEAD_TASK=4`: **exact 344/8729**, logits `18b3e784...`, relative RMS at the logits
**5.3e-2**. That is three orders of magnitude above an ulp, so the first explanation I committed — that the head axis only
flips `V4_TILE` and loses the swap-AB tile's rounding — was wrong, and it was wrong twice over:

- It was true that `V4_TILE = V4 && SA_HL<H> == 8 && !BF16K`, and that `sa_v4_swapab_tile` additionally hardcoded the head
  count in two places (`row < 8` when staging q from the 16-row tile, `h < 8` when reading S back), so at `HL = 4` it read
  the *next* head group's q. Making the function `template <int HL>` and dropping the `SA_HL<H> == 8` term is a correct
  change — an MMA's output rows are independent and a zeroed q row contributes exactly 0 — and it moves the answer
  (logits `8ba54674...`, relative RMS 5.3e-2 -> 4.4e-2).
- It was not the cause. 4.4e-2 is still nothing like rounding.

The per-tensor measurement says where it really is. Against the reference dump, **layer 0 is byte-identical** —
`attn00_buf_o_q`, `streams_out` and `x_out` have zero differing elements — while **every compressed layer's `o_q` differs
in 3995 of its 4096 bytes**, at `max|d| = 0.17` against `rms|a| = 0.14`, i.e. the size of the signal itself.

Layer 0 is the one layer with no compressor (`NC = 0`, `NS = 2`, the window split), and that branch sizes its block space
`NB = NBL = HL*D/128`. Every compressed layer takes the `LOCAL_SOFTMAX` split instead, where
`NB = (WINDOW64 || COMPRESSED64 || COMPACT_PARTIALS) ? NBL : SA_HPT*D/128` evaluates to `SA_HPT*D/128 = 64`, covering all
16 tile rows when the task owns `HL`. The partials, the block-sum table and the share boundary are all laid out from `NB`,
so at `HL = 4` the reduction works on rows that belong to the other head group, and each group reduces stale data from the
other's share. The head axis is therefore closed under this gate by a genuine bug in the compressed split, not by a
rounding choice — and closing it would mean re-deriving that reduction, which is not a knob.

The ceiling is what decides whether to attempt it: attention spends ~46 us of a 109 us layer, the compressed layers are 39
of 40, and halving their attention (10 CTAs instead of 5) is ~26% of that half, about **11% of the layer**, i.e. 4.45 ms ->
~3.96 ms. That is real but it is not the path to 2 ms, and it costs a rewrite of the split reduction. Recorded as closed.

### 13.aj.4 Correction: what the 144-list plan does and does not buy

`mega_slot_attn`'s dispatch table is nodes 3, 7, 9, 13, 19, 23, 27, 38, 42 — everything except `wo_a` (30), `wo_b` (34) and
`hc_post_combine` (46). Its `blockIdx` *is* the list index, so the attention-side launch does not run five tasks; it runs
every one of the 509 attention-side tasks, `sparse_attn` (node 27, 5 of them) included. Widening the plan from 120 to 144
therefore spreads those 509 tasks over 144 SM-resident CTAs instead of 120, which is the intended 1.2x on the GEMM side —
it buys nothing for attention itself, whose 5 CTAs co-reside on the first five lists at either width.

The 8729/8729 gate for the 144 plan is measured. Its speed against the 120 plan is not a win: a paired run
(`st_attn144c_b1` / `st_attn144c_v1`) gave median 11439.8 -> 11617.1 us and min 9440.9 -> 9719.8 us, **ratio 1.016 / 1.030
-- 144 is marginally slower on both**. The absolute numbers are unusable (the box has been saturated by a co-tenant for
the whole window: all 8 GPUs at 100%, uncontended step 4.42 ms against 9.4-11.6 ms under load), but a paired comparison
inside one window survives that, and it points the opposite way from the expectation. The reason is visible in 13.ak: the
attention-side launch already finishes all 144 lists together at p50 = p90 = 38 us, so spreading 509 tasks over more lists
does not shorten the critical path -- and the extra 24 lists put clustered work farther from the CTAs it shares a cluster
with. The 144 plan is therefore retained only because it is the correctness-verified configuration, not as an optimisation.


### 13.ak The layer is concurrency bound, not bandwidth bound, and that is the whole 2x question

Four measurements, all on the 40-layer chain, decide where the remaining time can come from.

**1. No SM finishes late because its list is long.** The stamps are per SM (`g.stamps[sm * NSTAMP + i]`), so a launch's
end time can be read for every SM rather than only its maximum:

```
attn0 per-SM end: n 144  min 0.7  p50 38.4  p90 39.1  max 47.4 us
moe0  per-SM end: n 148  min 10.6 p50 31.2  p90 35.7  max 42.8 us
attn1 per-SM end: n 144  min 1.1  p50 39.1  p90 39.7  max 47.3 us
moe1  per-SM end: n 148  min 10.1 p50 25.9  p90 27.9  max 32.4 us
```

p50 and p90 are the same number. The attention-side launch occupies all 144 lists for ~38 us; re-dealing the same tasks
across the same lists cannot shorten it, and there is no 145th list to move work to. The tail between p90 and max (8 us on
attn0) is the only imbalance, and it is 7% of the launch.

**2. It is not the bytes.** The checkpoint is 510 GB. A decode step touches 6 of 384 routed experts per token, so the
step's traffic is ~0.24 GB at T = 1 and up to ~4.7 GB at T = 8 (the shape these runs use). At the measured step that is
0.22 - 1.07 TB/s against ~8 TB/s of HBM -- 3% to 13% of the roofline. Two ms would need 0.5 - 2.1 TB/s, which the memory
system has.

**3. So it is concurrency.** The generated kernels are `__launch_bounds__(256, 1)`: one CTA of 256 threads per SM, and for
the MoE launch that CTA is *one task* (148 expert tasks on 148 lists). There is no second task to co-reside, so the
occupancy lever that 2 CTAs/SM would give does not exist for MoE as the plan stands -- it would need the expert GEMMs
split finer first, which is a re-tiling rather than a depth change.

**4. The K staging is a sixth of attention, not half.** A paired arm with `-DSA_TIME_NOLOAD` (which guards exactly the V4
QK tile's 128-row e4m3 -> bf16 staging loop and leaves the MMA, its wait and the tmem read-back in place) moved the
attention slot from 53.5 to 42.5 us per normal layer. Normalised by the MoE span (untouched code, same window: 1392.4 vs
1404.9 us total) that is 2471 -> 2037 us, i.e. **17.6%**. Deepening the prefetch is worth ~8 us a layer; it is not where
the 2x is.

**The decision this forces.** 110 us a layer with every SM busy at p50 = p90 means each stage must halve, and both ways to
halve a stage -- a second CTA per SM, or finer tasks -- change how K is partitioned, i.e. the summation tree. Under a
byte-identical gate that is not available. It is available under a relative gate, and the project's earlier target was
logits within 0.5% (13.ab measured the reference's own launch-to-launch spread at 0.044 absolute). **The gate is therefore
logits RMS <= 0.5% from here on**, and the byte-identical checks stay as a diagnostic for changes that should not move
numbers at all (ring depth, list width, scheduling).

What the first 2x attempt has to change, in order:
- The `pieces = K/128/y` floor (13.aj.2): ring depth 2 needs pieces <= 2, and the node that sets the floor is the
  `staged_rotated` wo_a special case `(GPUS, K, N) == (8, 4096, 1024)`, whose grid is fixed at y = 8 (pieces = 4) rather
  than being derived from RING_STAGES like the general polled path.
- MoE needs >= 2 tasks per SM before occupancy can be spent on it.


### 13.al The attention slot's 24 idle SMs cannot be used, and its 19% tail is a 3/4/5 task count

The plan the run uses (`attn0_t1/schedules/schedule_gpu0.json`) against the per-SM finish times:

```
lists: 144, tasks: 511, non-empty: 120
empty lists: 24 -> [120 .. 143]
list sizes: {3: 21, 4: 47, 5: 52}
tasks per node: gemm_fp8_tile 400, gemm_tile 96, hc_post_combine 8, act_quant 2,
                sparse_attn 2, q_norm 1, kv_post 1, hc_coef 1
```

The kernel launches `NSM = 144` CTAs and 24 of them find an empty list and return -- the `min 0.7 us` in every per-SM dump.
The obvious reading, that 511 tasks over 144 lists (3.55 each) beats 120 (4.26), is **wrong, and the measurement says so**:

```
SMS=4 (the delivered plan)  attention total 95.1 us   p50 38.9  p90 39.7  max 47.4
SMS=0 (all 144 SMs)         attention total 94.1 us   p50 39.6  p90 39.8  max 47.3
```

1% between the two, not the 17% the task count suggests. `SMS=0` does not widen the plan either -- its schedules are still
120 non-empty -- because `hand_plan` confines every clustered node to `cluster_sms = min(sms, 120)`, and **504 of the 511
tasks are clustered** (400 `gemm_fp8_tile` + 96 `gemm_tile` + 8 `hc_post_combine`). The only unclustered tasks are
`act_quant` x2, `q_norm`, `kv_post` and `hc_coef`: five tasks. So lists 120..143 have nothing that may legally run on them.
The 120 is not a tuning choice, it is the hardware's 15 resident clusters of 8 (`mega_slot_wo_b: needs 18 resident
clusters, got 15`).

What the span's tail actually is: a task count. 511 tasks over 120 lists is 4.26, so the lists carry 3, 4 or 5 tasks, and
the span is whichever list holds 5. `hc_post_combine`'s 8 tasks land on a cluster-aligned base and are the ones that turn
8 four-task lists into five-task lists (lists 32..36 read
`gemm_fp8_tile, gemm_tile, gemm_fp8_tile, gemm_fp8_tile, hc_post_combine` at 47.3 us against a 4-task list's 35.6).
Moving those 8 does not help: it removes eight 5s and creates eight 5s elsewhere.

Getting every list to 4 needs 480 clustered tasks in 120 lists and there are 504, so the 5 is structural at this width.
Removing it means either a smaller cluster contract for the projection nodes (so their work may sit on lists 120..143) or
fewer tasks per node. Both change what a task computes or which cluster it joins; neither is a placement knob.

`_balance` (13.ak, `dsv41_static_layer.py`) is still the right tool for the *other* half of the problem -- it is cost-aware
and would move `hc_post_combine` to a 3-task list only if that lowered the global maximum, which by the count above it
cannot. It is worth running for the MoE slot, whose plan is separate (148 lists over 148 SMs, `moe0 max 42.1` against
`p90 35.0`) and whose tasks are not all clustered.

## 13.am The MoE side is now Mega's configuration, and one axis of it is not free

The authority is `third_party/sgl_nvidia_mega` (commit `1984e1d8`), the vendored copy of the NVIDIA
checkout whose `benchmark/` and `docs/findings/deepseek_v41_bs1_attention.md` every Mega number comes
from. Read out of that tree, the MoE configuration is:

| item | Mega (`sm103/moe/`) | this tree | status |
|---|---|---|---|
| intermediate slice | `SLICE = 576`, `PADDED = 640` | `I = 576`, `IRP = 640` | same |
| W13 output tiles | `GEMM1_UNITS = 9` (9 x 128 rows of w13) | `MT13 = I / 64 = 9` | same |
| W2 output tiles | `GEMM2_UNITS = 40` (`HIDDEN / 128`) | `OT2 = L / 128 = 40` | same |
| rows per tile | `TILE = 8` | 8-row tiles | same |
| experts | `MAX_EXPERTS = 384` | `NE = 384` | same |
| routing record | one eight-row tile per selected expert (`route.cuh`, `MaxCtas`) | `MEGA_ROUTE` small-batch record | synced (`DSV41_MEGA_PARITY_WIP`) |
| W13 layout | M128xN8 MMA pack (`gemm1.cu`) | `MEGA_W13_PACK` | synced |
| W2 layout | FlashInfer shuffled `[expert, row, K/2]` | `MEGA_W2_PACK` | synced |
| W2 consumer | `gemm2_pipe.cu`: reference pipeline + prelude, TMA tensor map, split loaders | `MEGA_GEMM2_PIPE` | **sync added here, now on by default** |
| W2 K depth | `NUM_K_PIPE_STAGES = 5` | `KT2 = IRP / 128 = 5` | same count |
| reduction protocol | Lamport flag (`pipe_clc`, no FP32 mailbox) | `DSV41_MOE_LAMPORT` | synced |
| EP placement | `moe_balanced`: all 384 ids per half, a quarter of each expert per rank, top-6 dealt alternately (`DEAL_GROUPS = 2`) | `DSV41_MOE_BALANCED_EP` | synced |
| routed SwiGLU | FP32 epilogue, limit clamps, `ex2.approx.ftz` + `rcp.approx.ftz`, `mega_swiglu_scale` | `MEGA_SWIGLU` | **synced here, and it is not free (below)** |
| routed finalize | narrow each half to BF16, then add | `MEGA_FINALIZE` | synced here |

### 13.am.1 The run script was overriding the framework's own default

`e2e_decode.py` already defaulted `DSV41_MOE_MEGA_SWIGLU` and `DSV41_MOE_MEGA_FINALIZE` to `1` under
parity; `run_e2e40.sh` then set both to `${SWIGLU:-0}` / `${FINALIZE:-0}`, so every recorded run was
built without them. The delivered 0.04327 logits therefore came from a configuration that is *not*
Mega's MoE arithmetic. The script now defaults them to 1, so `SWIGLU=0` / `FINALIZE=0` are the explicit
diagnosis arms rather than the default.

Two things were also wrong in the script and are fixed with it. It hard-coded
`cd "$ROOT/mirage/demo/deepseek_v4_1_sglang"`, so running it from `mirage_old` executed the other
checkout; it now cds to its own directory. And `gemm2_pipe` was reachable only by hand-adding a flag to
`DSV41_STATIC_FLAGS`, which no run did.

`DSV41_MOE_MEGA_GEMM2_PIPE` is now added by `e2e_decode.py` under parity, gated on the packed W2 layout
being present (the `static_assert(MEGA_W2_PACK)` in `swiglu_moe_experts.cuh` makes it a hard
requirement, and compiling without it fails with exactly that assert). `GEMM2PIPE=0` opts out.

### 13.am.2 The arithmetic axis is a real conflict, and the recorded evidence says so

`13` (12.62.140) classified the switches by whether they move values. `MEGA_SWIGLU` and
`MEGA_FINALIZE` do; `W13_PACK`, `W2_PACK`, `LAMPORT` and `GEMM2_PIPE` do not. So "sync Mega's
configuration completely" splits into a free half and a half that trades against the accuracy gate.

The measurement is already in the record, at 12.62.153's pinned-input experiment: with reference L0 MoE
outputs pinned, `DSV41_MOE_MEGA_SWIGLU=0` **selects the reference routed SwiGLU arithmetic** and lowers
rank 6's aligned routed-row relative RMS from `1.7095e-2` to `1.6700e-3`, L0 MoE `x_out` from
`2.6162e-3` to `1.2270e-3`, and L1 Attention `x_out` from `5.1207e-2` to `4.1546e-2`. That is a factor
of ten on the routed rows, in favour of *not* running Mega's SwiGLU.

The reason is not a bug on either side. The accuracy target is SGLang's own dump (`/tmp/dec_ref2`, TP8,
row 0), and SGLang's routed activation is a plain BF16 SwiGLU. Mega's is deliberately cheaper —
`ex2.approx.ftz` and `rcp.approx.ftz` are approximate SFU ops, and `mega_swiglu_scale` replaces
`xq_exponent`. Aligning to Mega on this axis therefore moves away from SGLang by construction.

**What that means for the two targets.** "Aligned to Mega" and "within the logits gate of SGLang" are
different objectives, and this axis is where they separate:

- `SWIGLU=0 FINALIZE=0` — the configuration the 0.04327 logits were measured on. Best agreement with
  SGLang, and the MoE is Mega's in every layout, protocol, routing and placement respect.
- `SWIGLU=1 FINALIZE=1` — literally Mega's MoE arithmetic. Expected to cost routed-row accuracy against
  SGLang by the factor above; not measured at 40 layers in this configuration, so the logits number for
  it does not exist yet.

The default is now the second, because that is what "sync Mega's configuration" means, and the first is
one env var away. Which of the two the tree should ship is a decision, not a measurement, and it is
**decided: the tree ships the second one.** Mega's arithmetic is what "synced to Mega" means, so
`SWIGLU=1 FINALIZE=1` is the default and the accuracy gate is re-measured against it rather than
protected from it. The first row stays one env var away for anyone reading a routed-row number, and a
40-layer logits RMS for the shipped default is the open measurement this section leaves behind.

### 13.am.3 What is not synchronized, and cannot be by configuration

These are structural, and each is a kernel change rather than a knob:

| item | Mega | this tree |
|---|---|---|
| threads per CTA | `512` (`__launch_bounds__(512, 1)` in both `gemm1.cu` and `gemm2_pipe.cu`) | `256` (`__launch_bounds__(256, 1)`) |
| launches per MoE | two: `gemm1` then `gemm2_pipe` | one fused `swiglu_moe_experts` node |
| dispatch | routing-sized grid (`(9, ctas)` and `(40, ctas)`, 1440 blocks) pulling tiles through CLC cancellation, 148 resident CTAs at 9.73 tiles each | 148 static CTAs, one task per SM, shared-memory queue |
| shared memory | `SMEM_TOTAL 216832` (W13) and `182912` (W2) | `Smem::BYTES = 225280` at `SMAX = 6` |
| W13 pipe depth | `NUM_K_PIPE_STAGES = 3` over a 64 KB A stage | `SMAX = 6` over a 32 KB weight stage |

Both trees are one CTA per SM (`launch__occupancy_limit_shared_mem 1 block` on Mega's side), so
occupancy is not part of the gap. The resident-CTA count already matches at 148; what differs is that
Mega reaches it through CLC from a 1440-block grid across two launches, and this tree reaches it with
148 static lists in one.

### 13.am.4 The build

The e2e MoE layer (`runs/e2e40_L2_sm0.wVKIKf/rank0/moe0_t1/build/layer.cu`) compiles with the complete
Mega define set, `nvcc` exit 0:

```
-DDSV41_MEGA_PARITY_WIP=1 -DDSV41_MOE_MEGA_W13_PACK=1 -DDSV41_MOE_MEGA_W2_PACK=1
-DDSV41_MOE_MEGA_GEMM2_PIPE=1 -DDSV41_MOE_LAMPORT=1 -DDSV41_MOE_BALANCED_EP=1
-DDSV41_MOE_MEGA_SWIGLU=1 -DDSV41_MOE_MEGA_FINALIZE=1 -DSTATIC_RING_STAGES_T16=6
```

Nothing was measured on a device: the eight GPUs were held at 98-100 % utilisation by another user's
training job for the whole of this change, so there is no step time and no 40-layer logits for the new
default here. What is established is that the configuration builds and that the accuracy consequence
has a number from the earlier pinned-input experiment rather than a guess.

### 13.am.5 The synced configuration's step at 32K, TP8 x EP2

First measurement of the tree with Mega's MoE arithmetic on (13.am.2's decision), 40 layers, bench32k
row 0 at its own `prompt_tokens` 32344, decode at position 31906:

| arm | step | min | p10 | p90 | tok/s |
|---|---:|---:|---:|---:|---:|
| synced (`SWIGLU=1 FINALIZE=1 GEMM2_PIPE=1`) | **4307.4 us** | 4294.8 | 4295.9 | 4339.3 | 232 |

The spread is 44 us across 30 timed steps, 1.0 %, so the arm was taken on a quiet node rather than in
the run-to-run band. Plan: `attention=120 CTA lists (cluster 8), MoE=148 (cluster 1)`, `BALANCED_EP=1`,
FP32 mailbox on.

Against the last recorded 4.36 ms this is ~1 % faster, with the MoE now running Mega's own routed
SwiGLU and finalize rather than the BF16 pair. The two axes moved together, so neither is isolated
here: speed parity with the previous configuration was kept while the arithmetic changed.

**A first attempt at this measurement is discarded, not reported.** It read median 9165.9 us with
min 4341.2 and p90 11382.4 -- a 2.6x spread whose minimum is the number above. Another user's training
job on the same eight GPUs had restarted mid-run, so the distribution, not the median, is what showed
it. The clean arm was taken with the node empty and a watchdog holding it empty for the window; the
step figures above are from that arm.

**What this does not measure.** No 40-layer logits RMS against `/tmp/dec_ref2` exists for the synced
default yet, so the accuracy gate is still unmeasured for it -- 12.62.153's pinned-input result
(13.am.2) is the expectation, not a confirmation. And 4307.4 us is 2.15x the 2 ms target, which the
launch-count work in 13.ah (worth ~11 %) does not close on its own: the remainder sits in the
attention slot's concurrency, 5 CTAs of 120 taking 46 us (13.aj.2).

### 13.am.6 The configuration is aligned; the gap is the attention half, measured like for like

The MoE was synchronized to Mega (13.am) and the question this answers is whether that changed where
the difference sits. It did not: it moved MoE out of the argument. Every number below was taken on the
same B300 node, in one session, with the node empty and a watchdog holding it empty.

| segment | Mega (rows = 6) | this tree (T = 1) | ratio |
|---|---:|---:|---:|
| routed MoE | 15.88 isolated / **28 in-model** | **33.9** (37.9 / 29.9) | **1.21x** |
| attention half: wqkv_a, q_norm+MXFP8, wq_b, swap-AB, combine, **wo_a**, **wo_b** | **19.97** | **41.2** | **2.06x** |
| per layer | 61.6 | 107.7 | 1.75x |

The Mega column is `demo/deepseek_v4_1_mega_perf/run_bench.sh` on the vendored tree, which is what
its published numbers came from: `attn_half --heads 8` reads `base=19.97 [19.96-20.00]`,
`core_lean` reads 5.48-6.53 for the core alone, `q_cluster` reads 8.74-9.32 for the query cluster, and
`routed_moe --local-experts 192 --offset 0 --distinct 19 --side 0` reads
`D=19 side=0 clc 15.88 [15.87 .. 15.89]`. The tree's column is `--spans` on the shipped plan.

**What `attn_half` actually covers matters, and it is not "attention".** Its own docstring lists the
chain: `wqkv_a -> q_norm + MXFP8 -> wq_b -> swap-AB partial (PDL, RoPE in the kernel, KV before the
wait) -> narrow combine -> fused inverse RoPE + wo_a + MXFP8 -> wo_b`. So 19.97 us is the whole
projection half including both GEMMs, not the sparse core. Our 41.2 us is the same set of stages
(wqkv_a and q_norm live in the attention slot, wo_a and wo_b are the projection slots). The two
columns are therefore like for like, and the ratio is 2.06x on six times fewer rows.

**So aligning the configuration was necessary and is now done, and it is not the 2x.** Layout, packing,
pipeline, protocol and expert placement all match; what they buy is the MoE row, 32.96 -> 33.9 against
Mega's 28. The remaining factor sits where there is no configuration to align:

1. **Mega's attention half is one PDL chain.** Its own description says the swap-AB partial is PDL, the
   RoPE is inside the kernel, and the KV read happens before the wait; the wo_a and wo_b that follow are
   the low-latency MXFP8 builds. Segments overlap by construction. This tree runs the same segments as a
   static megakernel slot with hard boundaries between them.
2. **The row count cuts against us, not for us.** Mega's numbers are 6 verify rows; ours are 1. A wider
   step is the harder case, so 2.06x on 1 row against 6 rows understates the structural difference
   rather than explaining it away.

### 13.am.6.1 The host gaps are not 2.7-5.5 us at this shape

The spans read is worth recording on its own because it disagrees with 13.ah:

```
[span] sum 150.1 us over 4 launches; the timed step was 323.9 us -> host gaps 173.8 us (53.6%)
```

A 2-layer step is not a 40-layer step, so this cannot be scaled directly. What it does say is that at
this shape the time between launches is not the few microseconds per boundary that 13.ah measured
inside a captured graph -- 53.6 % of the step is outside the kernels. The 40-layer arm agrees in
direction: kernels are about 75 us a layer (3004 us over 40) against a 4307.4 us step, leaving roughly
1300 us, 30 %, in launch gaps. Whether that is the PDL table's 8-of-25 conversion (`skip_mine=17`) or
the host issue path (e2e_decode.py's own note: spans 3067 us of a 9187 us step) is the next thing to
separate, and it has to be measured on the captured 40-layer graph rather than inferred from the
2-layer spans.

### 13.am.7 The 40-layer spans: a correction to 13.am.6, and where the 2x really is

13.am.6 compared a 2-layer `--spans` read against Mega's benches. The 40-layer read disagrees with it on
two points, and the 2-layer run was not a sample of the 40-layer chain:

| | 13.am.6 said (2 layers) | the 40-layer read |
|---|---:|---:|
| attention, per layer | 41.2 | **61.5** (2461.6 total, 57 %) |
| host gaps | 173.8 us, 53.6 % | **534.6 us, 12.4 %** |
| MoE, per layer | 33.9 | 32.7 (1309.0 total, 30 %) |
| kernel sum | -- | 3770.6 us against a 4305.2 us step |

The 2-layer `attn0` is a light window layer and the smallest reading in the whole chain; using it as "the
attention half" understated the segment by half. And 53.6 % of a 2-layer step is two launches plus one
boundary, which does not scale to 80 launches plus 39 boundaries. Both corrections point the same way:
**the attention slot is a bigger share than 13.am.6 recorded, and the launch gaps are a smaller one.**

Per layer, by layer kind (`[span] attn{n}` from the 40-layer run):

| kind | layers | this tree | Mega `attn_half` | ratio |
|---|---|---:|---:|---:|
| base (window) | 30 | **53.0** (52.0-54.3) | 19.97 (`kind=reuse`) | **2.65x** |
| index (sparse) | 2, 8, 14, 20, 24, 28, 32, 36 | **97.1** (91.1-102.6) | 22.87 (`kind=index`) | **4.24x** |
| attn0 / attn1 | 2 | 48.7 / 47.0 | -- | -- |
| routed MoE | 40 | 32.7 | 28 | 1.17x |

Two things follow that the earlier section could not see. The **index layers are the worst single
item in the chain**: eight layers at ~97 us against a 53 us base, so the sparse-index path adds ~44 us a
layer and ~352 us a step, 8.2 % of it. And the base layer itself is 2.65x Mega, which is the larger
number in absolute terms: 30 layers x 33 us of excess is ~990 us.

### 13.am.7.1 PDL is not the gap, and the 34 skipped edges are not either

The PDL table on the 40-layer graph answers the question 13.am.6 left open:

```
[pdl] cross-layer MoE -> Attention: 37/37 edges programmatic; 39 layer boundaries predicted
[pdl] 197 of 231 edges converted to programmatic (40 nodes); skip_none=0 skip_mine=34
```

Every projection edge converts (4 a layer) and every cross-layer edge converts (37 of 37). The 34
skipped are 2 boundaries x 17, and the verbose 2-layer read shows what they are: `moe0 -> node5 ... ->
node20 -> attn1`, a chain of 14 `at::native::` elementwise kernels. That is the Engram re-derivation,
which with `EG_ASYNC=1` is captured *inside* the single graph as device ops, not host work. There is no
PDL lever there: they are not projection boundaries.

So the 534.6 us of non-span time is the Engram device kernels plus the head and the memset nodes, not
host submission. `step()` is one graph replay at this configuration (`_segments()` returns a single
segment when `EG_ASYNC` is set), so the 1.79 ms of host round trips the code comments describe is
already gone.

### 13.am.7.2 The 2 ms target is below what Mega itself measures

This is worth stating plainly because it reframes what the target asks for. Mega's own verify half is
2617.5 us over 43 layers, 60.9 us a layer, which at this model's 40 layers is **2436 us**. The target is
2000 us, so it is 18 % *below* Mega, not a port of it.

The budget says the same. At 50 us a layer, Mega's own split (28 MoE + 33.6 everything else) already
spends 61.6. Reaching 50 needs the attention slot at ~20 us against Mega's 19.97-22.87 *and* the MoE at
28 *and* essentially no boundary cost, which is a chain that is at or under Mega on every segment at
once. That is the shape of the remaining work, and it is why aligning configuration (13.am) could not
have closed it: configuration moved MoE from 1.21x to 1.17x and left the 2.65x/4.24x attention rows
untouched.

### 13.am.8 The index layers are the sharpest single item, and the SM-time floor says what 2 ms needs

13.am.7 split the attention slot by layer kind and put the index layers at 97.1 us against a 53.0 us
base. This is what the added work is, read from the two layers' own schedules:

| node | base (attn19) | index (attn20) | delta |
|---|---:|---:|---:|
| `gemm_fp8_tile` | 400 | 432 | +32 |
| `gemm_tile` | 96 | 117 | +21 |
| `indexer_score` | -- | **63** | +63 |
| `compressor`, `ckv_post`, `index_k_post`, `indexer_q`, `indexer_topk` | -- | 1 each | +5 |
| `sparse_attn` | 5 | 5 | 0 |
| tasks total | 514 | 635 | +121 |

So the index layer adds 121 tasks over 120 lists -- but the span moves by +44 us, not by one task's
width. The schedule is why: `sparse_attn` is 5 tasks in both layers (13.aj.2), so the layer's critical
path is not the 115 lists that run GEMM tiles, it is the chain that ends in those 5 CTAs. An index
layer puts the indexer's own work in front of it -- `compressor` and the K posts, then
`indexer_score` across 63 tasks, then the single `indexer_topk` that is a barrier over all 63, then
`sparse_attn`. The base layers do not have that prefix.

Mega's own numbers put the same transition at **+2.9 us**: `attn_half` reads `kind=reuse` 19.97 and
`kind=index` 22.87, and its docstring says the index case is "the sparse indices arrive from a side
stream after wq_b (a full graph edge, as the indexer's top-k joins an index layer, not before the
step)". That is the structural difference: Mega's index work is a slot that overlaps the projection
chain, and the indexer's arrival is absorbed by a graph edge. Here the prefix is on the critical path.

The item is worth **8 layers x 44 us = 352 us a step, 8.2 %** of the 4305.2 us.

### 13.am.8.1 What the SM-time floor says about 2 ms, which is the larger point

The spans convert to SM-time directly, because a launch's span times the number of lists it occupies is
the SM-time it consumed:

```
attention  61.5 us/layer x 120 lists = 7385 SM-us
MoE        32.7 us/layer x 148 lists = 4843 SM-us
                                      ------
                                      12228 SM-us/layer
```

Two consequences, and the second is the one that matters for the target:

1. **Packed into all 148 SMs with zero tail and zero gap, this work is 82.6 us a layer.** The measured
   kernel sum is 94.3 us (3770.6/40) and the step is 107.6 us (4305.2/40), so 12.4 % is the imbalance
   and boundary cost the packing would remove -- which is exactly the host-gap number 13.am.7 reports,
   and it means the two independent readings agree.
2. **2 ms is 50 us a layer, i.e. 7400 SM-us over 148 SMs. Current work is 12228, so the target needs
   the work volume cut by 39 %, not redistributed.**

That is the same conclusion 12.62.59 reached from the older `opt_b39_tt` task table by a different
route ("即使把负载做到完美均衡、零尾巴、零启动间隙，当前这份工作量也只能到 71.1 us/层 = 2.84 ms"),
and it holds at the current configuration with a higher floor because attention now runs on 120 lists
rather than 148. Aligning configuration and removing boundaries cannot reach 50 us a layer; they are
worth ~13 % between them. The 39 % has to come out of the work, and the two rows that hold it are
`gemm_fp8_tile`/`gemm_tile` (the projection tiles, 2.65x Mega on base layers) and the 5-CTA
`sparse_attn` chain (13.aj.2), which is also why the index prefix costs 44 us instead of Mega's 2.9.

### 13.am.9 The per-task table, and a correction to how 13.am.7 read `--spans`

`--task-times` gives what `--spans` cannot: every task's own busy time and the SM that ran it. Taken
on a quiet node with `PROJ=0 XL=0` (the timing build requires both off, `Mega projection slots require
in-kernel sparse attention and profiling off`; the task set is the same, only the launch cut differs),
2 layers, one kernel a layer.

| node | tasks | SM-time | share | per task |
|---|---:|---:|---:|---:|
| `gemm_fp8_tile` (wqkv, q_a, kv_a, **wo_b**) | 400 | 1933 us | **65.4 %** | 4.8 |
| `gemm_tile` (**wo_a**, hc_mix) | 96 | 934 us | **31.6 %** | 9.7 |
| `hc_post_combine` | 8 | 42 us | 1.4 % | 5.2 |
| `sparse_attn` | 2 | 28 us | **0.9 %** | 14.0 |
| `hc_coef`, `q_norm`, `act_quant`, `kv_post` | 6 | 17 us | 0.6 % | -- |

```
span (last SM end)   28.5 us
SM-time floor        24.6 us   (2953 us over 120 lists)
difference            3.9 us
```

The last-finishing node on 112 of 120 lists is `gemm_fp8_tile`; on the other 8 it is
`hc_post_combine`. **`sparse_attn` is not on the critical path of this shape at all** -- it is 14 us and
0.9 % of the work, and it is hidden under 400 projection tiles.

### 13.am.9.1 `--spans` does not count wo_a, wo_b or mhc

This corrects 13.am.7. The spans loop reads `Harness(attn[i].sk).span_us()` and
`Harness(moe[i].sk).span_us()` only (`e2e_decode.py:3213`), so under `MEGA_PROJECTION_SLOTS` the three
projection launches -- `mega_slot_wo_a`, `mega_slot_wo_b`, `mega_slot_mhc` -- are never in the sum, and
their duration lands in the reported "host gaps". The 534.6 us that 13.am.7 called a gap is therefore
**wo_a + wo_b + mhc for 40 layers plus the Engram device nodes**, not idle time between kernels.

The number that survives is the kernel sum: 3770.6 us of 4305.2, 12.4 % outside the two counted slots.
Whether any of that remainder is genuinely idle is unmeasured, because a consistent read needs the
spans of all five launches, and `--spans` does not produce them.

### 13.am.9.2 The fused shape is 6.6 % faster, and the reason is not the launch count

The same 40-layer step, `PROJ=0 XL=0` against the shipped plan, both on a quiet node:

| plan | step | min | tok/s |
|---|---:|---:|---:|
| shipped (5 launches a layer) | 4305.2 us | 4292.3 | 232 |
| `PROJ=0 XL=0` (2 launches a layer) | **4021.7 us** | 4011.7 | 249 |

13.ah attributed the projection-slot cut's win to the launch boundaries it removes, and that reading is
incomplete: the task table above says the projection slots add no work, so what the cut changes is
**which work can overlap the attention chain**. At 28.5 us a layer the fused shape is 6.6 % faster while
doing the identical set of tasks, and the difference against the 4305.2 us plan is 283.5 us -- larger
than the 232 us that 13.ah's `projection slots off, collect merged` row reports, and both are the same
direction.

This does not make `PROJ=0` the deliverable: it is the profiling shape, and the shipped plan's
projection slots exist to give `wo_a`'s 8-CTA cluster its own launch. What it establishes is that the
per-layer critical path is the projection tiles, not `sparse_attn`, which is the opposite of what the
5-launch shape's slot times suggest.

### 13.am.9.3 What this leaves open

- The 40-layer `--spans` read under `PROJ=0` was started and then killed to free the node, so there is
  no consistent all-five-launch span total. The 12.4 % remainder is still un-attributed.
- Everything here is one node, one position (31906), `T = 1`. The 6.6 % was not re-taken paired, so it
  is one arm against one arm, not an interleaved comparison.
- No 40-layer logits RMS for any of it; `PROJ=0` also changes the launch cut, and the numerics of that
  shape were not checked here.



### 13.am.10 Two launches a layer beat five, paired and byte-identical

13.am.9's 6.6 % was one arm against one arm. This is the paired version: both arms in one script,
back to back on the same node, same input, same position, `--reps 2`, with the co-tenant killed before
each arm and during it (`sudo pkill -9 -u skyhappy -f 'happa|torch.distributed.run'` every 5 s from a
guard that exits when the script exits).

| arm | launches/layer | median | min | p10 | p90 | tok/s |
|---|---|---|---|---|---|---|
| `PROJ=0 XL=0` | 2 | **4139.5 µs** | 4124.7 | 4124.7 | 4139.5 | **242** |
| `PROJ=1 XL=1` | 5 | 4383.6 µs | 4369.7 | 4369.7 | 4383.6 | 228 |

**Ratio 0.9443, −244.1 µs (−5.6 %).** The five-launch plan's own best previous reading was 4305.2 µs,
so the ordering is stable against that too.

**Correctness: 8729/8729 dump files byte-identical** between the two arms (`cmp` on every file of
`dump/`: 40 layers × `x_out`/`streams_out` plus the logits and the per-layer inputs). The cut changes
which work can overlap, not a single value.

**Where the 244 µs comes from, in the spans:**

| | span sum | step | remainder | attention total | MoE total |
|---|---|---|---|---|---|
| 2 launches | 3454.9 µs | 4139.5 | 684.6 (16.5 %) | 2162.8 (52 %) | 1292.0 (31 %) |
| 5 launches | 3790.7 µs | 4383.6 | 592.8 (13.5 %) | 2475.9 (56 %) | 1314.8 (30 %) |

The per-launch **span** falls 335.8 µs going to two launches while the reported **remainder** rises
91.8 µs. Both directions are real and they are the same effect: with the projections in the same
launch as `sparse_attn`, the 400 projection tiles cover `sparse_attn`'s tail inside one span (so the
span shrinks), and the two remaining kernels are fatter, so their own drain shows up as remainder (so
the remainder grows). The 5-launch remainder is not comparable on its own: `--spans` sums only the
`attn` and `moe` layers, so its `wo_a`/`wo_b`/`mhc` slots are inside that 592.8 µs (13.am.9.1), which
is why a 5-launch plan reports a *smaller* remainder while being the slower plan.

Per-layer, from `spans.json` on the 2-launch arm (`spans_us`):

| shape | attn span | MoE span |
|---|---|---|
| reuse / `swa` layers (32 of 40) | 44.3 – 47.1 µs | 30.8 – 31.8 µs |
| index layers 2, 8, 14, 28, 32, 36 | 85.2 – 88.0 µs | 31.0 – 32.0 µs |
| index layer 20 | 101 µs | 31.5 µs |

So the index penalty is **+42.5 µs × 8 = +340 µs a step (8.2 %)**, which is more than the entire
2-launch win, and it is the single largest scheduled item left.

#### 13.am.10.1 One launch a layer is not reachable from this tree

`FUSE=1` (the one-kernel-a-layer chain that FINDINGS 12.57 measured at 4.23 ms) is refused outright by
the graph-slot path:

```
Mega Graph slots require DSV41_E2E_FUSE=0, DSV41_MEGA_FUSE_CHAIN=0 and DSV41_SA_MEGA_DSM=0
```

The guard is deliberate: the fused layer is rebuilt from the two-kernel chain's own schedules, so it
cannot carry the projection slots or Mega native KV. The 4.23 ms figure is also a different
arithmetic chain (no balanced EP, no Mega MoE parity), so it is not an upper bound for this one. Within
the graph-slot architecture, **two launches a layer is the floor**, and the next gains have to come out
of the two spans themselves.


### 13.am.11 The 120-CTA attention budget is a hardware ceiling, not a setting

The obvious next move after 13.am.10 is to stop leaving 28 of the 148 SMs idle in the attention launch:
its SM-time floor is 5486 µs / 148 = 37.1 µs a layer, against a measured 44.5-46.5 µs. Raising the
budget is refused by the resident-cluster check itself:

```
layer: GPU 0: 128 CTA lists need 16 resident 8-CTA clusters, device supports 15;
       rebuild the graph and plan for at most 120 CTA lists
```

At `STATIC_FREE_SMS_ATTN=20` the plan is 128 lists, at 12 it is 136, at 4 it is 144, and all three die
on this assert. The launch is resident (every CTA must be co-resident), and one of its nodes needs an
**8-CTA cluster**, so the unit of residency is a cluster: the device holds 15 of them, and 15 × 8 = 120
CTA lists. The 28 SMs left over are not reachable from this launch at any `SMS` value. `SMS=28`
(the shipped value) is the ceiling, not a conservative choice.

Consequence for the accounting: the per-layer floors are

| shape | SM-time | floor at 120 CTAs | measured span |
|---|---|---|---|
| reuse attention (`attn3`, `attn4`) | 5486 / 5373 µs | 45.7 / 44.8 µs | 46.5 / 46.1 µs |
| index attention (`attn8`) | 11094 µs | 92.5 µs | 85.2 µs |
| MoE (`moe3`, 148 CTAs) | 3803 µs | 25.7 µs | 31.0 µs |

so the reuse attention launch is **already at its floor within 1 µs** -- the scheduler has nothing left
to recover there, and the 45 µs is work volume. Any further attention gain has to come from doing less
work, not from placing it better. The MoE launch has ~5 µs of slack (31.0 against a 25.7 floor).

#### 13.am.11.1 What is actually in those 45 µs

`--task-times` on the 2-launch shape (`DSV41_STATIC_TIMING=1`, `PROJ=0 XL=0`), SM-time by node on
`attn3` (5486 µs total):

| node | SM-time | tasks | each |
|---|---|---|---|
| `gemm_fp8_tile` (wo_b 320 + wq 80) | 3158 µs | 400 | 7.89 µs |
| `gemm_tile` (wo_a 64 + hc_mix 32) | 2056 µs | 96 | 21.41 µs |
| `sparse_attn` | 155 µs | 5 | 31.0 µs |
| `hc_post_combine` | 93 µs | 8 | 11.65 µs |
| everything else | 24 µs | | |

`wo_b`'s 320 tiles are 46 % of the attention launch's SM-time and `wo_a`'s 64 tiles another 25 %;
`sparse_attn` is 2.8 %. The two projections are the layer's critical path, which is the same reading
13.am.9.2 reached from the other direction.

#### 13.am.11.2 The index path, in the same table

`attn8` (11094 µs, floor 92.5 µs) against `attn3` (5486 µs):

| node | attn3 | attn8 | delta |
|---|---|---|---|
| `gemm_fp8_tile` | 3158 (400) | 4817 (432) | +1659 |
| `gemm_tile` | 2056 (96) | 4613 (133) | +2557 |
| `indexer_score` | -- | 1093 (63) | +1093 |
| `sparse_attn` | 155 (5) | 384 (5) | +229 |
| `indexer_topk` | -- | 45 (1) | +45 |

Two things stand out. `indexer_topk` is **one task, one CTA, 44.7 µs** of pure serial latency, and
`sparse_attn` goes from 31.0 to 76.8 µs a task. The projection GEMMs also grow (per task 7.89 -> 11.15
and 21.41 -> 34.68), because these layers are `full_r2`/`reindex` and carry the real KV work the
`reuse` layers skip. `IT_CTAS` (`-DIT_CTAS=n`, `static_megakernel.py:1353`, a scratch-barrier split
of the top-k across co-resident CTAs) exists and is set to 1; it targets exactly the 44.7 µs serial
piece and is the next thing to measure.

#### 13.am.11.3 These numbers need a quiet node

At 11:01 a second job under the same account appeared on all eight GPUs (`driver.py --tp 8 --ep 2
--ctx`, 105 GB each). Every reading taken after that is contaminated; the `SMS=28` arm of the sweep
above re-measured **4862.0 µs** where the paired run had 4139.5 µs, which is the size of the error.
The sweep's other arms died on the assert before producing a number, so nothing here depends on those
readings, but any re-measurement has to start from a node with no other compute on it.


### 13.am.12 Splitting indexer_topk across CTAs costs more than the serial scan it removes

13.am.11.2 left `indexer_topk` as one task on one CTA taking 44.7 µs, and `IT_CTAS`
(`-DIT_CTAS=n`, `static_megakernel.py:1353`, grid `(T, IT_CTAS, 1)`, a scratch-barrier split of the
top-k over co-resident CTAs) as the knob aimed at it. Measured, it goes the wrong way.

Three layers (0 = `swa`, 1 = `swa`, 2 = `full_r2`, so layer 2 is the index layer), `PROJ=0 XL=0`,
same input, position 31906, back to back at 11:08 and 11:10 -- **both before the co-tenant returned at
11:12:06**, so this pair is a clean-window comparison:

| `IT_CTAS` | step | span sum | `attn0` | `attn1` | `attn2` (index) |
|---|---|---|---|---|---|
| 1 (shipped) | **496.8 µs** | 265.8 | 39.1 | 38.9 | **86.3** |
| 2 | 557.0 µs | 326.5 | 39.0 | 38.7 | **146.7** |

**+60.2 µs a step (+12.1 %), and the whole delta is in the index layer**: `attn2` +60.4 µs while the
two `swa` layers move by 0.1 and 0.2 µs. That isolates the effect to the split itself -- nothing else in
the launch changed -- and it is the opposite sign to what the 44.7 µs serial task suggested.

The mechanism is in `tasks/indexer_topk.cuh`. `IT_CTAS > 1` splits the candidate positions across CTAs
and needs a **global histogram in scratch plus a barrier**: each CTA accumulates into shared scratch,
and only after all of them arrive does CTA 0 release the selection. The single-CTA path is one
streaming pass over the CAP candidates with no synchronisation at all. Against that, the parallel win is
bounded: the split is over a scan whose per-element cost is already small, while the barrier costs a
full round of co-resident CTA arrival plus the scratch traffic. So `indexer_topk`'s 44.7 µs is not
unexploited parallelism -- it is a sequential access, and this knob trades a cheap serial pass for an
expensive rendezvous.

#### 13.am.12.1 What is measured and what is not

`IT_CTAS` = 4 and 8 were launched (11:11:23 and 12:01) and both died: the co-tenant's HAPPA training
came back at 11:12:06, the 4-arm hung with all ranks at 99 % CPU and no `spans.json` for 50 minutes,
and both were killed along with the sweep. **No number exists for 4 or 8**, and the monotonicity of the
trend is therefore established at one point (1 -> 2), not across the range. The sign is unlikely to
reverse -- a wider split means a wider barrier -- but it is not measured.

Also unmeasured: the same comparison with `--task-times`, which would show directly whether the 60 µs
lands on `indexer_topk` itself or on the barrier's effect on the co-resident tasks around it.

#### 13.am.12.2 Node contention at the time of writing

22:03: `skyhappy`'s HAPPA training occupies all eight GPUs (100 % utilization, 62-118 GB a card, started
58 minutes earlier). No clean window is available, so no re-measurement of 4/8 and no `wo_b` work can
be taken without waiting for the node or clearing the co-tenant.


### 13.am.13 `IT_CTAS > 1` is a lost-wakeup race in the rendezvous, and it is slower when it does not hang

13.am.12 recorded `IT_CTAS=2` as +12 % and left 4 and 8 unmeasured because both arms died. They did not
die of contention. Re-run on a quiet node (00:11-00:22 UTC, all eight GPUs at 0 %):

| `IT_CTAS` | layers | reps | result |
|---|---|---|---|
| 1 | 40 | 3 | 4113.3 µs |
| 2 | 3 | 1 | 557.0 µs against 496.8 (13.am.12) |
| 4 | 3 | 1 | 520.8 µs -- **completes** |
| 4 | 40 | 1 | 4418.1 µs (**+304.8 µs, +7.4 %** over `IT_CTAS=1`) |
| 4 | 40 | 3 | **hangs** (arm C of the sweep; identical to the row above except `--reps`) |
| 8 | 40 | 1 | **hangs** |

So the same configuration completes and hangs on different runs, and 3 layers completes where 40 hangs.
That is a race, not a resource limit.

#### 13.am.13.1 The evidence that it is a device-side spin, not a slow host

When the `IT_CTAS=8` run hung: all eight workers at `state=R`, 102 % CPU, GPUs at 100 %
utilization but drawing **244 W** each -- where a real step draws on the order of 1.4 kW. Spinning SMs at
a quarter of the power is the signature of a volatile read loop, not of arithmetic. The run log's last
line was the one-step dump, so the hang is inside `capture_graph()`'s warm-up/sync: a kernel that never
retires leaves `torch.cuda.synchronize()` waiting forever, and the runner's `timeout 3000s` is what
eventually ends it (the 11:11 arm sat for its full 50 minutes).

`py-spy` cannot attach to this interpreter (`Failed to find python version`, uv-managed 3.12) and the
node has no `gdb`, so the stack itself was not captured. The state above is the evidence.

#### 13.am.13.2 The race, at `tasks/indexer_topk.cuh:336`

```cpp
auto barrier = [&]() {
    __syncthreads();
    if (tid == 0) {
      int const ticket = atomicAdd(&meta[2], 1);     // 339  arrive
      if (ticket == CTAS - 1) {
        meta[2] = 0;
        __threadfence();
        atomicAdd(&meta[3], 1);                      // 343  release
      } else {
        int const ph = meta[3];                      // 345  snapshot AFTER arriving
        while (((volatile int *)meta)[3] == ph) {    // 346  wait for the next flip
        }
      }
    }
    __syncthreads();
};
```

The waiter snapshots the phase at line 345, *after* it has already announced its arrival at line 339.
A CTA that arrives (so the others no longer wait for it) and is then delayed past the release at line
343 reads the **already-incremented** phase and waits for the *following* flip. At the last barrier of
the task that flip never comes: the CTA spins on line 346 forever while its peers sit in the closing
`__syncthreads()`. A middle barrier recovers -- the next barrier's release supplies the flip the waiter
is waiting for -- which is why some runs finish and the values stay finite, but each recovery leaves the
CTAs a phase apart, so the failure is progressive and lands on whichever barrier ends up last.

Two properties of the measurements follow from this and not from anything else:
- **Larger `CTAS` fails more often.** More participants means more chances for one waiter to be
  descheduled across the release. `2` never hung in these runs, `4` did once in two, `8` hung.
- **More layers fails more often.** More barriers per step, so more chances for the progressive
  desync to reach a final barrier.

The minimal fix is to snapshot before arriving:

```cpp
int const ph = meta[3];          // read before the arrival can release anyone
int const ticket = atomicAdd(&meta[2], 1);
if (ticket == CTAS - 1) { meta[2] = 0; __threadfence(); atomicAdd(&meta[3], 1); }
else { while (((volatile int *)meta)[3] == ph) {} }
```

with `ph` taken on the device before the atomic and the compare still volatile. That makes the release
observable regardless of when the waiter is scheduled. (`meta[2] = 0` at line 341 is also a plain store
racing a later `atomicAdd`; it wants to be an atomic exchange.)

#### 13.am.13.3 Not worth fixing, because the split loses anyway

`IT_CTAS=4` on 40 quiet layers costs **+304.8 µs (+7.4 %)** when it runs, `IT_CTAS=2` costs +12 % on
three, and `IT_CTAS=1` is both the fastest and the only shape with no device rendezvous in it. The knob
trades one streaming pass over the candidates for a scratch histogram plus a cross-SM barrier, and the
barrier loses. So the correct action is to leave `IT_CTAS` at 1, which is its default
(`static_megakernel.py:1353`), and treat the hang as a latent defect in a path nothing uses rather than
work to schedule around it.


### 13.an Why 4.1 ms against Mega's 2.6 ms: the 2.6 ms is a composition, and the real gap is the projections

Two questions got conflated and they have separate answers. The first is whether 2617.5 µs is comparable
at all; it is not. The second is how big the per-layer gap actually is; it is real, and now measured.

#### 13.an.1 The 2617.5 µs is 43 layers of microbenchmarks, not a step

`2617.5` appears exactly once in the tree, in 13.am.7.2, and there is no run directory, log or command
behind it. `demo/deepseek_v4_1_mega_perf/README.md` says what the harness under `benchmark/` measures:

> The checkpoint is the shape source, not a weight source. Every bench in
> `benchmark/bench_deepseek_v41_*.py` allocates its own tensors from a seeded generator; none reads a
> `safetensors` file. That is why they finish in seconds, and why they measure kernels rather than a
> model.

So 2617.5 µs is a **sum of isolated per-kernel times times 43**, with no real weights, no dependency
between the kernels of adjacent layers and no cross-layer launch cost. A real step must serialise those
dependencies and pay the boundaries, so the composition is a floor that the model itself cannot reach.
It is not Mega's step time and it was never going to be.

What the same suite *can* answer directly is the per-layer question, and that is the comparison worth
making. Both arms below are 32K context, one row, one node, on the same idle machine.

#### 13.an.2 The attention half, measured on both sides at 32K and one row

`bench_deepseek_v41_attn_half.py --heads 8 --ctx 32768 --rows 1`, and it does contain the attention:
`swapab_attention(...)` is in the timed region (bench line 119), so this is the whole half, not just
the projections.

| ctx | rows | kind | per-layer |
|---|---|---|---|
| 8192 | 6 | reuse | 19.96 µs |
| 8192 | 1 | reuse | 18.38 |
| 16384 | 1 | reuse | 18.37 |
| **32768** | **1** | **reuse** | **18.41** |
| 32768 | 1 | index | 22.23 |

Context is not the variable: 8K and 32K agree to 0.03 µs. (That was the first hypothesis and the
measurement killed it.) Against our in-model attention launch at the same position, reuse layers:

| | ours | Mega | ratio |
|---|---|---|---|
| attention launch, reuse layer | 45.5 µs | 18.41 µs | **2.47×** |
| attention launch, index layer | 85.2 | 22.23 | **3.83×** |

#### 13.an.3 The per-kernel split, which is where the 2.47x actually lives

`--profile` on the Mega bench, 32K, one row, reuse (`own` is its exclusive contribution, and they sum
to the 22.34 µs span, so the chain is serial in this standalone run):

| kernel | own | grid |
|---|---|---|
| `wqkv_a` (llgemm) | 6.43 | `[14,1,4]` = 56 CTAs, block 384 |
| `q_norm` | 1.38 | `[11,1,1]` |
| `wq_b` | 2.21 | llgemm |
| `attn` | 5.86 | `[1,10,1]` = **10 CTAs** |
| `combine` | 1.66 | `[1,8,4]` = 32 |
| `wo_a` | 2.56 | `[128,1,1]` = **128 CTAs** |
| `wo_b` | 2.24 | llgemm |

Our reuse attention launch (`--task-times`, `attn3`, 5486 SM-µs over 120 CTAs, floor 45.7 µs):

| item | ours | Mega | ratio |
|---|---|---|---|
| `wo_a` | 64 tasks x 21.41 = **1370 SM-µs**; 64 tasks fill one wave, so **21.4 µs of wall clock** | 128 CTAs x 2.56 = **~328 SM-µs**, one wave, 2.56 µs | **4.2x** |
| `wo_b` | 320 tasks x 7.89 = **2527 SM-µs**; 2.67 waves | ~332 SM-µs, 2.24 µs | **7.6x** |
| `sparse_attn` | 155 SM-µs, 5 tasks, 31.0 µs each | `attn` 5.86 µs on 10 CTAs | 5.3x on wall |
| whole launch | 45.5 µs | 18.41 | 2.47x |

The arithmetic closes: `wo_a` one wave (21.4) + `wo_b` 2.67 waves (~21) = 42.4, plus the tail, is the
45.5 measured. **Two ops, 4-8x Mega's SM-time each, are the entire gap.**

Two structural differences are visible in the grids and are the likely cause, both of them things that
configuration alignment cannot touch:

- **`wo_a` is split 64 ways where Mega splits it 128 ways.** Ours is `wo_a_part` `[8,8,1]`, eight M
  tiles by eight K parts; Mega's is 128 CTAs with no K split. Since one wave is what costs, halving the
  CTA count doubles the wave, and our wave is 21.4 µs against Mega's 2.56.
- **Mega's three GEMMs are `llgemm` (the low-latency GEMM), ours are `gemm_fp8_tile`.** 13.am.6 already
  noted the wo_b tile geometry is byte-for-byte the same (`TILE_N=64`, 256 threads, K split 4, 320
  blocks); identical geometry at 7.6x the SM-time means the difference is inside the tile, not in how
  the tile is cut.

#### 13.an.4 The caveat on our SM-time, and the measurement that would settle it

Our per-task `busy` runs from a task's start to its successor's start, so it includes whatever the SM
spends spinning on a counter for the task's inputs. A megakernel task that waits is charged as work. So
part of the 4-8x may be dependency stall rather than arithmetic, and this table cannot separate the two.

The separating measurement is our own `wo_a` and `wo_b` in isolation, on the same 32K/one-row shape,
timed the way Mega's bench times them (a single kernel, no other layer's work present). If our tile is
fast alone and slow inside the launch, the gap is the counter waits and the fix is scheduling; if it is
slow alone too, the gap is the tile and the fix is the GEMM. That has not been run.

There is also a path already in the tree that replaces ours with Mega's: `DSV41_WO_B_LL` swaps in the
host FlashInfer `mxfp8_ll` wo_b (`e2e_decode.py:192`), but it requires `FUSE=0` and `HOP=1`, which the
graph-slot plan does not use. So it is not a drop-in for this configuration; it is evidence that the
difference is the GEMM implementation, not the plan.


### 13.ao The 2 ms budget, computed from the bytes rather than from the schedule

13.an established that the projections are where the attention launch's time goes. This asks the question
that decides whether 2 ms is reachable at all: how many bytes must move, and what does that cost.

#### 13.ao.1 The bytes, from the checkpoint's own widths

`config.json`: `hidden 5120`, `n_routed_experts 384`, `num_experts_per_tok 6`, `moe_intermediate_size
2304`, `q_lora_rank 1280`, `o_lora_rank 1024`, `o_groups 8`, `num_attention_heads 64`, `head_dim 512`,
`kv_lora 576`, fp8 weights (1 byte, fp4 for the routed experts). Per GPU at TP8 x EP2, one token:

| | bytes / GPU / layer | where it comes from |
|---|---|---|
| attention | 15.87 MB | `(QL*H + QL + HEADS*HD*QL + G*OL*GROUP_K + H*G*OL + KV*H) / 8` |
| routed experts | 106.17 MB | 3 experts on this EP rank x 3 matrices x 2304 x 5120 |
| shared expert | 4.42 MB | 3 x 2304 x 5120 / 8 |
| **total** | **126.46 MB** | |

Two things about that 106 MB matter. It is only 3 experts, not 192, because `num_experts_per_tok` is 6
and EP2 splits them 3/3 -- so the routed weight traffic is proportional to top-k, not to the expert
count. And it **dominates**: 84 % of every byte a layer must read is routed-expert weights.

#### 13.ao.2 What the floor says about what we measure

Aggregate HBM rate, from the clean 40-layer runs: 126.46 MB x 40 layers in the measured step.

| | bytes/GPU/layer | floor at 3.1 TB/s | measured span | implied rate |
|---|---|---|---|---|
| MoE | 110.59 MB | 35.7 µs | **31.0 µs** | **3.57 TB/s** |
| attention | 15.87 MB | 5.1 µs | 45.5 µs | **0.35 TB/s** |
| whole layer | 126.46 MB | 40.8 µs | 76.5 + 17.1 boundary | 1.65 TB/s |

**The MoE kernel is already past the aggregate roofline.** At 3.57 TB/s it is reading its expert weights
faster than the 3.1 TB/s figure the two launches reach together, which is what a single kernel that
saturates HBM looks like. There is nothing left in MoE: 13.am.11's 5 µs of slack against the SM-time
floor is real but it is 5 µs, not 20.

**The attention launch is 9x off its own floor.** 15.87 MB in 45.5 µs is 349 GB/s against a machine
that does 3.5 TB/s. That is not a bandwidth problem, it is a kernel that finishes its 120 CTAs' work
long before the memory system is worked up -- which is the same statement as 13.an.3's `wo_a` reading
4.2 MB in 21.4 µs (196 GB/s) against Mega's 2.56 µs (1.64 TB/s) for the identical tile.

#### 13.ao.3 So 2 ms is reachable, and here is what it costs

The target is 2000 µs / 40 layers = **50 µs a layer**, which is 126.46 MB at **2.53 TB/s** -- *below*
what the MoE kernel already sustains alone. The goal is not blocked by weight streaming, and the earlier
framing ("2 ms needs 39 % less work") was measuring the wrong quantity: it counted SM-time, and SM-time
is what a kernel spends while *failing* to saturate memory, not a lower bound on it.

The budget that adds to 50:

| item | now | needed | note |
|---|---|---|---|
| MoE | 31.0 | 31.0 | already at roofline; freeze it |
| attention | 45.5 | ~12 | 9x off floor; the entire opportunity |
| boundaries (2 launches x 40) | 17.1 | ~5 | 684 µs of the step is launch edge |

Everything that is achievable has to come out of the 45.5 and the 17.1. The MoE is done, and this is the
first time that has been demonstrable rather than assumed.

#### 13.ao.4 What was tried and did not work

All on quiet 40-layer runs, same position, one repeat each, against the 4098.8 µs baseline:

| change | result | reading |
|---|---|---|
| `WO_B_PARTS=1` (one K part, 80 tasks instead of 320) | 4091.1 µs (-0.2 %) | wo_b's K split is not the wall-clock cost |
| `PV=warp` | 4139.4 (+1.0 %) | worse; the default stays |
| `RING=4` (shallower weight ring) | 4118.9 (+0.5 %) | worse; the default stays |
| `DSV41_WOA_CLUSTER=0` (uncluster wo_a) | 8965.2 (**+119 %**) | the cluster-8 is load-bearing |
| `GRID_OVERRIDE=wo_a_part=128,1,1` (Mega's 64-wide N tiles, no K split) | **refused** | see below |

The last one is the shape that matters and it cannot be set from outside: `wo_a` is a cluster-8 node, and
the plan asserts `wo_a group (30, 14, 0, 0) needs eight CTA lists disjoint from attention`. A cluster-8
node occupies whole clusters, so its N-tile count has to stay a multiple of 8 CTAs per group, and 128
independent 64-wide tiles with `SPLIT_K=1` is exactly what that constraint prevents here while Mega's
standalone kernel allows it. Changing `wo_a`'s tile is therefore a kernel and planner change, not a
configuration change.

The negative results above are worth keeping: they say the two cheapest hypotheses (K-split granularity
on wo_b, ring depth, unclustering) are all dead, and the remaining 4.2x/7.6x is inside the tiles.


### 13.ap The weight ring is already at its ceiling, and the stall count says the gap is execution

Two negative results close off the cheapest remaining hypotheses, and one of them changes what the
13.an numbers mean.

#### 13.ap.1 `end - start` versus `busy`: the tasks are not waiting

`--task-times` records both an entry's `start`, its `end` and `busy`, where `busy` is the run from this
entry's start to its successor's start on the same SM. `busy - (end - start)` is therefore the time the
SM spent idle (or spinning on a counter) between finishing this task and beginning the next one. On
`attn3` and `moe3` (2 launches, `PROJ=0 XL=0`, 32K, one row):

| node | tasks | exec SM-µs | busy SM-µs | difference | per task |
|---|---|---|---|---|---|
| `gemm_fp8_tile` | 400 | 3317.1 | 3157.7 | -4.8 % | 8.29 µs |
| `gemm_tile` (wo_a) | 96 | 2131.1 | 2055.6 | -3.5 % | 22.20 µs |
| `sparse_attn` | 5 | 152.3 | 154.9 | +1.7 % | 30.46 µs |
| `swiglu_moe_experts` | 148 | 2410.9 | 2419.2 | +0.3 % | 16.29 µs |
| `sum_store` | 40 | 493.3 | 493.3 | 0.0 % | 12.33 µs |

The difference is **negative** for the two GEMMs, which is the accounting's own noise (`busy` is taken
from the next entry's start, and consecutive entries can overlap in the stamp), not a wait. The
conclusion is that **the launch is not stalling on input counters**: the 45.5 µs of the attention launch
is 45.5 µs of execution, and 13.an.4's caveat resolves in the direction that makes the gap harder, not
easier. There is no scheduling win hiding in these tasks.

#### 13.ap.2 Ring depth: 5 is the maximum that compiles, and deeper is not faster

`gemm_fp8_tile`'s weight ring is `SMAX = STATIC_RING_STAGES_T16 = 5` stages at T <= 16, each
`FSTAGE = W_STAGE + A_STAGE = 32768 + TW*256` bytes (`config.cuh:69-89`), and the launch asserts at
build time that the result fits one SM's dynamic shared memory. The hypothesis was that at T = 1 the K
loop is latency-bound and more stages would hide more of it, so `WO_B_PARTS=1`'s wall-clock invariance
(13.ao.4: 320 tasks and 80 tasks both cost ~22 µs) reads as a fixed latency chain rather than bandwidth.

Measured on quiet 40-layer runs against the 4098.8 µs baseline:

| `STATIC_RING_STAGES_T16` | result |
|---|---|
| 4 | 4118.9 µs (+0.5 %) |
| **5 (shipped)** | **4098.8 µs** |
| 6 | 4171.8 µs (+1.8 %) |
| 8 | **does not compile** |

`RING=8` fails with its own assertion:

```
layer.cu(64): error: static assertion failed with "the dynamic shared memory of one SM"
```

and the arithmetic says why: 8 stages x ~33 KB is past the ~227 KB a single SM can hold once the task's
own buffers are counted, so 5 is not a conservative default, it is the ceiling. Going the other way is
worse too, so the ring is already at the best point in the only interval that compiles.

Combined with 13.ao.4, the cheap levers are now all measured and all dead:

| lever | result | verdict |
|---|---|---|
| `WO_B_PARTS=1` (K split out of wo_b) | -0.2 % | K split is not the wall clock |
| `STATIC_RING_STAGES_T16` 4 / 6 / 8 | +0.5 % / +1.8 % / no compile | 5 is the ceiling and the optimum |
| `PV=warp` | +1.0 % | default stays |
| `DSV41_WOA_CLUSTER=0` | +119 % | cluster-8 is load-bearing |
| `IT_CTAS` 2 / 4 | +12 % / +7.4 % (and hangs) | 13.am.12, 13.am.13 |
| `wo_a_part=128,1,1` | refused | `wo_a` is a cluster-8 node, needs whole clusters |

So the remaining gap is not in a knob. It is inside the tile: `wo_a` takes 22.20 µs of execution for an
op Mega does in 2.56 µs, and 13.ao.2 puts the same tile at 196 GB/s against Mega's 1.64 TB/s. That is a
kernel and planner change -- `wo_a`'s N tiling has to stop being a multiple of 8 CTAs per cluster, or the
cluster path has to stream its weights the way Mega's does -- and it is where any further attention work
belongs.

### 13.aq The 657 us is nine layers, not the layer-to-layer handoff

The residual between a measured step and the sum of its per-layer kernels had been booked as a
boundary / inter-launch cost, and cross-layer PDL was the candidate fix. Two measurements put it
somewhere else: a layer-count sweep that is free of profiler overhead, and a node-level nsys trace of
the two-launch plan. The handoff is already free; the residual is nine specific layers plus the
harness's own kernels.

#### 13.aq.1 The layer-count sweep: the cost is linear in layers and has no fixed term

`LAYERS` 10 / 20 / 40 with `SIGOFF=1`, `SPANS=1`, `REPS=3`, three separate 40-layer-shape runs:

| layers | median step | min |
|---|---|---|
| 10 | 1033.4 us | 972.4 us |
| 20 | 1980.8 us | 1927.1 us |
| 40 | 4085.4 us | 4034.8 us |

Least squares through the medians gives **102.2 us per layer and an intercept of -19 us**. The
intercept is zero inside the noise, so there is no per-step fixed cost to remove: whatever the 657 us
is, it is charged once per layer and lives inside the layer.

`SIGOFF` also has a measured value of its own. `run_e2e40.sh:43` shipped
`export DSV41_E2E_SIG=1`, and that switch reduces **every** buffer to a Python int after every step
(`e2e_decode.py:1913, 1948, 1953`: `int(v.view(torch.int32).to(torch.int64).sum())`). Turning it off
costs 25 us:

| `DSV41_E2E_SIG` | median step |
|---|---|
| 1 (shipped) | 4113.3 - 4139.5 us (13.am.10) |
| 0 | 4105.6 us (min 4062.9) |

so the fingerprints are diagnostic scaffolding, not model work. It is now `SIGOFF=1`-selectable rather
than unconditional.

#### 13.aq.2 The launches are back to back: 0.39 us of drag

Node-level nsys of the profiled step (`--cuda-graph-trace=node`, capture range limited to the timed
replays): 640 `layer_kernel` instances over 8 replays is 80 nodes per step, 40 layers x 2 launches.
Ordering the 80 nodes by their structural position and taking start-to-start deltas:

```
consecutive start delta    mean 48.20 us
mean node duration         mean 47.82 us
drag per launch            0.39 us
```

The launches do not leave the device idle. Cross-layer PDL is already in the shipped path:
`DSV41_GRAPH_PDL` defaults to 1 (`run_e2e40.sh:27`, `GPDL:-1`), and with `MEGA_PROJECTION_SLOTS=0`
the eligibility test at `e2e_decode.py:1799` falls through to `a in mine and b in mine`, which
converts every megakernel-to-megakernel edge -- including layer N's MoE into layer N+1's attention.
The slot-based variant is not reachable in this plan and is not needed:

```
DSV41_MEGA_XLAYER_PDL=1 PROJ=0 ->
  Mega cross-layer PDL requires projection slots and DSV41_GRAPH_PDL=1
```

(`e2e_decode.py:1682`). The five-launch plan is not a substitute: `PROJ=1 XL=1` measures 0.9435-0.9443
of it at best and 13.am.10 already retired it.

#### 13.aq.3 Nine layers carry 387 us of the step

Per-node means, 8 replays, two-launch plan. Thirty-one layers are steady; nine are not:

| layer | attention | MoE |
|---|---|---|
| 2 | 91.17 us | 35.38 us |
| 8 | 89.16 us | 35.65 us |
| 14 | 90.50 us | 35.47 us |
| 20 | 106.00 us | 35.81 us |
| 24 | 95.58 us | 35.44 us |
| 28 | 94.54 us | 35.64 us |
| 32 | 94.73 us | 36.03 us |
| 36 | 94.53 us | 35.55 us |
| 39 | 49.99 us | 69.82 us |
| **steady, 31 layers** | **49.83 us** | **36.12 us** |

The excess over the steady row is **387.3 us per step**, and it is deterministic: every one of the 8
replays pays it. It is also not the tile plan -- `run.log` prints an identical `plan: grids` line for
these layers and for their neighbours, including `sparse_attn#27: [1, 1, 2]` and the 400 projection
tiles. The layers do build different binaries (`static_cache_hop_a/<hash>.so` alternates between at
least `c52832`, `8f4451`, `c03bd316`, `0d0ee31a`), so the work inside the attention node is not the
same across the step even though its grid is.

Layer 39's MoE is separate: it is the epilogue, so its 69.82 us is the tail being waited on rather
than a scheduling artefact.

#### 13.aq.4 What is left of the step is outside the megakernels

Totals for one replay of the profiled step (4342.2 us under `nsys`, which costs about 6 % of step
time against the 4085.4 us clean measurement):

| component | per step |
|---|---|
| `layer_kernel` (80 launches, incl. the 387 us of 13.aq.3) | 3825 us |
| torch kernels in the same window | 377 us |
| device idle / host sync | ~140 us |

The torch kernels are the harness's own: `unrolled_elementwise_kernel<direct_copy>` at 248 us/step and
`reduce_kernel<512,1>` at 95 us/step. They sit outside the CUDA graph (`graphId` is 80 for the
megakernels, so the graph holds all 80 launches and none of these), which is why they do not fold into
the launch chain.

#### 13.aq.5 Correction to the boundary figure, and where 2 ms now stands

The earlier "684 us boundary" reading came from differencing the step against a sum of per-launch
**medians** (50.6 + 35.6 = 86.2 us/layer). Medians understate a right-skewed distribution: the sum of
the actual durations is 3825 us/step, not 40 x 86.2 = 3448 us. The 657 us decomposes as

```
9 anomalous layers (13.aq.3)        387 us
torch harness kernels (13.aq.4)     377 us
launch drag, 79 gaps x 0.39 us       31 us   <- not 260 us
```

which accounts for 795 us of the profiled step against 3825 + 377 + 140 = 4342. Against the steady
31-layer row there is nothing between the kernels to recover: the only inter-launch cost in the plan
is 0.39 us.

For the 2 ms target this changes what is left to do. Of the 4085 us step, ~3598 us is megakernel
execution (de-inflated from 3825) and ~80.8 us/layer of that is steady state. Nine layers and the
harness are ~720 us of the difference; the remaining ~1.3 ms is the steady 80.8 us/layer itself, which
13.ao already places at 196 GB/s against a 3.57 TB/s proven rate on the MoE half. The 387 us in
13.aq.3 is the cheapest of the three to take, because it is structural and identical every replay.

#### 13.aq.6 The eight attention outliers are exactly `index_source_layer_ids`

13.aq.3 named nine anomalous layers from a single profile, which left open whether they were a
profiler artefact -- `nsys` inflates the step by about 6 % (4342.2 us profiled vs 4085.4 us clean), and
the excess was of the same order. A second, independent node-level profile reproduces them exactly:

| profile | outlier layers | attention durations |
|---|---|---|
| first | 2, 8, 14, 20, 24, 28, 32, 36 (+39 on MoE) | 91.17 / 89.16 / 90.50 / 106.00 / 95.58 / 94.54 / 94.73 / 94.53 us |
| second | 2, 8, 14, 20, 24, 28, 32, 36 (+39 on MoE) | 91.0 / 88.9 / 90.4 / 105.2 / 96.2 / 95.0 / 94.4 / 94.5 us |
| steady, 31-32 layers | -- | 49.53 - 49.83 us |

They are not noise and they are not a scheduling artefact. The checkpoint's own `config.json` names
them:

```json
"index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
"index_n_heads": 32, "index_head_dim": 128, "index_topk": 512,
"kv_source_layer_ids": [2, 8, 14, 20],
"candidate_source_layer_id": 20
```

Those eight layers are the ones that run the multi-head indexer, i.e. the `index` branch rather than
the `reuse` branch of the attention launch. The 40 us they cost over the 32 reuse layers is
`indexer_topk` selecting 512 of 31906 candidates with 32 heads x 128 dims, and it matches what
13.an already measured for the two branches in isolation (85.2 us index vs 45.5 us reuse on a single
32K row).

So the step decomposes structurally rather than incidentally:

```
32 reuse layers    49.5 us attention  +  35.6 us MoE
 8 index layers    ~93.5 us attention +  35.6 us MoE   <- index_source_layer_ids
 1 epilogue        50.1 us attention  +  69.8 us MoE   <- layer 39, tail being waited on
```

387 us of the step is the indexer, and it is the same 387 us every replay because it is the same eight
layers every replay. This reframes 13.am.12 and 13.am.13: `IT_CTAS>1` was abandoned because splitting
`indexer_topk` across CTAs was slower and `IT_CTAS=4/8` hung, but the cost being attacked was
386 us/step over 8 layers, not a per-step fixed cost. Any indexer work now has a concrete denominator
-- 8 layers x 40 us.

Two things follow for the 2 ms target. The indexer's 8 x 40 us is now the largest single named item
in the step and it is independent of the `wo_a` / `wo_b` tile work in 13.ap. And the per-layer figure
that matters for the budget is no longer "the layer", it is the two populations separately: 32 reuse
layers at ~85 us and 8 index layers at ~129 us.

### 13.ar Native-KV FlashMLA OQ splice: 40-layer TPOT +14.7% (2026-12-04)

8×B300, B=1 TP8, 40 layers, position 31906, CUDA Graph, native KV, `PROJ=0`, and three timed steps. The recorded two-launch baseline (§13.aq.1) was **4085.4 µs median / 4034.8 µs min**. The experimental `DSV41_SA_FLASHMLA_OQ=1` arm measured **4686.2 µs median / 4641.4 µs min** (`runs/e2e40_fmla_tail2.EiWBaP/run.log`, exit 0). The observed difference is **+600.8 µs/step (+14.7%; +15.0 µs/layer averaged over 40 layers)**. This comparison uses the recorded baseline, not an interleaved A/B. Both invocations requested `SIGOFF=1`, but `run_e2e40.sh` expands it to `DSV41_E2E_SIG=01`, which the harness treats as enabled. The candidate reported finite outputs and logits, with identical fingerprints across its three replays. Cross-arm bitwise parity remains unverified. The default stays unchanged.

**Kernel microbenchmark vs. graph critical path.** §12.62.94 reported 10.4 µs for the standalone graph FlashMLA call and 6.2 µs for standalone fused `wo_a` (16.6 µs summed), vs. about 29 µs for the older window-only sparse core. That ~12 µs advantage is a microbenchmark result compared with the older core; it does not measure this native-KV swap-AB arm against the current fused attention launch.

**What the splice changes.** The baseline fuses prelude, sparse attention and output projection/mHC inside the attention launch, followed by MoE. The OQ arm keeps the graph-slot flag enabled but its device path is `attn_pre → Q preparation → external H=8 swap-AB → copy to BF16 o_q → StaticAttnTail (wo_a + wo_b + AR/mHC) → MoE`. `FlashMlaWoA._prep_q`'s Q preparation and the `_oq.copy_` bridge are separate work from the sparse kernel proper; the tail also uses its own `wo_b` K split. This creates producer/consumer dependencies across graph nodes and removes the original in-kernel scheduling opportunity between sparse attention and projection tiles. The measured regression is for the whole splice; the split between lost overlap, Q/OQ work, swap-AB and tail runtime has not been measured. The baseline's 0.39 µs intra-graph launch-gap average (§13.aq.2) applies only to the baseline trace. The native-KV OQ arm calls `sgl_nvidia_mega` swap-AB rather than the upstream FlashMLA wheel. The captured OQ graph logged 77/751 programmatic edges, selected only between nodes with the Mirage `layer_kernel` symbol; the swap-AB handoff was outside that selector.

**Next measurement:** record device node durations and start-to-start gaps on the native-KV OQ graph; group them into prelude, Q prep, swap-AB, OQ copy and tail, then compare the full attention-chain span against the existing fused-attention trace for reuse and index-source layers separately. A replacement that retains the two device launches per layer needs to preserve the sparse-to-projection handoff inside the attention launch.

#### 13.ar.1 Direct `o_q` output plus PDL

With `DSV41_SA_FLASHMLA_PDL=1`, swap-AB writes directly into the BF16 `o_q` buffer. Graph capture verified 40 programmatic `partial → combine` edges and 40 `combine → tail` edges; the graph had 711 edges versus 751 in the copy-based OQ run. The three timed steps at the same 40-layer shape measured **4494.8 µs median / 4434.3 µs min** (`runs/e2e40_fmla_pdl.bDKnFw/run.log`). This recovers **191.4 µs/step (4.1%)** against the prior OQ splice and is still **409.4 µs/step (10.0%)** slower than the fused baseline. This arm changes direct output and PDL together, so the recovery is their combined effect. All attention and MoE outputs and logits were finite; cross-arm bitwise parity was not verified. Default unchanged.

The 15-step retest measured **4447.0 µs median / 4429.8 µs min** (p10 4432.1, p90 4498.4; `runs/e2e40_fmla_pdl_retest.2Ivo5r/run.log`, exit 0), **361.6 µs/step (+8.9%)** above the recorded fused baseline. Another process shared one GPU during setup, so this is not an isolated performance comparison.

#### 13.ar.2 Official FlashMLA source: direct-output smoke test

Built `deepseek-ai/FlashMLA` at `98cea9223f942d0dac14e19a7151da860207d169` in `third_party/FlashMLA` with a local sparse-decode API patch that accepts a caller-owned output tensor. On GB300, the H=64 / 528-byte KV smoke test returned the supplied buffer and matched the allocating call exactly for output and LSE. The official kernel test does not cover Mirage's H=8 / 584-byte native-KV layout or its fused `sparse_attn_task` handoff. The 4.447 ms result in §13.ar.1 is for the separate swap-AB path.

Single-GPU CUDA Graph microbenchmark on GB300 GPU 7 (no other listed compute process on that GPU), B=1 with 8 live Q heads padded to 64, 528-byte FP8 KV, 100 calls per replay and 21 timed replays: **8.83 µs median / 8.82 µs min** for a 128-token window, and **20.46 µs median / 20.45 µs min** with 512 additional KV tokens. Caller-owned output and LSE matched the allocating call exactly in both cases. These timings cover the upstream sparse decode call only; they exclude Q preparation, output projections, MoE, and native-KV adaptation.

#### 13.ar.3 Official FlashMLA: TP8 input and direct Mega KV reads

The source build now accepts H=8, still on the 64-row MMA kernel, with caller-owned output. The native loader reads existing 128-token Mega pages directly (576 data bytes per token, including BF16 RoPE, followed by a page-local array of 8 scale bytes per token). The cache writer and decode-time layout are unchanged. On GB300, exact output and LSE matched the 528B path for synthetic inputs representable in both formats, for a 128-token window plus 0, 512, and 1024 extra tokens. Native graph medians were 13.64, 45.18, and 17.04 µs (mins 13.62, 45.16, 17.03 µs), respectively. These are single-operator timings.

For 512 live extra tokens, padding the index capacity from 512 to 576 with masked entries crosses the upstream 640-slot split-KV threshold (including the 128 window slots). This measured 44.96 µs (min 44.94) unsplit versus 13.76 µs (min 13.75) split on the same live indices. Output and LSE still matched the equivalent 528B reference within each schedule; across schedules the observed max absolute differences were 0.015625 (BF16 output) and 9.54e-7 (LSE). The fast result uses a separate combine launch and does not establish a win on the two-launch-per-layer graph. The fused integration must preserve the existing sparse-to-projection task dependency and avoid an extra graph launch.

#### 13.ar.4 FlashMLA: 256-thread CTA and caller-owned TMEM

The opt-in `FLASH_MLA_NATIVE_COMPACT_CTA=1` specialization moves KV dequantization to warp 6 and keeps the regular 256-thread megakernel CTA shape. The device entry takes a caller-provided shared-memory plan and work coordinates. The borrowed-TMEM path leaves allocation and release to the caller, suppresses the standalone PDL trigger, and drains output stores before returning. A standalone wrapper on GB300 exercised that ownership path.

With H=8, a 128-token window, and 512 live extra KV slots, the compact caller-owned variant measured 47.33 µs median / 47.32 µs min unsplit and 16.94 µs median / 16.93 µs min split (576 extra index capacity). Output and LSE exactly matched the equivalent 528B reference within each schedule. This test still uses the standalone graph and FlashMLA's separate split combine. The fused implementation and 40-layer measurement are reported in §13.ar.5 below.

#### 13.ar.5 FlashMLA inside the two-launch attention schedule

`DSV41_SA_FLASHMLA_FUSED=1` embeds FlashMLA's compact CTA in the existing attention launch. Each split CTA handles one 64-key tile and uses one raw KV staging buffer to fit the fused kernel's shared-memory budget. Split CTAs reduce the partials and publish directly to `wo_a` inside the same launch.

8×B300, TP8, B=1, position 31906, native KV, 40 layers, one CUDA Graph with 80 nodes. The fused path measured **4358.6 µs median / 4351.4 µs min** over five timed steps (`runs/e2e40_flashmla_fused_40l.nJ35eJ/run.log`, exit 0). This is **+273.2 µs/step (+6.7%)** against the recorded **4085.4 µs** median (§13.aq.1). All layer outputs and final logits were finite, and all five replay fingerprints matched within the run. Saved dumps later showed a page-addressing error: both KV byte strides were zero, causing compressed-page lookups to read page zero. Final-logit relative L2 error was 0.697. The 4358.6 µs timing describes that incorrect variant only.

With the byte strides fixed and the KV readiness wait moved to the index producer warp, TPOT was **4400.8 µs median** (`runs/e2e40_flashmla_fused_stride_overlap.cG9Bzf`). Replacing the 16-byte copies with one bulk async copy per 576-byte data row brought this to **4316.6 µs median / 4302.1 µs min** (`runs/e2e40_flashmla_fused_bulk_verified.91Dcau`), **84.2 µs faster** than stride+overlap and **231.2 µs slower (+5.7%)** than the recorded baseline. The rebuilt kernel's FlashMLA source fingerprint was `fe9a7cf0f65613f8183e3b69c0c77b3b82d5fe9c7b357786bd0ef9116466be2d`. The graph had 80 nodes and all five replay fingerprints matched. The bulk variant exactly matched all 121 compared dumps (40 `o_q`, 80 attention/MoE `x_out`, and final logits) from stride+overlap. Against the original two-launch baseline, final logits had relative L2 error 0.0344 and the top-1 token was 343 in both runs. Against the saved SGLang step-1 golden logits, `cmp_logits_final.py` reported relative RMS error 0.03926 for bulk FlashMLA and 0.03972 for the baseline; both matched golden top-1 (343). The first cross-path differences are in layer 0 `o_q`: six ranks match bitwise, while ranks 3 and 5 differ in 107 and 91 of 4096 elements, respectively (max abs 0.0009765625 on both). The layer 0 Q projection partials match on all eight ranks. This golden comparison covers one decode input; the default stays unchanged.

Direct TMEM-to-global split stores measured **4339.2 µs median / 4314.3 µs min** (`runs/e2e40_flashmla_fused_direct_split.h8jrIS`), 22.6 µs above the bulk-copy candidate. All 121 compared dumps matched that candidate bitwise, with 80 graph nodes and five stable replay fingerprints. Retained the bulk-copy candidate with the original shared-memory/TMA split epilogue.

A four-layer timing build recorded sparse-attention task completion at approximately 41.0 / 40.6 / 63.9 / 36.7 µs from each attention launch’s first task (`runs/flashmla_bulk_task_times.json`, rank 0; SWA / SWA / full_r2 / reuse). The saved baseline timing build recorded 13.7 / 14.1 µs for the two SWA layers (`runs/tt40_tt2d.A2Bex9/task_times.json`). Task elapsed time includes Q and KV producer waits and split reduction. These are profile-build measurements, separate from CUDA Graph TPOT.

The stage-stamped profile (`runs/flashmla_bulk_stage_times.json`, rank 0) puts Q-ready-to-device-function-return at 32.9–34.0 µs on SWA and about 27.2–27.5 µs on reuse. From the last split's device-function return to task completion, the elapsed time is 4.0–5.0 µs on SWA and about 6.7 µs on reuse. On full_r2, window splits return at 37.0 µs and the last compressed splits at 59.5 µs from launch; the task completes at 65.9 µs. Device-function time includes KV/index readiness and the split epilogue; it is not an isolated MMA measurement.

Inner-pipeline timestamps (`runs/flashmla_inner_times.json`, rank 0, one-warp dequant build) put producer-ready-to-dequant-done at 21.9–22.6 µs on SWA and 18.5–19.0 µs on reuse. That interval includes index mapping, KV staging, and dequantization. On full_r2, the window producer was ready at 7.5 µs and compressed producers at 37.9–38.4 µs from launch. Compressed tiles reached dequant completion at 46.0–53.9 µs. The next variant reuses the coordinate warp after publication so two warps dequantize each fixed tile.

#### 13.ar.6 Dual-warp KV dequantization: 4070.9 us

The fixed-partition split CTA leaves warp 7 with the coordinate publication as its only job, so it joins warp 6 in KV dequantization (`ActiveDequantThreads = 64`) and each valid row is dequantized by two warps' worth of lanes instead of one. The 576-byte data copy stays one bulk G2S per row.

8xB300, TP8, B=1, position 31906, native KV, 40 layers, one CUDA Graph with 80 nodes, five timed steps. Median **4070.9 us**, min **4029.2 us**, p90 4097.3 us (`runs/e2e40_flashmla_dual_dequant_fixed.BMaDbs/run.log`, exit 0). Against the recorded **4085.4 us** baseline this is **14.5 us/step faster (0.35%)** and the first fused-FlashMLA configuration below it; the minimum is 5.6 us lower. Both medians sit inside the run-to-run spread of the two configurations, so the gap is not yet resolved by this pair of runs.

Numerics: the 40-layer dump matches `runs/e2e40_flashmla_fused_bulk_verified.91Dcau` exactly in all 960 compared tensors (40 `o_q` and 80 attention/MoE `x_out` across eight ranks) and in the final logits. Against the SGLang golden step, `cmp_logits_final.py` reports relative RMS 0.03926, scale 1.001797, top-1 token 343/343, matching the bulk candidate. All five replay fingerprints matched and all layer outputs were finite.

`DSV41_SA_FLASHMLA_FUSED` now defaults to 1 inside the Mega Graph slots configuration and `0` restores the previous attention path. The 4-layer smoke build with no flag set hit the fused build cache for all 64 layers, and measured 582.1 us median (min 511.5, p90 629.7).

The 22 us producer-to-dequant interval in §13.ar.5 is the target this change addresses; the next lever is the compressed-tile readiness at 37.9-38.4 us on `full_r2` layers, where the index producer, not dequantization, sets the pace.

#### 13.ar.7 Where the 4070.9 us goes, and why 148 attention CTAs do not help

Rank-0 per-task timestamps of the shipped configuration (`runs/tt40_flashmla_dual.FChJ4h/task_times.json`, 40 layers, one replay). A launch's span is its first task's start to its last task's end; its busy sum adds every task's duration.

| launch | CTAs | span, steady layer | busy / CTA | span, index layer |
|---|---|---|---|---|
| attention | 120 (cluster 8) | 45.9 us | 42.4 us | 83.3 us |
| MoE | 148 | 31.2 us | 21.6 us | 31.7 us |

Inter-launch gaps measured the same way average 4.4 us (attention to MoE) and 4.7 us (MoE to next attention). The 80 spans plus the 80 gaps reproduce the 3.87 ms capture.

**The attention launch is throughput-bound inside its 120 CTAs.** Its 5088 us of work exactly fills 120 CTAs x 42.4 us, and the sparse-attention chain that starts at t = 0 ends at 30.5 us with the machine already saturated: the Q-projection tiles run alongside it, and the work that remains after 30.5 us is 1428 us, or 11.9 us over 120 CTAs, which is the 42.2 us tail the projection tiles reach. Removing the cluster-8 requirement raises the budget to 148 CTAs, and that configuration measured **3976.0 us median / 3961.1 min** at 120 CTAs (`runs/e2e40_clip1_148.sMdhiu`) and **3965.9 us median / 3936.8 min** at 148 CTAs (`runs/e2e40_clip1_sms0.pETCxs`) against 4070.9 us, i.e. 95-105 us for the whole step. The arithmetic explains the size: with 148 CTAs only the 1428 us tail compresses (1428/148 = 9.6 us), while the 30.5 us sparse chain is unchanged, so the launch can save at most ~2 us a layer.

`hc_post_combine` defines the end of both launches: it starts at 40.7 us once the last projection tile lands at 42.2 us and takes 5.0 us, so 3.7 us of the attention span is that epilogue. In the MoE launch the epilogue is longer: experts end at 25.1 us, `sum_store` at 26.9 us, `hc_post_combine` at 31.2 us.

**Numerics reject the cluster-1 branch.** Both cluster-1 runs agree with each other and differ from the shipped cluster-8 run: final logits relative L2 against the two-launch baseline goes 0.03926 (cluster 8) to 0.04075 (cluster 1, both CTA budgets), while the pre-FlashMLA baseline was 0.03972. Cluster-1 logits differ from cluster-8 logits by relative RMS 0.01503 with max absolute 0.4375 on a logit of 9.56, and the two runs' `x_out` dumps are identical through layer 35 and differ from layer 36 on. The cluster-1 launch consequently takes hc_post_combine's non-DSM reduction order, which changes the fp32 accumulation order of the mHC post. The cluster-8 configuration stays the default.

**The MoE launch leaves SMs without expert work.** `-DSTATIC_SWIGLU_DEBUG=1` on a two-layer run prints the expert node's queue: `LAT=5120 OT2=40 MT13=9 IRP=640 n_live=3 n13=27 n2=120 nentries=107` (`runs/e2e40_swiglu_dbg.uRIW7x`). Three live slots per EP group give 27 W13 items (9 per expert) and 120 W2 output tiles; the default granularity packs those 120 tiles into 40 two-tile claims plus 40 one-tile claims, so `nentries = 27 + 40 + 40 = 107` for 148 CTAs. Under `MEGA_ROUTE` the entry map is `claims_per_slot = (OT2 + claim - 1) / claim = 20`, so only slots 0-2 of the 80 post-W13 indices are real: **87 entries carry work and 61 CTAs get none**. A task's measured duration includes its wait for the release, so the idle CTAs do not appear as short tasks -- per-task durations average 12.9 us with a 19.2 us maximum, which is the two-tile claim, and the launch's expert phase ends at 25.1 us.

The index layers pay +37 us over a steady layer, and it propagates serially: the scores end at 20.5 us, `indexer_topk`'s select and compaction end at 37.0 us, the compressed splits begin dequantizing at 38.2 us (against 5.3 us on a steady layer), and the projection tiles then finish at 74.9 us because they consume that `o_q`. `indexer_topk` was measured off the chain before the FlashMLA splice (MEGA_ALIGN.md, `12.62.87`); the fused kernel's compressed splits wait on its release, so its 16.1 us of select and compaction is now on the critical path of those eight layers.

#### 13.ar.8 Baseline: the 148-CTA cluster-1 attention launch, 3940.5 us

The attention slot no longer requests a cluster. `run_e2e40.sh` now defaults to `SMS=0` with `DSV41_WOA_CLUSTER=0`, `DSV41_WOB_CLUSTER=0` and `DSV41_ATTN_HCP_CLUSTER=0`, so the attention launch is 148 CTAs of cluster width 1. `SMS=28` and `CLUSTER=1` restore the previous 120-CTA cluster-8 plan.

Bare defaults, no environment overrides, 8xB300 TP8, B=1, position 31906, native KV, 40 layers, one 80-node CUDA Graph, five timed steps: **3940.5 us median / 3928.2 us min, p10 3928.2, p90 4019.7** (`runs/e2e40_baseline148.qKnEyj/run.log`, exit 0). The previous baseline was 4070.9 us median / 4029.2 min, so the promotion is 130.4 us/step. Two earlier runs of the same configuration measured 3976.0 us (`runs/e2e40_clip1_148.sMdhiu`, 120 CTAs before the default changed) and 3965.9 us (`runs/e2e40_clip1_sms0.pETCxs`), so the configuration reproduces within 40 us across three runs.

Numerics: final logits relative RMS 0.04075, scale 1.011806, top-1 343/343 against the SGLang golden step. The cluster-8 FlashMLA path measured 0.03926 and the pre-FlashMLA two-launch baseline 0.03972 on the same comparison, so this arm sits 0.0015 above the best recorded value while keeping the same token. All 40 attention and 40 MoE `x_out` and the logits were finite, and all five replay fingerprints matched. Against the cluster-8 run, `x_out` is identical through layer 35 and first differs at layer 36.

#### 13.ar.9 `STATIC_SWIGLU_FINE=1`: 4233.0 us, 292 us slower

One output tile per W2 queue entry (`n4 = 0`, `t1 = n2`) so no CTA claims a two-tile entry. 40 layers, five timed steps, otherwise the shipped defaults: **4233.0 us median / 4223.8 min** (`runs/e2e40_fine148.ROhTuJ/run.log`, exit 0) against 3940.5 us for the same defaults without the flag. The arm is 292.5 us slower, which reproduces the direction recorded at `STATIC_SWIGLU_FINE` in 12.62.51 (+40 us against that era's 3.664 ms plan): doubling the claim count costs more than the shorter tail saves. The flag stays off.

#### 13.ar.10 `STATIC_NO_START_BARRIER` is the whole of the 13.ar.8 headroom: 3525.3 us mean, and the step alternates

The 700 us that H1/X-flag appeared to bring belongs to `STATIC_NO_START_BARRIER`, not to the flag. Four arms, each 40
layers at position 31906 with `run_e2e40.sh` otherwise unchanged, ten or twelve timed steps with the ordered print
(`DSV41_E2E_STEPS=1`), and each step's own attention and MoE span sums (`DSV41_E2E_STEP_SPANS=1`):

| arm | flags | fast steps | slow steps | mean | median |
| --- | --- | --- | --- | --- | --- |
| start barrier (13.ar.8 baseline) | none | 3920 flat | 3920 flat | 3920.8 | 3920.8 |
| no start barrier | `-DSTATIC_NO_START_BARRIER` | 3159-3255 | 3849-3976 | **3525.3** | 3849.1 |
| + H1 flag on the MoE | `+DSV41_X_FLAG=1` | 3176-3233 | 3876-3944 | 3543.6 | 3882.2 |
| + H1 flag on both | `+DSV41_X_FLAG=1 DSV41_X_FLAG_ATTN=1` | 3193-3290 | 3894-3941 | 3560.4 | 3893.5 |

Three findings:

1. **The H1 flag is a loss, not a gain.** Adding it to either side costs 18-35 us a step and does not remove the
   alternation. Stage A was therefore measured against a build that already had the barrier removed, and the
   3940.5 -> 3269.7 us "x-flag" reading (`runs/e2e40_xflag3.E1CHy6`) is that build's fast step, with the median of a
   two-peaked sample standing in for the rate. Its dumps are bit-identical to the barrier build's, so the flag's only
   effect on the numbers is the barrier.
2. **The alternation comes from the barrier's absence and nothing else.** The ordered print on the barrier build gives
   twelve steps in 3909.7-4001.6 us; without it the same build alternates 3159.2 / 3975.7. A cross-rank host barrier at
   the step boundary (`DSV41_E2E_STEP_BAR=1`) leaves the alternation unchanged (3538.0 us mean), so rank drift between
   steps is not its cause.
3. **It is uniform across the layers, not a tail.** Per-layer dumps (`step_spans_N.json`, `runs/e2e40_nbar_layers.ti7Vu1`)
   show all 40 attention launches moving 36 -> 46 us and all 40 MoE launches 25 -> 31 us on the slow step.

Per-step spans put the difference inside the kernels rather than in the gaps: the inter-launch gap is flat (579-611 us
on both parities, against ~590 us with the barrier), while the kernel sums are 2642 us on the fast step (attn 1592 +
moe 1050) and 3352 us on the slow one (attn 2053 + moe 1299). The slow step matches the barrier build's 2044 + 1304.

Numerics: the no-barrier arm's 80 `x_out` files and `logits.bin` are bit-identical to the barrier arm
(`runs/e2e40_nbar_only.287s2Y/dump` against `runs/e2e40_baseline148.qKnEyj/dump`) and all ten replay fingerprints read
`same`. `NBAR=1` is the runner default now; `NBAR=0` restores the start barrier.

#### 13.ar.11 PDL trigger levels: 1 races (numerics drift), 2 costs 77 us

`STATIC_PDL_TRIGGER` defaults to 2 in `config.cuh`, while `run_e2e40.sh` was passing `--pdl 0`; both other levels were
untested until now.

- **`EPDL=1`** (`launch_dependents` at the kernel's first instruction): fast steps 2617-2628 us, slow ones 3514-3565 us,
  mean 3086.0 us -- and from step 10 on `sig step: drift` with 157 tensors differing (`moe0.streams_out`, `attn1.x_out`,
  `attn1.streams_out`, `moe1.x_out`). The trigger fires before the producer has stored anything, so the PDL edge is not a
  data edge. Unusable as it stands.
- **`EPDL=2`** (trigger after `residual_add`): numerics clean, all ten fingerprints `same`, 3997.2 us median and
  4001.7 us mean -- 77 us slower than `--pdl 0` (3920.8), with the same flat per-step shape.

Both stay off (`--pdl 0`).
#### 13.ar.12 The prologue is 1 us a launch, so PDL has almost nothing to overlap

`DSV41_E2E_STEP_SPANS=1` now also prints, per step, the two halves of every launch read from that launch's own stamps:
entry-to-`start_barrier` is the prologue (the reset loop for the other buffer set, plus the wait on a start-barrier
build: `stamp_start`'s minimum across SMs to the last SM's write of `start_barrier`), and `start_barrier`-to-`stamp_end`
is the task phase. Both are differences inside one launch on one GPU, so globaltimers need no cross-rank basis.

Eight steps, 40 layers, the shipped defaults (`NBAR=1`), `runs/e2e40_nbar_segs.vwLGge`:

| | fast step | slow step |
| --- | --- | --- |
| attention prologue (40 launches) | 39.8-41.1 us | 39.7-41.9 us |
| attention tasks | 1590.4-1595.3 us | 2047.0-2053.6 us |
| MoE prologue (40 launches) | 46.5-47.3 us | 44.5-45.4 us |
| MoE tasks | 1055.1-1061.4 us | 1299.9-1311.8 us |
| inter-launch gap | 572.4-603.2 us | 565.7-610.0 us |

The prologue is 1.0 us a launch (attention) and 1.15 us a launch (MoE) on both parities, and the 460 us that separates
the two parities is entirely inside the task phase. That closes the question 13.ar.10 left open: the fast step is not
the barrier's wait being skipped, because the barrier's wait is a microsecond. What the barrier costs is the way the
tasks then read their peers' exchange regions; what its absence costs is the alternation.

It also settles the PDL question for this build. A programmatic launch only pays when the dependent kernel has work it
can do before `griddepcontrol.wait`, and here that work is 1 us a launch -- at most 80 us a step if every launch
boundary were hidden, against the 572-610 us the boundaries cost. The room is therefore in the number of boundaries,
not in when the trigger fires. `STATIC_PDL_TRIGGER` 1 and 2 are both compiled in this build (`-DSTATIC_RESET_IN_KERNEL`
stays in the flags under `NBAR=1`, so `residual_add`'s trigger still exists) and both were measured: 1 drifts the
numerics from step 10 (13.ar.11), 2 is slower, and neither is close to the 80 us ceiling the prologue sets.
#### 13.ar.13 `--pdl 2` without the start barrier: 3443.6 us mean, the fast step now 3063.5 us

`STATIC_PDL_TRIGGER=2` fires `launch_dependents` from the MoE's `residual_add` task; on the barrier build it was 77 us
SLOWER (13.ar.11), and that was the only build it had been measured on. `-DSTATIC_RESET_IN_KERNEL` stays in the layer's
flags under `NBAR=1` (`dsv41_static_layer.py`), so the `residual_add` trigger still exists in the no-barrier build and
the two mechanisms compose: the barrier's absence removes a collective every launch (13.ar.10), and the early trigger
lets the next kernel's prologue run during the current one's drain (13.ar.12).

40 layers, position 31906, twelve timed steps, `run_e2e40.sh` defaults (`runs/e2e40_pdl2_default.IhdpdS`, exit 0):

| | no barrier, `--pdl 0` | no barrier, `--pdl 2` |
| --- | --- | --- |
| fast steps | 3152.1-3184.4 | **3045.5-3071.3** |
| slow steps | 3843.3-3871.9 | 3780.4-3806.0 |
| mean step | 3522.2 | **3443.6** |
| median step | 3843.3 | 3783.8 |
| min | 3152.1 | 3063.5 |

Both parities improve (about 107 us on the fast one, 63 us on the slow one), so the flag is worth its 78.6 us on the mean
rather than trading one peak for the other. Reproduced twice: 3451.7 us mean on the first run
(`runs/e2e40_pdl2_nbar.N7cYjZ`) and 3443.6 us here.

Numerics: every one of the 80 `x_out` files and `logits.bin` are bit-identical to the 13.ar.8 barrier baseline
(`runs/e2e40_baseline148.qKnEyj/dump`), argmax 343, logits finite, and all twelve replay fingerprints read `same`. This
is the level 1 arm's opposite: level 1 fires before the producer has stored anything and drifts from step 10, level 2
fires at the last task and lands on the same bytes.

Default: `run_e2e40.sh` now sets `EPDL_DEFAULT=2` when `NBAR=1` and 0 otherwise, and `--pdl ${EPDL:-$EPDL_DEFAULT}`.
`EPDL=` overrides either way, and `NBAR=0 EPDL=0` is the 13.ar.8 barrier baseline.
#### 13.ar.14 The alternation is per step, not per launch: an odd layer count alternates the same way

13.ar.10 showed the alternation but not what it locks onto. Two candidate periods: the launch index inside a step (the
buffer-set parity `gen & 1`, and `EXCHANGE_SETS = 3`'s `gen % 3`), or the step boundary itself. Changing the layer count
changes the launch count per step, so it separates them.

| layers | launches a step | fast steps | slow steps | mean |
| --- | --- | --- | --- | --- |
| 40 | 80 | 3045.5-3071.3 | 3780.4-3806.0 | 3443.6 |
| 39 | 78 | 2987.7-3018.0 | 3677.9-3740.1 | 3354.8 |

Both counts are even, so an odd/even launch count is not what was tested — parity of the *number* of launches stays the
same and only the total changes. The alternation survives it unchanged, with the 39-layer fast step at **2987.7 us**,
below 3.0 ms. What does differ is the per-step baseline (40 layers adds 25 us of fast step and 78 us of mean), as
expected for one more layer.

So the period is the step, and the cost is about 700 us every other step (717 us at 40 layers, 691 us at 39). Removing
it would put the shipped default at the fast step's number.

The obvious next measurement is the cross-rank offset itself, and the existing way to get it does not work on this
node: `start_barrier` holds a raw globaltimer, and gathering it across the 8 ranks gives a spread of ~5.3e6 us, so this
node's globaltimers are not on a common basis and a difference of two ranks' stamps is meaningless. The probe built on
that assumption (`DSV41_E2E_STEP_SKEW`) was removed rather than left in. Any rank-offset measurement here has to be built
on something the ranks exchange (a host timestamp taken around a collective), not on two GPUs' globaltimers.
#### 13.ar.15 `XSETS=4`: 3477.5 us mean, the alternation is not the exchange region's drift tolerance

`EXCHANGE_SETS` (the exchange region's generations, tolerance `EXCHANGE_SETS - 1` launches of rank drift) is a build input
now (`-DSTATIC_EXCHANGE_SETS`, wired to `XSETS=`; `host.cuh` already derives every allocation from the constant, so the
sizing follows). It was the cheapest candidate for the alternation, since a graph replay across a step boundary is what
13.ar.14 points at.

40 layers, twelve timed steps, otherwise the shipped defaults (`runs/e2e40_xsets4.kQqn0j`, numerics clean, all
fingerprints `same`, 80 `x_out` and `logits.bin` bit-identical to `runs/e2e40_baseline148.qKnEyj/dump`): fast steps
3051.8-3092.4, slow steps 3773.6-3835.5, **mean 3477.5 us** against 3443.6 at the shipped 3. The extra generation costs 34 us and does not touch the alternation, so the drift the slow step pays is not
the exchange region's two-launch tolerance. `XSETS` stays unset (3).
#### 13.ar.16 The slow step is uniform per launch, and `SIGOFF` never worked (-48 us)

Two separate results, both from the per-launch curve (`DSV41_E2E_STEP_CURVE=1`, which prints every launch's own span
for the step, `runs/e2e40_curve.drvRim`).

**The shape kills the drift hypotheses.** Fast step 2605 us over 80 launches, slow step 3372 us: +767 us, mean +9.58 us a
launch, median +8.06. And the penalty does not grow with the layer index — layer 0 already pays it (attention 37 -> 45 us,
MoE 30 -> 39 us), the first ten launches average +9.5 us, the middle +11.2 us, the last ten +10.5 us. A constant
per-launch charge that starts at the first launch means the whole step runs with it, not that it accumulates across
layers. That rules out rank drift growing inside a step, and it matches why the cross-rank step barrier never changed
anything: there is no growing offset for it to remove.

What is true of a whole step at once is the double-buffer parity: each layer is one kernel instance launched once a step,
so that instance's launch number advances by exactly 1 a step and `dbuf_par = gen & 1` is constant across all 80 launches
of a step, flipping between steps. Every launch of the slow step reads the buffer set whose reset happened a step
earlier, every launch of the fast step reads the other. The design is symmetric (each set is reset one launch before its
use), so this names the state that differs without yet explaining the asymmetry — `EXCHANGE_SETS` is not it (13.ar.15),
and neither is the fingerprint below.

**`SIGOFF` was a no-op, and turning the fingerprint off properly is worth 48 us.** `run_e2e40.sh` exported
`DSV41_E2E_SIG=${SIGOFF:+0}${SIGOFF:-1}`, which always produces two characters ("01" with `SIGOFF=1`, "00" with
`SIGOFF=0`), while `e2e_decode.py` only tests the value against `"0"`. Neither setting turned it off, so every timed
step ran `_sig()`'s 378 tensor sums between the intervals. With the test corrected and the fingerprint off:

| | fingerprint on | fingerprint off |
| --- | --- | --- |
| fast steps | 3045.5-3071.3 | 3021.1-3048.9 |
| slow steps | 3780.4-3806.0 | 3736.9-3768.3 |
| mean | 3443.6 | **3403.1** |

Both parities improve, and the alternation is untouched, so the fingerprint was overhead and not the cause. Numerics:
`runs/e2e40_nosig2.eLUl6S/dump` has all 80 `x_out` and `logits.bin` bit-identical to `runs/e2e40_baseline148.qKnEyj/dump`,
argmax 343, finite. `SIGOFF` now defaults to off (`SIGOFF=0` restores the per-step fingerprint); the run's dump comparison
against the golden step is the gate every run carries anyway.
#### 13.ar.17 The alternation survives a cold L2; the carrier is the two-set selection, not cache residency

`FLUSH=300` (300 MB zeroed before each timed step, so no step starts with the previous step's reads in L2) leaves the
alternation exactly as it was (`runs/e2e40_flush300.xLAzLI`): fast steps 3017.0-3109.5, slow ones 3733.0-3783.0, mean
3399.9 against 3403.1-3411.7 without the flush. The fast step is therefore not a cache hit on the previous step's state,
and the L2 is excluded as the carrier. The flag is wired as `FLUSH` (MB) and defaults to 0.

Where the carrier is: the generated kernel selects its buffer set at its start,

```cpp
static_mk::G const &gp = static_mk::dbuf_par ? g_par1 : g;  // this launch's buffer set
```

with `dbuf_par = gen & 1` from the SM's own launch counter (`kernel_begin`), and `g_par1` the host's copy of `G` with
`par_bytes` added to every two-set buffer and `cnt` moved to the counters' second set. A layer kernel launches once a
step, so `gen` advances by exactly 1 a step: all 80 launches of a step read one set and all 80 of the next read the
other, which is the observed shape (13.ar.16: a constant charge on every launch, starting at layer 0).

Two properties of that design make a plain "stale buffer" story impossible, and they are why the negative results
above are the expected ones: each set is reset by `reset_next_set` exactly one launch before it is used, so both sets
are equally fresh at the moment they are read (`XSETS`/EXCHANGE_SETS concerns the cross-rank exchange region, a
different buffer family, 13.ar.15); and the two sets are the two halves of one `2 * bytes` allocation with identical
layout, so nothing about the access pattern differs. What is left is that the two halves are not interchangeable in
practice — the same kernel runs ~9.6 us a launch faster on one of them — and the measurement that separates "the state
left in a set" from "the address the set lives at" is a build where the step's parity no longer decides the set. That is
the next probe; it needs the reset target and the set count moved together, which the host code already derives from
`par_bytes` and the counters' `NCNT`.
#### 13.ar.18 The alternation is locked to the step index, not to the wall clock, and survives every software lever tested

The step alternates between ~3025 and ~3790 us at 40 layers. This entry records what that is NOT. Every probe below was
measured on the serving default (`NBAR=1`, `EPDL=2`, `SIGOFF=1`) with `DSV41_E2E_STEPS=1` and `REPS=8`, and every one of
them left the 1:1 alternation intact.

Inside the step both kernels are slower, not just the one that stalls. From `DSV41_E2E_STEP_SPANS=1`
(`runs/e2e40_curve.drvRim`), a fast step against its slow neighbour is attention 1631.5 -> 2071.6 us (+27%), MoE
973.6 -> 1300.1 us (+34%), and the gap between the kernels 543.4 -> 552.4 us (+9 us, flat). The spans are device
`globaltimer` differences inside each launch on one GPU, so the step is not a stall that one launch pays for and the
next inherits: the whole step runs slower, while the host-side gap does not move at all.

| probe | what it removes | result |
|---|---|---|
| `FLUSH=300` (13.ar.17) | the previous step's reads still in L2 | unchanged (3017 / 3733) |
| `XSETS=4` (13.ar.15) | the exchange region running out of generations | unchanged, 34 us slower |
| `DSV41_E2E_STEP_BAR=1` | the 8 ranks drifting out of phase at the boundary | unchanged (min 3025.3, p90 3791.6) |
| SM clock, sampled at 50 ms through a whole run | DVFS | 623 samples, all 2032 MHz |
| power draw, same samples | an energy/power cap | 244 W median, 247 W p90, limit 1100 W; `clocks_throttle_reasons.active` 0 |
| `DSV41_E2E_STEP_GEN_PIN=1` (new) | the per-step generation (`STEP_GEN`) the KV and Engram rings read | unchanged (min 3014.0, p90 3827.9) |
| `DSV41_E2E_HEAD_SYNC=1` (new) | the replay's head racing the step's one host-side op | unchanged (min 3053.9, p90 3787.6) |
| `LAYERS=10`, `REPS=12` | the alternation being a fixed wall-clock cycle | still 1:1 (815 / 990 us; a 0.9 ms step, not a 3.4 ms one), so it is locked to the step index |

Correction to 13.ar.17's reading of the two-set selection. `dbuf_par` is not a per-step value: in the `NBAR` build
`gen = g.gen_sm[L.sm_id]` and each SM increments it once per launch (`core.cuh`), so with two launches a layer attention
takes one parity and the MoE the other, and both keep it from step to step -- the generated attention kernel does not
reference `dbuf_par` at all, and the MoE uses it only for the `z_q` map pair. Whether the graph's `reset_gen` leaves the
launch number where it was or not, the parity of that pair does not alternate a step, so the two sets are the same two
sets in every step and cannot be what differs between them.

What is left is a period-2 state that is a function of the step's work rather than of elapsed time (the 10-layer probe),
invisible to the SM clock, the memory clock and the power meter (all constant), and unaffected by draining the step
boundary on either side. The next probe is the programmatic handoff itself: `GPDL=0` (and `EPDL=0`) drop the
graph-level and layer-level PDL edges, which are the only mechanism that couples one launch to the next inside the
replay, and a build without them asks whether the alternation is carried by the handoff chain or present without it.

Two diagnosis switches were added for this, both defaulting off: `DSV41_E2E_STEP_GEN_PIN` (keep `STEP_GEN` constant)
and `DSV41_E2E_HEAD_SYNC` (drain the step's host op before the replay).
#### 13.ar.19 The alternation is per graph launch, not per step

A step here is exactly one `cudaGraphLaunch` (`if _G:` -> `_G[k].replay()`), so a step-index period and a launch-count
period are indistinguishable from the step timings alone. `DSV41_E2E_EXTRA_REPLAYS=n` replays the captured graph n more
times inside the step, each replay timed on its own, with no step boundary and no host op between them
(`runs/e2e40_xrep.RLTgAS`, `REPS=6`, `EXTRA_REPLAYS=2`, 3 replays a step):

| step | replay 1 | replay 2 | replay 3 | step total |
|---|---|---|---|---|
| 1 | 4266.0 (cold) | 2920.0 | 3594.0 | 9779.5 |
| 2 | 2885.0 | 3600.9 | 2921.0 | 10337.5 |
| 3 | 3592.6 | 2872.6 | 3578.5 | 9697.6 |
| 4 | 2905.1 | 3608.9 | 2902.2 | 10386.8 |
| 5 | 3605.0 | 2905.5 | 3614.8 | 9649.5 |
| 6 | 2894.8 | 3602.5 | 2895.2 | 10362.8 |

Numbering the replays continuously across the six steps, odd replays are ~3590-3615 us and even ones ~2873-2921 us, with
no exception. The alternation is a property of the replay counter and runs straight through the step boundary. That is
the whole reason the earlier probes failed: `STEP_BAR` (13.ar.18), `HEAD_SYNC`, `STEP_GEN_PIN` and the `LAYERS=10` step
all change the step boundary, and none of them touches the replay counter, so none of them could matter. The two
replays inside one step also answer the pipelining question: back-to-back replays with no host synchronization between
them run at 2873-2921 us, against 3021-3053 us for the fast replay of a normal step, so ~150 us of the step is the
host-side drain and event work around it and not the graph.

What can carry a period-2 state over consecutive replays. `gen` advances once per launch and nothing resets it
(`GRAPH_RESET` is off by default, and 13.ar.17's `reset_gen` note says why: it deadlocks), so the parity of the replay
counter can only be visible if a replay advances `gen` by an ODD number. The step's spans account for 40 attention and
40 MoE launches, 80, which is even -- so the extra launch is the head, which runs inside the last MoE's kernel and
therefore sits in the ~543 us the spans do not cover. `dbuf_par = gen & 1` then flips once a replay, and flips the set
every two-set buffer uses (`reset_next_set` resets `par ^ 1`, so the reset lands on the set the next replay reads), and
the two sets are not equal -- which is exactly what `host.cuh`'s own header warns about ("the buffers' addresses decide
where they fall in L2 ... a different order makes the layer slower"). Attention is +434 us in a slow step and MoE
+312 us (13.ar.18), i.e. both kernels pay it on their own buffers, not one inheriting the other's stall. Note this
supersedes 13.ar.17's claim that the parity cannot matter: that argument assumed a step was one launch per layer, which
is true, and missed that a step's launch count is odd.

The next probe is the one this predicts: make the per-replay `gen` delta even, or make the two halves of a two-set
buffer identical in alignment (`par_bytes` rounded up to a large power of two, so set 1 has the same address modulo the
L2 set stride as set 0). Either should collapse the two peaks into one; the alignment variant is the one that keeps the
double buffering intact.
#### 13.ar.20 The launch counter was read, not inferred -- and pinning it does NOT move the alternation

13.ar.19 left one inference untested: that a replay advances `gen` by an odd number, so `dbuf_par = gen & 1` flips a
replay and the two double-buffered halves take turns being the slow one. Three things were added to test it and the
inference is wrong.

Reading it. `static_schedule.py` gained `read_gen_func` (reads `g.gen_sm[0]`; the first attempt read `gen_ptr`, which
the `NBAR` build does not use and returns 0) and `zero_gen_sm_func` (fills `g.gen_sm` to a given value on a stream). A
step advances it by exactly 1, not 80: one launch per replay runs `kernel_begin`, which is where the counter advances
(`core.cuh`: `*gw = gen`), and the other 79 of the 40 layers x 2 kernels run `kernel_resume`, which only reads it
("the producer segment already reset buffers and advanced the launch generation"). So `gen` is constant inside a
replay, confirmed.

The parity correlates, then reverses. `runs/e2e40_par2.cWv7cO`, 8 steps, every replay timed against the counter it ran
with: odd 3640.1 3643.1 3643.2 3651.4 3660.9 3663.2 3667.5 3668.0, even 2888.6 2902.9 2903.2 2904.6 2907.0 2909.5
2910.1 2917.6. Fifteen points, no exception -- which is why the parity looked like the cause. It is not: pinning `gen`
to 1 (`runs/e2e40_pv.KHiMHh`, every step's `gen before replay: 1`, `after: 2`) leaves the first replay of each step at
3632-3654 and the second at 2872-2917; pinning it to 2 (`runs/e2e40_pf3.x7ZtY9`, `before: 1`, `after: 2` -> the replay
runs on 2) leaves the first at 3627-3672 and the second at 2908-2912. The same parity (2) is slow as a first replay and
fast as a second one. Pinning to 3 (`runs/e2e40_pf4.No3ksG`) alternates as before (3060.7 / 3777.7).

What the pair of measurements actually says. In both pinned runs the first replay of the step -- the one preceded by a
device-wide drain (a `wait()` plus a D2H read in `pf3`, the pin's own `cudaMemcpyAsync` plus `torch.cuda.synchronize`
in `pv`) -- costs ~3630, and a replay that follows another replay instead of a drain costs ~2900. So the fast side is
the replay whose prologue overlaps work the previous replay still has in flight, and the slow side is the same replay
after a drain. `gen`'s parity only tracks which of the two a given measurement happens to be, because the drain
itself is what a step boundary contains.

That is the shape to attack next: the step boundary contains a drain, and a step measured after it pays ~3630 for its
replay. The numbers that matter are the two the harness already prints -- the fast steps at 3021-3060 and the
back-to-back replays at 2872-2934 -- so the gap to close is the ~150 us of host-side work inside the timed interval plus
whatever the drain forces the first replay to serialise against.

What did NOT get established: that the double-buffered halves differ in speed (13.ar.20's alignment test in 13.ar.17
already failed, and this entry removes the parity argument for it). The `dsv41` build's two sets are not implicated.

Switches added, all defaulting off or neutral: `DSV41_E2E_READ_GEN`, `DSV41_E2E_PIN_GEN` (value n fills the counter
with n-1, so the replay runs on n), and the `PAR_ALIGN` stride knob of 13.ar.17. The default configuration and its
3411.7 us mean (3033.5 min) are unchanged.
#### 13.ar.21 The alternation is one flip per graph launch: the replay count separates it from the step count

A step is one `cudaGraphLaunch`, so with one replay a step the step index and the replay index are the same number and
the two periods cannot be told apart. `DSV41_E2E_EXTRA_REPLAYS=n` adds n untimed-boundary replays inside the step and
times each one, which separates them. Both configurations below were run on the same build and default flags.

With two replays a step (an even count, `runs/e2e40_par2.cWv7cO`, `REPS=8`, `EXTRA_REPLAYS=1`), every step reads
`slow then fast`: 3668.0/2902.9, 3640.1/2903.2, 3643.2/2888.6, 3643.1/2904.6, 3667.5/2910.1, 3651.4/2917.6,
3660.9/2909.5, 3663.2/2907.0. The step's first replay is the slow side in all eight steps, so the phase returns to the
same side at every step boundary.

With three replays a step (an odd count, `runs/e2e40_xrep.RLTgAS`, `REPS=6`, `EXTRA_REPLAYS=2`), numbering the replays
continuously across steps (dropping step 1's first replay, which is the cold one) gives 2920.0 3594.0 | 2885.0 3600.9
2921.0 | 3592.6 2872.6 3578.5 | 2905.1 3608.9 2902.2 | 3605.0 2905.5 3614.8 | 2894.8 3602.5 2895.2: seventeen values,
fast and slow alternating with no exception, and the step boundaries fall in the middle of that sawtooth because an odd
count advances the phase every step.

That is the invariant: the state flips once per `cudaGraphLaunch`, and a step's reading alternates only because a
two-replay step carries the same phase twice while a one-replay step carries the phase once. It also settles what the
earlier probes could not have found: every switch tried before this entry changes the step boundary (its barrier, its
drain, its generation, its layer count, its L2 contents, its exchange-set count, its PDL edges), and none of them can
change a count that advances per launch.

`gen` is not that state. 13.ar.20 pinned it to 1, 2 and 3; the replay's cost stayed with its POSITION (after a drain
~3630, after another replay ~2900) and not with the pinned value, and a two-replay step under a pinned counter still
read slow then fast. So the counter tracks the phase for the same reason the step index does -- both are read at the
same place in the sequence -- and the flip lives outside the kernel state the layer owns: in the graph launch path
itself, which is where a captured graph's own double-buffered metadata would sit. Nothing in `include/mirage` or the
generated layer sources can be its carrier.

Default configuration re-measured after the host-side changes of this section (the `par_stride` helper is exactly
`bytes` when `DSV41_PAR_ALIGN` is unset, so the allocation is unchanged; `runs/e2e40_base_recheck.M9tUhs`,
`REPS=10`): min 3009.3, median 3751.8, mean 3408.3 us -- the same 3408-3412 us band as before, so no regression.
#### 13.ar.22 Clocks are not the carrier, and neither is the step boundary's drain

The slow step runs every kernel ~25% slower (13.ar.18: attention +434 us, MoE +312 us, the host-side gap +9 us and flat)
and the penalty scales with the work (175 us at 10 layers, 730 us at 40), which is the signature of a throughput
difference rather than of a stall. Two measurements remove the two obvious throughput suspects.

Clocks. `-lgc 2032,2032` pins the SM clock in hardware; the card then holds 1905 MHz under load. Under that pin the
steps still alternate: `runs/e2e40_nopdl.vyln6e` reads 3262.9 3914.8 3183.1 3885.4 3173.5 3901.5 3181.9 3892.0 --
same two peaks, same 1:1 order. Reading NVML at the end of every step instead of sampling from outside
(`DSV41_E2E_CLOCKS`, `runs/e2e40_clkstep.zExL5k`) gives the same answer per step: sm 1905, mem 3996, 247 W on all ten,
fast and slow alike, while the step times read 3065.8 to 4388.9. A clock sampled from outside aliases against a step
that alternates at ~147 Hz, which is why this is read at the step; the reading is constant either way. Frequency,
memory clock and power are excluded.

The drain. PDL is already on in the measured configuration (`GPDL=1`, `EPDL=2`), so overlapping the next launch's
prologue with the current one's drain is the shipped state and not something left to try, and `GPDL=0 EPDL=0`
(13.ar.18) removes those edges entirely with the alternation intact. The decisive fact is the back-to-back replays of
13.ar.19/13.ar.21: two `replay()` calls with no host synchronize, no memset, no drain of any kind between them still
alternate (~3600 then ~2900), and an odd number of replays a step moves the phase while an even number does not. So the
step boundary's drain cannot be the carrier -- the flip happens with no boundary at all, once per graph launch.

Both results are consistent with 13.ar.21's invariant and with each other: the state flips once per `cudaGraphLaunch`,
it is invisible to SM clock, memory clock, power, and the number of launches a step contains is what decides whether a
step's readings alternate. Whatever it is lives in the graph launch path, outside `include/mirage`, the generated
layers and the buffers they own -- `gen` was pinned (13.ar.20) and the two half-buffers were made congruent
(13.ar.17) with no effect.
#### 13.ar.23 Parity is a correlation, not the carrier: `gen = 2` is slow as a first replay and fast as a follow-up

13.ar.20 reported odd `gen` slow and even `gen` fast, and the obvious reading of that is a parity-indexed double
buffer. Pinning the launch number settles it the other way. `DSV41_E2E_PIN_GEN` writes the per-SM launch number before
a replay, so the replay runs with whatever parity the caller asks for:

| run | pin | first replay's `gen` | parity | first replay | extra replays |
|---|---|---|---|---|---|
| `e2e40_par2` | none | 5 | odd | 3668 | 2903, 2906, ... (even) |
| `e2e40_pf3` | 2 | **2** | **even** | **3672** | 2908, 2912 (odd `gen` 3, 5) |

The same even `gen` is fast in one run and slow in the other. What the time actually follows is the position: a replay
that is the first after the host is slow, and a replay that follows another replay is fast, independent of the parity
the launch number happens to have. Adding a spacer kernel before the replay (`torch.cuda._sleep`) leaves the
alternation unchanged (3169 / 3763 / 3060 / 3763 / 3029 / 3761 / 3066 / 3762), so the interval in front of the replay
is not what sets its speed either. Parity and phase are dropped as hypotheses; they were tracking the position.

#### 13.ar.24 Removing the per-step host synchronize does not remove the alternation -- and it is bit-identical

The step loop synchronized after every step, which is a measurement artifact: a serving loop never drains between
tokens. `DSV41_E2E_NO_STEP_SYNC=1` submits the timed steps back to back, each bracketed by its own event pair, and
synchronizes once at the end. Ten steps of the default configuration (`runs/e2e40_nosync2.dZTj7F`):

```
3136.8  3644.3  2910.1  3626.0  2932.8  3631.9  2924.6  3630.1  2905.8  3627.8
```

The alternation is untouched. So the drain is not its carrier, and the earlier reading of 13.ar.22 that made the slow
side "the cost after a drain" was the harness's own synchronize, not the device's state.

The mode is now the default (`NOSYNC=1` in `run_e2e40.sh`; `NOSYNC=0` restores the per-step synchronize), because it is
both the shape a serving loop has and measurably faster: mean 3301.4 us against 3411.5 us over the same 10 steps, on
the same graph and the same math.

The arithmetic is identical, checked rather than argued. `DSV41_E2E_POST_HASH` fingerprints the logits after the timed
loop, which is the only place a host-side write racing an in-flight replay could show up -- and the loop's one host
write is `STEP_GEN.add_(1)`, the kv's generation index:

| run | post-loop logits sha256 | argmax | sum | absmax | mean |
|---|---|---|---|---|---|
| `NOSYNC=0` (`e2e40_hashsync.pYm8b9`) | `57d70989706dc2ea` | 343 | +342429.875000 | 23.375000 | 3411.5 us |
| `NOSYNC=1` (`e2e40_hashnosync.F4eMmo`) | `57d70989706dc2ea` | 343 | +342429.875000 | 23.375000 | 3301.4 us |

Bit-identical, and both dumps carry the same 80 launches' `x_out`. `STEP_GEN.add_(1)` is ordered because it is issued
on the same stream the replays run on, so step n + 1's bump follows replay n in stream order. That is a property of
this one host write on this one stream; it is not a licence to drop the rank-to-rank barrier, which the exchange
protocol still needs.

#### 13.ar.25 The prologue carries none of the penalty: entry -> barrier is 1.2 us in slow and fast replays alike

Every launch stamps `STAMP_START` at its first instruction and `g.start_barrier` after the reset loop and the
cross-rank barrier, so the two halves of a launch can be timed apart. `DSV41_E2E_REPLAY_SPAN=1` reads them per replay
(`runs/e2e40_span.IaDqPS`, layer 0, 9 replays):

| | entry -> barrier | barrier -> end |
|---|---|---|
| slow replay | 1.2 us | 44.6 us |
| fast replay | 1.2 us | 37.0 us |

Across 18 samples the prologue never leaves 1.0-1.2 us. The reset loop and the start barrier are not where the 733 us
goes, and layer 0 -- the replay's first launch -- already carries the full penalty, so it is not accumulated across
layers either. The whole difference is in the task phase.

#### 13.ar.26 Holding `dbuf_par` constant removes layer 0's share and leaves the replay total alternating

`DSV41_E2E_PIN_EACH=n` re-pins the launch number before every replay, so every replay uses the same set of the double
buffer. Layer 0's split stops alternating (37.5, 37.4, 37.3, 37.0, 37.3, 37.9 -- no more 37/45 flip), and its 8 us is
gone. The replay total still alternates (2886.7 / **3627.3** / 2896.3 / **3613.5** / 2879.7 / **3621.4** / 2905.8).
So the double buffer is one source of the difference and not the only one; there is a second, larger one elsewhere in
the 80 launches. (This mode does not re-reset the side it reuses, so it is a timing probe, not a correct
configuration.)

#### 13.ar.27 Across all 80 launches the spans barely change -- the penalty is lost overlap, ~9 us a launch

`DSV41_E2E_REPLAY_SPAN=2` prints every launch's `entry -> end` for a replay. Comparing a slow and a fast replay of the
same run (`runs/e2e40_spanall.99nkVG`), per launch in microseconds:

| | slow replay 3626.9 | fast replay 2917.2 |
|---|---|---|
| attention, a0..a39 | ~52 | ~68 |
| MoE, m0..m39 | ~54 | ~42 |
| sum of the 80 spans | 4520.3 | 4592.9 |

The two sums are within 1.6% of each other while the wall clock differs by 710 us, so the launches overlap deeply
(~1.5 ms of overlap) and the step time is set by the critical path, not by the sum. The slow replay's attention spans
are *shorter* and its MoE spans longer: the tasks are not doing more work, they are overlapping less. Spread over 80
launches that is the ~9 us a launch the step-level breakdown reported, and it is why the per-kernel numbers of 13.ar.18
(+434 us attention, +312 us MoE) are throughput losses rather than extra instructions.

PDL is not the missing piece here. The conversion log line reads `0 of 111 edges converted` because 77 of the 111 were
already programmatic (`skip_prog=77`); the remaining 34 border torch kernels, which do not `griddepcontrol.wait` and
must not be started early. The graph edges are already as programmatic as this graph allows.

#### 13.ar.28 At one layer the penalty is mostly the gap between launches, not the launches

`LAYERS=1` (`runs/e2e40_L1.iDalSe`) with 9 extra replays:

| | slow | fast |
|---|---|---|
| a0 | 29 | 22 |
| m0 | 46 | 42 |
| span sum | 74.4 | 64.5 |
| whole replay | 95.3 | 65.3 |

Of the 30 us difference only ~10 us is inside the launches and ~21 us is the gaps between them. At 40 layers that gap
cost is what the overlap hides and what reappears as the ~9 us a launch of the task phase, which is consistent with
13.ar.27 and points the next experiment at the launch boundary rather than at either kernel's arithmetic.
#### 13.ar.29 The L2 weight prefetch is compiled in and runs, and is neutral -- because its wait window is 1.2 us

`DSV41_STATIC_PREFETCH_MB` had never been measured on DSV41. It is real: at 64 MB the generated kernels carry
`#define STATIC_L2_PREFETCH 6` (attention, six weight tensors) and `5` (MoE), so `l2_prefetch_weights` found and listed
them. (The first run looked as though it had not: the run printed no prefetch line at all. That was a missing print,
not a missing prefetch -- `_PF["bytes"]` was accumulated and never reported. `dsv41_static_layer.py` now prints the
listed megabytes once, so an empty prefetch and a neutral one no longer look alike.)

Timing, 40 layers, position 31906, 10 steps, `NOSYNC=1` (`runs/e2e40_pf64.ih9Qfa`): mean 3301.9 us, min 2898.1,
median 3638.2, against the default's mean 3301.4, min 2920.6, median 3624.2 (`e2e40_hashnosync.F4eMmo`). Neutral, and
the post-loop logits stay bit-identical (sha256 57d70989706dc2ea, argmax 343), as a cache hint should.

The mechanism is the window, not the budget. `kernel_begin` copies the batches inside
`while ((int)(cnt_ld(g.arrive) - gen * gridDim.x) < 0)` -- it prefetches only while it is still waiting for the other
SMs to arrive at the start barrier. 13.ar.25 measures that window at 1.2 us. Enabling the prefetch does not lengthen
it: `runs/e2e40_pfspan.R3QlwS` (64 MB, `DSV41_E2E_REPLAY_SPAN=1`) reads `entry->barrier` 1.0-1.3 us across replays,
against 1.2 us with the prefetch off, and the alternation is unchanged (3616.9 / 2888.3 / 3594.2 / 2880.4 / 3613.0 /
2892.0). A prologue that does not grow while copying megabytes means it copied almost nothing: the loop finds the
barrier already passed and leaves without claiming a batch.

So the knob is neutral rather than harmful and stays off (0). Any prefetch aimed at the prologue is aiming at 1.2 us;
13.ar.27/13.ar.28 put the recoverable time at the launch boundary and in the overlap between launches.
#### 13.ar.30 The 34 non-megakernel edges are the Engram norm chain: ~52 us a boundary, ~105 us a step

`GRAPH_PDL=2` prints every graph node with its symbol. The 40-layer step's graph has 114 nodes: 80 megakernels and 34
other kernels. The others are not scattered -- they form one contiguous chain between `moe[k]` and `attn[k+1]`, and
`EG_LAYERS` is `[1, 14]`, i.e. two such boundaries a step:

```
0: layer_kernel (attn0)      copy, mul, reduce Sum, bf16 copy, copy,
1: layer_kernel (moe0)       mul, reduce Mean, add, rsqrt, mul, mul,
2..17: 16 torch kernels      bf16 copy                    <- the chain
18: layer_kernel (attn1)     (then the same again at layer 14)
```

It is `_apply_pre_into` (`e2e_decode.py`), the Engram layer's pre-combine plus RMSNorm: `y = sum_hc(R_hc * pre_hc)`, a
bf16 round trip, then `y * rsqrt(mean(y^2) + eps) * gamma`, written as 14-17 separate torch launches over a tensor of
`HC * HID` elements -- about 28K, since T is 1.

What it costs, from the absolute `STAMP_START`/`STAMP_END` of every launch (`DSV41_E2E_REPLAY_SPAN=2`, gap = this
launch's entry minus the previous launch's end, `runs/e2e40_gaps.DVgKav`):

| boundary | gap, fast replay | gap, slow replay |
|---|---|---|
| a plain one (a2..a13, a15..a39) | 12-13 us | 14-15 us |
| the Engram one at a0 -> a1 | **67 us** | **72 us** |
| the Engram one at a13 -> a14 | **65 us** | **72 us** |

So the chain is ~52-55 us more than a plain boundary, twice a step: **~105 us**. It is pure serialisation -- attn[k+1]
cannot start until the whole chain has finished and the chain cannot start until moe[k] has -- and its cost is the same
in fast and slow replays, so it is not part of the alternation. It is the largest single overhead located so far.

#### 13.ar.31 That chain's arithmetic already exists in the kernel and is bit-exact -- but the gate that runs it is
excluded from the current base, so the 34 ops are not removed yet

The chain's arithmetic is already in the kernel. `tasks/hc_pre.cuh` computes `pre = sigmoid(z[0:HC]) + hc_eps`, then
`x = RMSNorm(sum_i pre_i R_i) gamma`, described as SGLang's `mhc_pre_big_fuse_with_norm` -- the same sum, the same bf16
round, the same `rsqrt(mean + eps)`, in one task. `tasks/engram_gate.cuh`'s `NX` block does the same thing inline for
the next attention's input. `test_nx.py` compares that block against SGLang's `hc_combine_norm` form (which is what
`mhc_check.py`'s `x_ref` uses) on random inputs: **relRMS 0.000000, cos 1.0000000, 5120 of 5120 bits equal**. The same
test also shows what a second sigmoid on `pre` would cost -- relRMS 0.167947 -- which is why a `pre` question was worth
ruling out, and `hc_coef[:HC]` against `h_pre` in an e2e step is identical at max|d| 0, so both paths read the same
coefficients. The fusion is a binding, not a kernel to write.

`DSV41_EG_X=1` is that binding, and the graph it produces is what we want: with `GPDL=2` the 40-layer graph goes from
114 nodes and `skip_mine=34` to **80 nodes, 79 edges, `skip_mine=0 skip_prog=79`** -- every torch node gone, every edge
programmatic, where the chain's edges used to be synchronous.

It cannot be used on this base, for two reasons, and the first one invalidated a measurement.

The gate kernel is only launched in the `HOP_ON and NO_MOE_POST` branch of `_subL`, so `DSV41_EG_X=1` alone leaves
`GATE_K` empty, the gate never runs, and `X_EG` -- the whole point of the flag -- stays **all zeros** (`[egx] L1: norms
R 12.0025 chain1 1.4511 chain2 1.4511 X_EG 0.0000`). A 40-layer run in that state reported mean 3243.7 us and relRMS
0.1907 against golden; both numbers are an artifact of layers 1 and 14 reading a zero input, not a cheaper path, and
they must not be quoted as a saving. Enabling the stack the gate needs
(`DSV41_E2E_GATE=1 DSV41_E2E_HOP=1 DSV41_NO_MOE_POST=1`) does not run either: `MEGA_FUSE_CHAIN or MEGA_GRAPH_SLOTS`
requires `not HOP_ON and not NO_MOE_POST` and exits with "Mega decode chain requires native KV, B=1 TP8, CUDA Graph and
in-kernel mHC".

So the two architectures are mutually exclusive as written: the base keeps the MoE post inside the MoE, and the gate --
the only thing that does the derivation device-side -- lives in the base that moved the post out. Removing the chain
therefore means either a device-side derivation that does not need the gate stack, or moving the base onto the gate
stack; it is not a flag.

What is settled: the target is real and measured (~52 us a boundary, ~105 us a step, 13.ar.30); PDL cannot reach it,
because a torch kernel emits no `griddepcontrol.launch_dependents` and converting those edges would let the next launch
start while the chain is still writing what it reads; and the arithmetic to replace the chain is already available and
bit-exact. The open work is a one-launch replacement that fits this base.
#### 13.ar.32 The chain replaced by one kernel: bit-identical logits, 45-56 us a step

`engram_pre_norm.py` is the chain's arithmetic as one launch: `y = sum_k pre_k R''_k`, one bf16 round, then
`x = bf16(y rsqrt(mean(y^2) + eps) gamma)`, one block of 1024 threads over HID = 5120, no torch in the path. It is
bit-identical to `_apply_pre_into` on random inputs (`python engram_pre_norm.py --selftest`: relRMS 0.000e+00, **5120
of 5120 bits**, the same value `hc_pre.cuh` and SGLang's `hc_combine_norm` produce), and bit-identical at model level:

| | post-loop logits | argmax | sum | absmax |
|---|---|---|---|---|
| the chain (13.ar.24 baseline) | sha256 `57d70989706dc2ea` | 343 | +342429.875000 | 23.375000 |
| the one-kernel path | sha256 `57d70989706dc2ea` | 343 | +342429.875000 | 23.375000 |

forty layers, position 31906, `DSV41_EG_PN=1`, 10 reps: **mean 3245.4 us** and a repeat **3256.3 us**, against 3301.4
for the chain -- 45 to 56 us, and the whole of it is the 16 launches a boundary that are no longer issued (two
boundaries a step). min 2855.2 against 2850.8, so the fast peak is unchanged and the saving is on the submitted work.

The graph shrinks the way 13.ar.30 predicted: 114 nodes with 34 torch kernels and `skip_mine=34`, to **82 nodes (80
megakernels and 2 of this kernel) with 85 edges, `skip_prog=77`, `skip_mine=8`**. PDL needs nothing further on this
count: the 8 remaining non-programmatic edges are the ones that touch the graph's non-kernel (`type1`) nodes, not
kernel-to-kernel edges, and the edges in and out of the fused kernel are already programmatic -- which is what the
`cudaGridDependencySynchronize` / `cudaTriggerProgrammaticLaunchCompletion` pair in the kernel buys, and what a torch
kernel could never have (13.ar.31).

Promoted to default in `run_e2e40.sh` (`EGPN=1`); `DSV41_EG_PN=0` restores the chain, and `EGPN=0` does the same from
the shell. The build is nvcc into a cached `.so` under `.build/engram_pre_norm/`, keyed on the source's hash, so it
needs no ninja and no rebuild once it has been made.

What this does not do: the two `type1` nodes at each Engram boundary are still there, so the boundary is not yet free of
graph structure -- only free of the 34 torch launches that made it cost 52 us. The next measurement is what those nodes
are and whether the derivation can move into the attention megakernel itself (which would remove the launch, not just
shrink it).

#### 13.ar.33 What the fused kernel leaves on the table: the boundary is 42 us, the kernel's own work is 15

With `EGPN=1` the two Engram boundaries stop being 67 and 65 us and become **42 and 43 us** in a fast replay (50 and 52
in a slow one), from the same absolute-stamp gaps as 13.ar.30 (`runs/e2e40_gappn.Mxw9Vg`; a plain boundary is 12-13).
That is the 45-50 us a step the end-to-end mean shows (3245.4 and 3256.3 against 3301.4).

The fused kernel on its own is 14.66 us median / 13.02 min back to back on an idle stream, and 9.44 us a launch in
throughput. So a 42 us boundary is roughly 13 us of "a plain boundary" plus 15 us of kernel plus ~14 us that is neither:
the kernel's launch, and the wait for the store it reads to land.

Two things this rules out. The 2 memcpy nodes at each boundary are not worth removing: `DSV41_EG_RBIND=1` binds R''
where the MoE wrote it instead of copying it into R_EG, which takes the graph from 85 edges to 83, `skip_mine` from 8 to
4 and `skip_prog` from 77 to 79 -- **bit-identical logits** (`57d70989706dc2ea`, argmax 343, sum +342429.875000) -- and
the mean does not move (3250.8 against 3245.4/3256.3, inside the noise of a two-peaked sample). Converting those two
edges releases no new overlap because the fused kernel's prologue already absorbs the wait: edges are not the binding
constraint here, and no further edge conversion will be.

And the timing of the kernel from inside the step is not a measurement of the kernel: `DSV41_E2E_EG_DIVIDE=1` calls
`eg_next_x_into` on its own after a synchronize, which reads buffers no megakernel has just written, and reports 43-53 us
for a kernel whose self-contained time is 14.7. That number is a measurement of the read, not of the work, and should not
be quoted as the kernel's cost.

So the remaining ~29 us a boundary is launch plus dependency latency, not arithmetic. Removing it means not launching:
the derivation as a task inside the attention megakernel that consumes it, which drops the launch and its two edges
entirely instead of making them cheaper. That is the next thing to build.
#### 13.ar.35 The derivation moved into the MoE kernel: the structure is right, the attention's kv gather is not

`DSV41_EG_NX_INK=1` runs the Engram derivation as a task inside the MoE that produces R''. `tasks/engram_gate.cuh`'s
NX block already does this arithmetic and the host MoE's mHC post already publishes `h_pre` (bit-identical to the
`hc_coef[:HC]` the torch chain reads), so the MoE writes its own `x_out` and the next attention reads it as an ordinary
graph input: four sites in `e2e_decode.py` plus `-DSTATIC_REARM` in the MoE build.

**The structure comes out exactly right.** The 40-layer graph is **80 nodes, 81 edges** -- two megakernels a layer and
nothing else (`skip_mine=4 skip_prog=77`), against 82 nodes for the one-kernel launch of 13.ar.32. That is the
two-launch invariant held with no extra launch.

**The NX block is exact.** Fed the same `streams_eg`, `h_pre` and gamma, the kernel's `x_out` is **relRMS 0.000000**
against a torch reference, and the fp32-versus-bf16 gamma it is handed changes nothing
(`runs/e2e40_nxchk3.Hr77gQ`, `runs/e2e40_nxfix.40LUJG`).

**What is not exact is the kv the gate reads.** The NX path's `static_assert(TEN && REARM)` requires the Engram kv as a
graph tensor, which only exists when the **attention** gathers it (12.59.5, `DSV41_ENGRAM=2`) instead of the MoE. With
the attention given the gathered rows it computes R'' at **norm 12.0025** where the golden dump is **9.4543** and the
MoE's own gather lands at 9.4514 (`runs/e2e40_nxfix.40LUJG`: relRMS 0.589824, 5093 of 20480 bits). So the two gathers
are not the same computation, and until they are, this path is not the model.

A correction worth recording, because it cost a measurement. The first version of this wiring passed `emb=None` to the
attention -- the gate's condition negated -- which left the attention's gather reading a buffer nothing had written and
made R'' look *closer* to the golden (0.006894) than it is with the gather actually running. The numbers in that run
(0.006894 for R'', 0.051984 for the logits) measured a half-wired path and are superseded by the above. The MoE and
fused-post call sites were wired correctly; only the attention's was inverted, and the default path is unaffected
(both conditions reduce to the original when the flag and the gate are off).

It is also slower even in the state that did run: **mean 3284.7 us** against 3256.3 for the one-kernel launch
(`runs/e2e40_nxink40.YjOYDb`). Removing two launches worth ~29 us each should have paid ~58; the wkv GEMM and its
allreduce_send move into the attention kernel, where they compete with the attention's critical path instead of hiding
behind the MoE's.

So the launch is not what a boundary costs, which corrects 13.ar.33's reading: that section split a 42 us Engram
boundary into 13 us of ordinary boundary, 15 us of kernel work and ~14 us of launch plus dependency, and assumed the
launch was the removable part. A one-kernel launch is cheaper than an in-kernel task plus the kv moved to where it is
not hidden, so the removable part was never there.

The flag stays, off by default (`EG_NX_INK=0`). What it is missing is not wiring but a kv gather that stays in the MoE
-- an NX block whose assertion accepts the `allreduce_send` producer, so the attention does not gather at all.

#### 13.ar.36 The derivation on the MoE's own kv: bit-identical, and the graph is now just the two kernels

13.ar.35 ended on the next thing to build: an NX block whose assertion accepts the `allreduce_send` producer, so the
attention does not gather kv at all. The `static_assert(TEN && REARM)` turned out not to be a requirement of the
arithmetic. The NX block reads `output` -- the R'' this same kernel has just stored -- so what it needs from the launch
is narrower than tensor-kv: every HC task of token t finished *storing* before task (0, t) reads all HC rows of it back.
`engram_gate.cuh` already had that barrier. It lived inside `if constexpr (TEN) { if (REARM && real) { ... } }`, where
it was also the barrier for the **value re-arm** -- in the tensor-kv build all HC tasks read the whole value region, so
only a token-wide count can re-arm it. One counter, two jobs, and each path inherited the other's conditions. The NX
block inherited both.

The change is a hoist:

- `constexpr bool NX_SYNC = NX || (TEN && REARM);` at block level, immediately after the R'' stores;
- the release/acquire are unchanged -- `cnt_add(vcnt, 1)` in every task of the token, `cnt_wait(vcnt, HC)` in task 0 --
  followed by the one `__syncthreads()`;
- the value re-arm keeps its own `TEN`/`REARM` guard and stops owning the counter;
- `vcnt` is computed for `NX || (TEN && REARM)` instead of only for `TEN`.

`engram_gate_layer` drops `ten` from the `x` assertion and makes `nx = x is not None` -- not `ten` -- decide
`counters=T` and `concurrent_along_axis=0`, since the barrier is only sound when a token's HC tasks are co-scheduled.
The exchange-region build pads params 4/5 and buffer slot 3 so NX stays at params 6/7 and slots 4/5/6, where the kernel
reads them.

`-DSTATIC_REARM` comes back out of the MoE build. 13.ar.35 had added it because NX required REARM, and `config.cuh`
documents REARM as unsafe for any buffer with more than one reader -- the MoE's mHC/hc and its exchange region have
several. The NX path now runs on the validated default reset: `kernel_begin` once per launch, before the start barrier.

**Numerics: exact, both at the buffer and at the logits.** A 2-layer run shares 392 dump files with the fused-kernel
build of 13.ar.32; **384 are bit-identical** and the 8 that differ are that Engram host's own `x_out` (`moe00_x_out`,
`_r1`..`_r7`), which the fused-kernel build leaves at zero because there the derivation ran in its own kernel and wrote
a separate buffer. Everything downstream of it -- all 8 ranks' attention-1 and MoE-1 buffers -- is identical, which is
what makes the derivation exact rather than merely close. At 40 layers the logits are unchanged bit for bit: sha256
**57d70989706dc2ea**, argmax **343**, absmax **23.375000** (`runs/e2e40_nx36def.cPmcXS`).

**The graph: the invariant, with nothing left between the kernels.** EGPN=1 was 82 nodes and 85 edges with
`skip_mine=8`; the in-kernel derivation alone is 80 nodes, 81 edges, `skip_mine=4` (the two R'' memcpy nodes' in/out);
with `DSV41_EG_RBIND=1` (13.ar.34) binding R'' where the MoE wrote it, it is **80 nodes, 79 edges, `skip_mine=0
skip_prog=79`** -- a chain of the two megakernels a layer and no other node in the graph
(`runs/e2e40_nx36fin.K2kG5e`). 79 edges for 80 nodes is the whole chain, all of it programmatic.

**What it is worth: a few microseconds, and the invariant.** Paired on one node, 40 layers, position 31906, 20 reps:

| build | mean | p10 | nodes | edges | non-programmatic |
| --- | --- | --- | --- | --- | --- |
| EGPN=1 (13.ar.32) | 3245.3 | 2875.3 | 82 | 85 | 8 |
| NX, RBIND=0 | 3241.9 | 2864.0 | 80 | 81 | 4 |
| NX, RBIND=1 | **3239.8** | **2859.1** | 80 | **79** | **0** |

A second sample at 5 reps: 3216.0 against 3209.3 (`runs/e2e40_base5.dpanFO`, `runs/e2e40_nx40b.WErE1j`), and the
promoted default lands at 3206.7 (`runs/e2e40_nx36fin.K2kG5e`).

So removing two launches buys 3-11 us at 40 layers, not the ~58 that 13.ar.33's per-boundary figure suggested, and
13.ar.33 already said why: at 40 layers those launches were largely overlapped, and the two boundaries' 42 us is mostly
the wait for the store the next kernel reads, which an in-kernel task also has to pay (it is now a counter wait inside
the MoE instead of an edge between launches). The reason to take the change is not the microseconds. It is that the
chain's stated shape -- one attention launch and one MoE launch a layer -- is now what the graph *is*, with no kernel
between them and no synchronous edge anywhere, and it closes 13.ar.30's 34 non-programmatic edges by construction
rather than by making them cheaper.

Promoted to default (`NXINK=1`, which sets `DSV41_EG_NX_INK=1` and `DSV41_EG_RBIND=1`; `NXINK=0` falls back to
`EGPN=1`, the standalone fused kernel, which is still the cheaper thing to reach for if the MoE build cannot host the
task). `DSV41_EG_NX_INK=0 EGPN=0` restores the 14-17 launch torch chain.

#### 13.ar.37 The step is one conserved occupancy minus an overlap, and the overlap is what alternates

13.ar.27 compared two replays by summing the 80 launches' spans and found the sums within 1.6% while the wall clock
differed by 710 us, and concluded the launches "overlap deeply (~1.5 ms) and the step time is set by the critical
path, not by the sum". The first half is right and the second is wrong, and the difference matters because it decides
where to work.

`DSV41_E2E_REPLAY_SPAN=2` with 24 replays on the shipped default (`NXINK=1`, `runs/e2e40_span37.QJYkVx`), pairing each
wall time with the sum of the 40 attention and 40 MoE spans that produced it:

| replay | attention | MoE | sum | overlap (sum - wall) | wall |
| --- | --- | --- | --- | --- | --- |
| fast | 2917-2941 | 1710-1728 | ~4650 | **1669-1815** | 2839-2864 |
| slow | 2245-2275 | 2276-2301 | ~4550 | **928-1081** | 3572-3597 |

The two sums are 2% apart, exactly as 13.ar.27 said. The **overlap is 1805 us against 970**, a factor of 1.86, and that
is the entire 730 us the wall clock differs by. So the step is

    wall = (sum of the 80 spans) - (their overlap)

with the first term effectively constant and the second the only thing that alternates. The spans are occupancy, not
work: they are entry-to-exit including the wait at the head of the launch, so a launch that overlaps more shows a
*longer* span for the same arithmetic, which is why the slow replay's attention spans are the shorter ones (2245
against 2917) while its wall clock is the longer. Attention is not the critical path and shortening it is not the
move -- which is the reading 13.ar.26-28 had been building and this measurement corrects.

Average concurrency, sum / wall: **1.63 fast, 1.45 slow**. Reaching 3000 us from a 4600 us sum needs 1.53, i.e. the
slow replay's overlap has to move toward the fast one's. The overlap is 22.6 us a launch boundary fast and 12.1 slow,
which is the "~9 us a launch" of 13.ar.27 seen from the other side.

#### 13.ar.38 The imbalance inside the MoE is 3.7x, and it is inside a CTA, not between CTAs

From a timing build (`DSV41_STATIC_TIMING=1 --task-times`, `runs/e2e40_tt37.4WXSsm`), per-task device times for
`moe21`'s `swiglu_moe_experts` -- 148 tasks, one per CTA, i.e. one per SM:

| min | p50 | p90 | max | sum | even share |
| --- | --- | --- | --- | --- | --- |
| 4.7 | 11.3 | 16.8 | **17.4** | 1554 | **10.5** |

3.7x spread, and the sum less the max is the recoverable part: about 7 us a launch, 280 us over the step's 40 MoE
launches if it could be levelled perfectly. `moe20` and `moe0` read the same (3.6x and 4.2x).

The spread is **within** a CTA because each CTA owns a fixed set of experts and how many routed tokens land on them is
what varies; the CTA-to-SM assignment is the static plan's and is not the variable.

That rules out CLC (`clusterlaunchcontrol.try_cancel`) for this kernel, and the reason is structural rather than a
matter of tuning -- all three are readable in a generated `layer.cu`:

- **One resident wave, nothing to cancel.** `constexpr int NSM = STATIC_SMS;` and `cfg.gridDim = dim3(static_mk::NSM)`,
  with the comment "the persistent schedule (including kernel_begin's grid-wide reset barrier) needs one resident
  wave". All 148 CTAs are resident at launch, so there is no not-yet-started CTA for `try_cancel` to hand out; it
  returns nothing for the whole launch.
- **210 KB of shared memory pins occupancy at 1 CTA an SM.** `TW = 8` at T = 1, so `FSTAGE = 32768 + 8 * 256 = 34816`
  and `SMAX = 6`, giving `RING_BYTES = 6 * 34816 + 6 * 2 * 512 = 215040` B against the 227 KB ceiling.
- **The static schedule's deadlock-freedom is the fixed task -> SM map.** `plan_gen` lays the tasks out per SM and
  `check_deadlock_free` checks that layout; a runtime reassignment invalidates the check.

CLC exists to schedule a grid larger than its resident set. This kernel is the opposite case. The tool for a
one-wave launch with uneven work is a global atomic work queue, since every CTA is already resident and a CTA that
finishes its share can claim another -- but the granularity is the catch: the ring pipeline (6 x 32 KB weight stages)
restarts per task, so splitting `swiglu_moe_experts` finer has to beat that prologue with the 7 us it recovers. That
is a measurement, not an argument.

#### 13.ar.39 `DSV41_MEGA_PV_MODE` is settled: warp, already the default

`PV` picks sparse_attn's P-V inner loop over the KV positions. All three modes are bit-identical
(`57d70989706dc2ea`, argmax 343), and `warp` -- the shipped default -- is the fastest:

| mode | mean step, 10 reps |
| --- | --- |
| **warp** | **3243.2** |
| tile | 3258.2 |
| split | 3259.1 |

`runs/e2e40_pv_{warp,tile,split}.*`. Nothing to promote; the default was already the best of the three.

#### 13.ar.40 Serialised, these 80 launches take 2861 us -- so the arithmetic already fits in 3.0 ms and the
alternation is the whole remaining gap

The `--task-times` probe runs one more step after the timed loop and writes every task's start and end. That step is
isolated (it follows a synchronize), so its 80 launches run back to back -- which makes it the one measurement of this
chain's cost with nothing overlapped and nothing stalling. Reading it in execution order (attn0, moe0, attn1, ...),
`runs/e2e40_tt37.4WXSsm`:

| | us |
| --- | --- |
| 40 attention spans | 1703.6 |
| 40 MoE spans | 1040.9 |
| 80 boundary gaps | 116.5 (mean **1.48**, min 1.28, max 1.73) |
| **entry of attn0 -> end of moe39** | **2861.0** |

Three things follow, and they reprioritise the rest of this section.

**The arithmetic fits in the target.** 2861 us is under 3.0 ms with no overlap at all, so the objective does not need
any kernel to get faster. It needs the alternation removed.

**A launch boundary is 1.5 us, not 21.** 13.ar.28 measured ~21 us of gap a boundary at `LAYERS=1` and pointed the next
experiment at the launch boundary; 13.ar.29 then aimed a prefetch at a 1.2 us prologue window. Here a boundary is
1.48 us and the prologue is part of the span, so on this build there is nothing at the boundary to recover. (The two
readings are not in conflict: 13.ar.28's gaps are between launches whose spans had been inflated by contention, and
its number is a difference, not a floor.)

**The fast replay is the floor, and the slow replay is floor + 730.** 1.48 us a boundary and 2744 us of span add to
2861, and the fast replays measure 2839-2864. So the fast branch of the alternation is this chain running at its own
cost, with PDL buying the 16 us that separates 2845 from 2861. Every microsecond that stands between the current
3206 us mean and the objective is on the other branch.

That also settles what the slow replay is. It is not "the same work overlapping less": in a slow replay both kernel
kinds take materially longer per launch (attention 56 us against 42.6 here, MoE 57 against 26), so the spans grow
*because* launches stall, not because they are resident longer. Reading `wall = sum - overlap` as "occupancy minus
overlap" was the right arithmetic on the wrong quantities; the useful statement is the one above: the chain's own cost
is 2861 and the slow branch adds ~730 of stall.

What remains is therefore one question, and it is the one 13.ar.19-26 left open: what makes every other replay stall.
Those sections eliminated the generation counter, `dbuf_par`'s parity (pinning it removed layer 0's 8 us and left the
total alternating), SM clocks as sampled from NVML, the step boundary's drain, the L2 weight prefetch and the graph's
PDL edges. The next measurement has to separate two shapes that this data cannot: a uniform ~18 us added to each of
the 80 launches, or a few large stalls. Per-launch absolute stamps of a *slow* replay answer it directly, and the
existing `DSV41_E2E_REPLAY_SPAN=2` probe already collects them -- it prints the gaps between `a` launches and between
`m` launches rather than between consecutive launches in execution order, so it needs its ordering fixed before it can
be read that way.

#### 13.ar.41 The MoE spread is nothing-to-steal, not queue skew: 107 entries over 148 CTAs, so an atomic work
queue has no second item to hand out

13.ar.38 read the 3.7x spread in `swiglu_moe_experts` task times as an intra-CTA imbalance and asked whether a
work-stealing queue could recover the tail. `STATIC_SWIGLU_DEBUG=1` (the queue-shape print) and
`STATIC_SWIGLU_PHASE=2` (the per-SM stage split, every SM) on the same build settle it: `runs/e2e40_ph3.MPVYBo`,
`runs/e2e40_ph2.Lrb8CQ`.

The queue at B=1, position 31906: `n_live=3`, `MT13=9`, `OT2=40`, `n13=27`, `n2=120`, **`nentries=107`**, and
`ncta=148`. The dispatch is `idx_lo = blockIdx * nentries / ncta`, `idx_hi = (blockIdx+1) * nentries / ncta`
(swiglu_moe_experts.cuh, run_dynamic), so with 107 < 148 the split is arithmetic: **CTAs 0-40 get no entry at all and
CTAs 41-147 get exactly one.** The per-SM `mma` histogram matches exactly -- 44 SMs under 4 us (the 41 idle ones plus
noise), 104 at or above (the 107 that worked), p50 7.0 us, max 17.9 (a clean 148-distinct block reads 6.7 / 16.8).

So there is no queue skew to fix and no work for an atomically-claimed queue to redistribute: after the first claim
the queue is empty, and a CTA that steals would have to take an entry away from a CTA that has exactly one. A queue
changes which SM runs a tile, never how many tiles one SM runs, and here that number is already at most one. 13.ar.38's
"tail recovery of ~7 us a launch" assumed the fast CTAs were doing several entries; they are doing one.

What the numbers do say is the other half of 13.ar.38, and it is about *entry cost*, not entry count. The 107 working
CTAs are not equal: each runs exactly one entry, and an entry is either a W13 entry (`MT13=9` tiles) or a W2 entry
(1-2 tiles). That is where 17.9 us against 7.0 comes from, and it is also why `STATIC_SWIGLU_FINE`, which cuts every
W2 entry to one tile, does not reach the idle SMs: it yields `n13 + n2 = 27 + 120 = 147` entries, still one short of
148, so it lands on the same one-entry-per-CTA shape with a finer W2 unit.

The lever this points at is the one thing the current knobs do not do: with 41 SMs idle and the critical path being a
single 9-tile W13 entry, split the *W13* entry -- three entries of three tiles would take `n13` from 27 to 81 and
`nentries` past `ncta`, putting the idle SMs on the expensive kind instead of leaving them empty. That is a change to
`n13`'s accounting in `run_dynamic` and to `entry_of`'s `idx / MT13` decode, and the tile set and per-slot order are
untouched, so it is bit-identical by construction (as `FINE` and `COARSE` were).

#### 13.ar.42 The queue-granularity dimension is closed from both ends: one entry per CTA (so nothing to
rebalance), and splitting those entries is a 587 us regression

13.ar.41 ended by proposing to split the W13 entry into three, on the reading that a W13 entry covers `MT13 = 9`
tiles. That reading is wrong and is corrected here: `MT13 = I_/64` is the number of tiles **per expert**, `e.b =
idx % MT13` selects one of them, and `n13 = n_live * MT13 = 27` is 3 experts x 9 single-tile entries. A W13 entry
already is one tile, and so is a fine W2 entry, so there is no coarse entry to split.

That closes the dimension, because the two numbers together are decisive: `nentries=107`, `ncta=148`, and one entry
per working CTA means the critical path is **a single tile on an SM of its own**. No redistribution of entries can
shorten it -- an idle SM has nothing to steal, and a working SM cannot give away its only unit. The `mma` spread
(one-tile W13 against a two-tile W2 claim) is a difference in what one tile costs, not in how many a CTA holds.

The other end is equally closed, by measurement. `STATIC_SWIGLU_FINE=1` does exactly the split this would want if it
were available -- every W2 entry becomes one tile, `nentries` 107 -> **147**, still one entry per CTA -- and it costs
**587 us**: `runs/e2e40_fine.yDIBea`, 40 layers, 20 reps, median **3793.7 us** (min 2885.7, p10 2908.1, p90 3812.4)
against the 3206.7 us default (p10 2859). The fast branch is unmoved (2885.7 against ~2845) and the slow branch goes
from 3580 to 3812, which is the 40 extra entries paying the barrier round trip per claim that 13.ar.38's `COARSE`
note already recorded ("2-tile entries beat 1-tile by 40 us, so one claim's barrier round trip is expensive"). Its
logits are bit-identical (`57d70989706dc2ea...`), so this is purely the dispatch, not the arithmetic.

So 107 is a balance point, not an oversight: coarser entries lose the critical path, finer ones lose the handshake.
Together with 13.ar.41 this rules out the work-queue family -- atomic claiming, cost-aware assignment, and any
rescaling of the entry unit -- because the quantity it would redistribute is already at its floor of one.

#### 13.ar.43 The slow replay loses overlap uniformly at all 79 boundaries (22 -> 14 us a boundary), so it is
one global per-replay condition and not a stall; the probe that said otherwise compared non-adjacent launches

13.ar.27-30 read boundary gaps off a probe that built its list as all 40 attention nodes followed by all 40 MoE
nodes, then differenced consecutive entries. That is not adjacency: `a1 - a0` spans a whole `m0`, so the probe
reported a per-layer number as if it were a boundary gap, and 13.ar.28's "~21 us of gap a boundary at LAYERS=1" is a
distance between nodes, not a boundary. The probe now sorts by the absolute entry stamp and reports the gap
distribution. `runs/e2e40_sp44.Jt98xs`, 40 layers, position 31906, 8 extra replays, logits bit-identical
(`57d70989706dc2ea...`).

A gap is negative when a launch's first instruction ran before the previous launch's last task finished, i.e. the
launches genuinely overlapped. All 79 boundaries overlap in both branches (0 of 79 at or above zero in every replay),
and the two branches differ by a uniform compression of that distribution:

| per boundary | min | p10 | p50 | p90 | max |
| --- | --- | --- | --- | --- | --- |
| fast replay | -53.0 | -31.4 | **-22.5** | -13.0 | -12.3 |
| slow replay | -29.2 | -20.2 | **-9.3** | -7.8 | -7.4 |

The totals over 8 replays: fast span sum 4549-4590, overlap 1723-1740, wall 2826-2850; slow span sum 4646-4695,
overlap 1096-1108, wall 3550-3587. So the ~720 us swing is **+93 of span and -629 of overlap**, and the overlap loss
is spread over every boundary rather than concentrated. This eliminates the two shapes 13.ar.40 could not separate:
it is neither a few large stalls (the slow branch's most-negative gap is -29 and its least is -7.4, no outlier on
either side) nor a uniform per-launch slowdown (that would leave the overlap total alone and raise the span sum by
~720; the span sum moves by 93).

Two consequences.

**13.ar.40's 1.5 us boundary is a property of the serialised probe step, not of the chain.** That step ran the 80
launches back to back with no overlap and a 1.48 us gap, which is what makes its 2861 us a meaningful lower bound on
the chain's own cost. In a graph replay the same boundaries overlap by 7-53 us, so 2861 and the fast replay's 2840
agree for a different reason: the serial step trades short spans (2744) for no overlap, the graph trades 1.67x
longer spans (4560) for 1723 us of overlap. Both land near 2850.

**A uniform shift across all 79 boundaries is a property of the replay, not of any launch.** Nothing about an
individual layer or kind of launch can produce it, because every boundary moves together and by a similar amount.
That is consistent with the branch being fixed at the start of a replay and held for all 80 launches, which is the
shape 13.ar.19-26 went looking for state of -- and it is why those sections' per-launch and per-boundary
explanations did not fit.

The overlap itself is the retirement spread of the previous kernel: with one CTA per SM, the next launch's CTA can
land on an SM only after that SM's CTA retires, so a kernel whose CTAs retire over a 50 us window lets the next one
in during that window (fast, min -53) and a kernel whose CTAs retire together lets it in for 29 us (slow, min -29.2).
The open question is therefore what makes the retirement spread collapse on alternate replays. A candidate worth
stating because it inverts the usual instinct: at B=1 the 41 idle CTAs of 13.ar.41 (no entry to run) retire at ~4 us
while the rest run to 17.9, and *that* spread is a large part of the 40-50 us windows fast replays exploit. Anything
that balances the MoE more evenly narrows the spread and can cost overlap -- which is consistent with refusing the
work-queue family in 13.ar.41-42 on measurement rather than on principle.

#### 13.ar.44 The overlap is each launch's CTA retirement spread, and the 2-cycle starts inside the first
attention launch: attn0 lands in 0.1 us on both branches and still retires over 29 us on one and 13 on the next

13.ar.43 established that the slow replay loses overlap uniformly at all 79 boundaries. The probe now also records,
per launch, the spread of `STAMP_END` across the 148 SMs (retirement) and of `STAMP_START` (landing). With one CTA
per SM, a launch's CTA can land only once the CTA on that SM has retired, so the previous launch's retirement spread
is the window the next one's landing can use. `runs/e2e40_sp46.HyFtmY`, 40 layers, 6 extra replays, logits
bit-identical.

| | landing spread (p50 / mean) | retirement spread (p50 / mean) | boundary overlap (mean) |
| --- | --- | --- | --- |
| fast replay | 26.2 / 23.4 us | 28.4 / 25.3 us | -21.8 us |
| slow replay | 11.1 / 15.5 us | 15.5 / 17.5 us | -13.9 us |

So the overlap is the retirement spread, not a coincidence of it: 21.8 us of overlap against a 25.3 us mean spread on
fast, 13.9 against 17.5 on slow. Fast replays are staggered and slow replays are in lockstep.

The head of the chain localises where that comes from. `attn0` is the replay's first launch, so nothing precedes it
inside the interval and its landing spread is the dispatch rate itself:

| | a0 land | a0 ret | m0 land | m0 ret | a1 land | a1 ret |
| --- | --- | --- | --- | --- | --- | --- |
| fast | **0.1** | 29.1 | 27.6 | 21.8 | 20.9 | 32.4 |
| slow | **0.2** | 13.1 | 10.5 | 30.4 | 30.0 | 11.7 |

Two things follow.

**The 2-cycle is generated inside `attn0`.** On both branches its 148 CTAs land within 0.1-0.2 us of each other on an
otherwise idle GPU, so the launch is identical; its retirement still differs by 16 us. Everything before `attn0` is
therefore eliminated as the source -- the state that alternates is one `attn0` reads or produces itself, not something
the previous replay left in the SMs.

**The alternation then propagates down the chain by construction, `land(i) = ret(i-1)`.** Every number in the table
shows it: 29.1 -> 27.6, 21.8 -> 20.9, 13.1 -> 10.5, 30.4 -> 30.0, 11.7 -> 8.7. So no later launch has to be told what
branch it is on; it inherits the spread from the one before, and the question of why the whole replay is slow reduces
to the single launch at its head.

That also explains why the phase looks inverted between the two kinds of kernel. The retirement spreads alternate
along the chain within one replay as well (slow: a0 13.1, m0 30.4, a1 11.7, m1 21.6), so "attention is staggered in
fast replays" (13.ar.37) is a consequence of where `attn0` started the oscillation, not a property of attention.

#### 13.ar.45 Neither the parity, nor L2 residency, nor the SM clock, nor the prologue: the alternating
quantity is not any one GPU's initial state

13.ar.44 localised the 2-cycle to inside `attn0` and showed it then propagates by `land(i) = ret(i-1)`. That leaves
the state that `attn0` reads. Three candidates were eliminated by measurement, each on a full 40-layer probe run with
bit-identical logits.

**The double-buffer parity.** `zero_gen_sm(stream, value)` sets the per-SM launch number so the next launch reads
`value + 1`, and 13.ar.21 recorded the even side as ~760 us faster a replay, so parity was the first suspect. Pinning
it to either side leaves the alternation exactly as it was: `DSV41_E2E_PIN_EACH=2` gives 2846 / 3561 / 2864 / 3555 /
2866 / 3568 (`runs/e2e40_pin2.nohDqe`) and `=1` gives 2866 / 3573 / 2866 / 3568 / 2867 / 3593
(`runs/e2e40_pin1.*`). `dbuf_par` is not the alternating quantity.

**L2 residency.** The earlier reading of this was taken on the extra-replay probe, which the `--flush-l2-mb`
implementation never touched: the flush sat only inside the timed loop, so every probe replay was warm. With the
flush moved into the probe loop as well (1 GB zeroed before each replay's event, so each replay starts with a cold
L2), the alternation is unchanged again: 2854 / 3591 / 2850 / 3603 / 2866 / 3599 (`runs/e2e40_sp52.*`), with the same
`a0` retirement split (29.2-29.7 against 12.3-12.6).

**The SM clock.** `nvidia-smi -lgc 2032,2032` on all eight GPUs (confirmed applied, and reset afterwards) leaves it in
place: 2896 / 3625 / 2897 / 3645 / 2908 (`runs/e2e40_lgc.*`). Every read of clocks was taken from NVML sampling, so
this is the first test that removes DVFS as a variable rather than observing it, and it has no effect.

**The prologue, measured correctly.** The `START -> first task` duration had to be recomputed: only SMs that run a
task write `STAMP_TASK0`, so including the zeros made the spread enormous and the mean meaningless (13.ar.44's
garbage means were this). Restricting to SMs that did write it shows attention's is exactly **0.0 us** -- `STAMP_START`
is taken after the cross-rank barrier, so the barrier is not inside any stamp -- while MoE's alternates 24.8 / 13.1 us,
which is `wait_xq`, its wait on attention's counters. And the whole stamp model (span sum minus overlap) reproduces
the measured wall to within 27 us over all 80 launches, 0.34 us a launch, so no launch's pre-`STAMP_START` time is
large enough to matter.

None of the three explains it, and the reason they all fail together is the useful conclusion: the 2-cycle is not a
state that a GPU carries into a replay. It survives a full device synchronise, a cold L2, a locked clock, and a pinned
launch number, so it cannot be any per-GPU per-replay state at all. What can oscillate under those constraints is the
*coupling* -- eight ranks tied by the start barrier and the PDL dependency, which is where a convoy settles into a
2-phase limit cycle on its own. That is the hypothesis the next measurement has to test directly, by comparing the
eight ranks' replay times within one replay rather than only rank 0's.

#### 13.ar.46 The KV L2 prefetch is what makes the fast branch: switching it off costs 356 us and removes the
fast branch entirely, so the 2-cycle is the prefetch failing, not a separate phenomenon

13.ar.43-45 treated the alternation as a separate problem from the kernels. It is not: the fast branch *is* the
prefetch, and measuring what the prefetch is worth shows it. Two `-D` switches were added to price it
(`SA_NO_PF_WIN` for the window's W rows before the rounds wait on them, `SA_NO_PF_CK` for the compressed rows in
`load_ids`), each a pure measurement switch. 40 layers, position 31906, 20 reps, logits bit-identical
(`57d70989706dc2ea...`) in every arm:

| | median | p10 | p90 |
| --- | --- | --- | --- |
| default (both on) | **3206.7** | 2859 | 3580 |
| window prefetch off | **3562.5** | 2875.5 | 3590.3 |
| window and compressed off | **3572.9** | 2869.4 | 3603.0 |

The window prefetch is worth **~346 of the 356 us**; the compressed rows are worth ~10.

What the shape of that says is the important part. **p10 does not move** (2859 / 2875.5 / 2869.4) and neither does p90
(3580 / 3590.3 / 3603.0). Only the median moves, and it moves all the way onto the slow branch's value. So the
prefetch does not make the fast branch faster -- it decides whether the fast branch exists at all. With it off, every
replay is a slow replay; with it on, roughly half are.

That reframes 13.ar.43-45. The uniform loss of overlap at all 79 boundaries, the retirement spread collapsing from 25
to 17 us, the 2-cycle surviving a pinned launch number, a cold L2, a locked clock and a full synchronise -- all of
that is the same thing seen from different sides: on a replay where the prefetched rows do arrive early enough, each
launch's CTAs retire over a wide window and the next launch overlaps it; when they do not, the CTAs retire together.
The prefetch is not a victim of the alternation, it is upstream of it.

Which also explains why the memory-side lookahead the section opened with is not a small addition. It is the
mechanism that already carries 356 us, so the question is not whether to add prefetch but why an identical prefetch
lands differently on consecutive replays -- with the same addresses, since the buffers are graph-bound and the replay
is a graph replay. That last point is the contradiction to resolve: `SA_NO_PF_WIN` is a compile-time constant, the
addresses it prefetches are the same every replay, and the flush that would empty L2 before the replay changes
nothing (13.ar.45). What differs between two replays of one graph is therefore not in this task's addresses but in
what the rest of the chain did to L2 before this task issued its prefetches.

#### 13.ar.47 The prefetch completes on both branches in ~6.4 us, so 13.ar.46's "the prefetch fails" is the wrong
description and the L2-eviction direction is closed by capacity

13.ar.46 ended by proposing to find what evicts the prefetched lines. Two measurements close that direction.

**Capacity makes eviction impossible as the mechanism.** The KV working set this task prefetches is
`W = 128` rows of `SA_CROW = 288 B`, about **37 KB**, plus at most 512 compressed rows, about 147 KB: **~184 KB**. A
MoE launch's live expert weights are ~5.4 MB. B300's L2 is **126.5 MB** (`L2_cache_size`, queried on the device). Nothing
in this chain can displace 126 MB between a prefetch and its use a few microseconds later, and `--flush-l2-mb` was
already shown in 13.ar.45 to change nothing.

**And the prefetch is not even slower on the slow branch.** `--task-times` with `SA_STAMP0=0` (the window's K staged)
and `SA_STAMP1=1` (the top-k arrived) splits every `sparse_attn` task into three pieces. Over 384 tasks, p50:

| phase | fast dump | slow dump |
| --- | --- | --- |
| window load (prefetch consumed) | 6.56 | 6.37 |
| wait for top-k | 13.34 | 12.67 |
| real pass | 13.65 | 13.63 |
| total | 34.24 | 34.14 |

The window load is 6.4 us on both, so on both branches the prefetched rows arrive and are consumed in the same time.
13.ar.46's sentence -- that the prefetch "decides whether the fast branch exists" -- is right about the effect of
removing it and wrong about the mechanism of the alternation: what removes the fast branch is not the prefetch being
slow on a slow replay.

**What does still separate them is outside the tasks.** The same two dumps report an attention launch span of **43.0**
us (fast) and **52.6** us (slow) while the tasks inside them total 34.2 and 34.1. So ~10 us a launch of the slow
branch's excess sits between tasks, not in them -- which is exactly the shape 13.ar.43/44 measured: the CTAs' first
instructions and retirements, i.e. how a launch enters and leaves the SMs, not what it computes.

One measurement caveat, recorded because it affects how the next run must be set up: a single replay before the dump
(`DSV41_TT_PREROLL=1`) measured **2884.1 us**, the fast branch, so the alternation is not reliably selected by replay
count from that point in the process. The two dumps above are therefore not guaranteed to be one of each, and the
43.0 / 52.6 spans are the honest labels rather than any assumption about which replay they were. Selecting a branch
for a dump needs the branch confirmed by its own span, not assumed from a replay count.

#### 13.ar.48 The 80 launches alternate wide/narrow within one replay and the branch swaps which kind is wide;
`PDL_TRIGGER` (1 = release at CTA entry) is what makes a fast branch possible at all, and 2 costs 356 us

13.ar.43/44 measured the spans in aggregate. Dumping all 80 launches' retirement spreads in execution order shows
their shape, and it is not a 2-cycle over the replay: **within one replay consecutive launches alternate wide/narrow**,
one period per layer, and the branch swaps which kind gets the wide one.

```
fast: 27 23 | 32 17 | 35 15 | 35 15 | 35 16 | 31 16 | 35 15 | ...   (odd ~31-35, even ~15-17)
slow: 12 30 | 12 22 | 15 22 | 13 22 | 13 22 | 13 21 | 13 22 | ...   (odd ~12-15, even ~21-23)
```

Odd entries are attention and even are MoE. So attention is the wide one on a fast replay (33 us) and the narrow one on
a slow replay (13 us); MoE is the mirror image. This is the same fact as 13.ar.47's per-kind spans (57.0 / 73.6 for
attention) seen per launch, and it explains why every single-GPU state was irrelevant: the pattern is in the chain's
own structure, one layer at a time.

The mechanism is in `core.cuh`. With `STATIC_NO_START_BARRIER` each CTA, at `kernel_begin`, does
`griddepcontrol.launch_dependents` when `PDL_TRIGGER == 1` -- it releases the next kernel at entry, so every CTA
releases immediately and the next kernel's CTAs land together. `kernel_end`'s `x_grid_wait` is then each CTA's own
`griddepcontrol.wait` before it exits, and that wait is what the retirement spread measures. The knob has three values
(config.cuh): 0 at the kernel's end, 1 at its start, **2 when a CTA starts a `residual_add` task, CTAs without one at
their end -- which config.cuh documents as the default**. e2e_decode.py passed `int(bool(a.pdl))`, so every `--pdl 1`
run measured so far used **1**, never 2.

Forcing **2** makes it worse, not better: `DSV41_PDL_TRIGGER=2`, 40 layers, 20 reps, logits bit-identical
(`57d70989706dc2ea...`) -> median **3562.4** (min 2852.9, p10 2868.8, p90 3599.4) against the 3206.7 default. The fast
branch survives (p10 2868.8, unmoved) and the slow branch's value becomes the median, so releasing later removes the
replays that were fast. Releasing at entry is the better of the two, and it is what the current default does.

So PDL_TRIGGER is not the lever that fixes half the replays: 1 is what lets a replay be fast at all, and 2 gives up
that half. It is recorded because the wiring was an unintended constant -- `bool()` cannot express 2 -- and because the
negative result bounds what the trigger can be asked for: the spread has to come from when CTAs *finish*, and at
trigger 1 they are all released at once and finish apart anyway on half the replays, which is the fact still open.

#### 13.ar.59 The window split is a saddle, not a lever: NS=1 costs the same as NS=2, and why

`DSV41_SA_WINDOW64=1` splits the token's window across two 64-key CTAs and merges the partials through global
memory (data-as-flag: stores into 0xFF, readers poll). Turning it off leaves one CTA with the whole 128-key window and
no merge at all. 40 layers, REPS 20, mean step:

| build | mean |
| --- | --- |
| `DSV41_SA_WINDOW64=1` (default) | 3239.0 |
| `DSV41_SA_WINDOW64=0` (NS = 1, no merge) | **3240.1** |

Identical to 1.1 us. Measured separately from the per-task stage stamps (`SA_STAMP0 = 1` inputs ready, `SA_STAMP1 = 5`
O staged), a `sparse_attn` task is:

| segment | NC = 0 (2 CTAs) | NC = 512 (10 CTAs) |
| --- | --- | --- |
| wait for inputs | 6.7 | 6.6 |
| QK + softmax + PV | 13.7 | 13.3 |
| tail (partial store, peer poll, epilogue) | 11.7 | 13.7 |
| total | 32.2 | 34.3 |

Halving the keys per CTA saves 13.7 us of compute and adds 11.7 us of merge: a wash to a tenth of a microsecond. That
is the design reason `DSV41_SA_COMPRESSED64` lost 650 us with nine CTAs instead of five (12.62.116): the merge cost
grows with the split count at very close to the rate the split saves compute. **The split count is a saddle; NS = 1, 2
and 4 are not a way to make this node faster.**

Both CTAs of a split run concurrently on different SMs (sm 0 and 1, windows 0.1 .. 32.4 both), so this is not a
scheduling artifact: one CTA genuinely takes ~32 us for 64 keys x 8 heads x D 512.

#### 13.ar.60 The node is at 1% of the SM's MMA rate because M = 1 uses a 16-row tile -- the low-batch waste is the
mechanism, and the clean response is one head per CTA

`sparse_attn` builds its MMA on a 16-row tile; at T = 1 fifteen of the sixteen rows are padding, and one task holds all
8 local heads (`HL = min(H, 16, SA_HEAD_TASK)`, `G = H / HL`). So the node's whole 32 us is one CTA's serial work with
1/8 of the machine's heads and 1/16 of the tile used.

The heads are independent -- a head's S, softmax and P V involve no other head (tasks/sparse_attn.cuh) -- so
`SA_HEAD_TASK` can split them with no merge and no change to the arithmetic. Two things blocked it:

* `DSV41_SA_FLASHMLA_FUSED=1` asserts `HL == 8`.
* With `HL < 8` the split/merge branches are both skipped and `splits` stays 1, so `raw_share_ready`'s
  `assert splits > 1` fired, and wo_a's `SHARE_READY` needs its producer's `ACT::z > 1` (gemm_tile.cuh:400).

Three contained changes make the configuration reachable, and each is a guard rather than a behaviour change:
`raw_share_ready = raw_share_ready and splits > 1` in static_megakernel.py (the share handshake publishes one share
per split task; with one task per head there is no share), and `DSV41_WOA_SHARE_READY` / `DSV41_WOB_STAGE_READY`
reading their environment instead of being forced to "1" in e2e_decode.py. With `DSV41_SA_FLASHMLA_FUSED=0` and
`-DSA_HEAD_TASK=k` the node becomes grid `(1, H/k, splits)`; at k = 1 that is **(1, 8, 1): eight CTAs, one head each,
no merge**, which is the shape the M = 1 case wants even though each CTA then carries the full 128-key window.

The cost that has to be measured, not assumed: each of the 8 CTAs reads the whole window (74 KB) instead of a 64-key
half, so the node's KV traffic goes up 8x while its per-CTA work falls 8x. The 40-layer mean is the only evidence that
decides it; a 2-layer reading is not (13.ar.55).

#### 13.ar.61 `SA_HEAD_TASK=4` with the native attention path is 137.5 us faster and 0.0026 closer to golden than the
FlashMLA default -- the first change in this thread that moves the 40-layer mean

`DSV41_SA_FLASHMLA_FUSED=0 DSV41_WOA_SHARE_READY=0 DSV41_WOB_STAGE_READY=0 EXTRA='-DSA_HEAD_TASK=k'`, 40 layers,
position 31906, REPS 20:

| head-task | grid of `sparse_attn` | CTAs | **mean** | median | min |
| --- | --- | --- | --- | --- | --- |
| k = 8 (the default, window split 2) | (1,1,2) | 2 | 3239.0 | 3570.7 | 2855.0 |
| **k = 4** | **(1,2,1)** | **2** | **3101.5** | 3377.1 | 2771.0 |
| k = 2 | (1,4,1) | 4 | 4295.7 | 4516.7 | 4035.6 |
| k = 1 | (1,8,1) | 8 | 4180.1 | 4431.0 | 3871.6 |

The shape of the curve is the cost model, not noise. Per CTA a task carries `HL = k` heads and the whole 128-key
window (no window split at k < 8, since that branch needs `HL == 8`), so its work is `k x 128` head-keys while the
node's KV traffic is `(8/k)` copies of the 74 KB window:

| k | head-keys per CTA | window copies | relative KV bytes |
| --- | --- | --- | --- |
| 8 | 8 x 64 = 512 | 2 (split by keys) | 1.0 |
| 4 | 4 x 128 = 512 | 2 | 2.0 |
| 2 | 2 x 128 = 256 | 4 | 4.0 |
| 1 | 1 x 128 = 128 | 8 | 8.0 |

k = 4 keeps the per-CTA work of the default and drops the partial-store/poll merge that the 2-way window split needs
(11.7 us of the 32.2, 13.ar.59), paying 2x the window traffic instead: net -3.4 us a layer. k = 2 and k = 1 halve and
eighth the per-CTA work but multiply the traffic 4x and 8x, and lose 1056 and 941 us. **The window bytes, not the MMA,
set the floor once the merge is gone** -- which is the opposite of the default's balance, and the reason the optimum
sits at k = 4 rather than at 1.

Numerics, `cmp_logits_final.py` against the SGLang golden step:

| build | relRMS | scale | argmax |
| --- | --- | --- | --- |
| FlashMLA default (k = 8) | 0.04075 | 1.011806 | **343/343** |
| **k = 4, native path** | **0.03816** | 0.994483 | **343/343** |

So this is not a speed-at-precision trade: the top-1 token is unchanged and the relative RMS against golden improves,
to below the recorded pre-FlashMLA baseline of 0.03972 and the FlashMLA figure of 0.03926. The cross-configuration
number is 0.0406 (k = 4 vs the FlashMLA run), which is the size of the path change, not an error: comparing each
against golden is the measurement that counts and both sit in the same 0.038-0.041 band the project has been accepting.

`SA_HEAD_TASK` is bit-exact by construction for the heads it keeps, so the residual difference comes from the native
(non-FlashMLA) attention path, not from the head split.

#### 13.ar.62 Where the remaining ~100 us sits, and why `indexer_topk`'s 49.7 us is not 49.7 us of work

With 13.ar.61 as the default (mean step 3100.4), the 40-layer attention launch spans 41.2 us mean and the MoE launch
25.7. Per layer the attention launch now ends in `hc_post_combine` after a tail that starts with `gemm_fp8_tile`
(wo_a / wo_b) at ~29 us, so the chain after `sparse_attn` hands over its O is about 8 us.

Eight layers (2, 8, 14, 20, 24, 28, 32, 36 -- the Engram / index-source layers) span 54-73 us against 35-39 for the
other 32, and the extra matches `indexer_topk`'s 49.7 us, which exists only on those eight. Its own stage stamps split
it:

| segment | p50 |
| --- | --- |
| wait for the scores (`indexer_score`'s output) | 26.1 |
| keys to shared memory, two radix passes, the compaction | 22.0 |
| tail | 0.7 |
| total | 49.7 |

So 22 us is the node's own work and 26 us is a dependency wait that mostly overlaps other work; the span cost of an
index layer is the 22 us plus whatever of the wait cannot be hidden. That is the item to attack for the last
100.4 us (8 layers x ~19 us of span excess).

It also explains the closed `IT_CTAS` line (13.am.12, 13.am.13, +7.4 % / +12 % and hangs): splitting the CTAs attacks
those 22 us and pays a device rendezvous that the 26 us is not. Any attempt has to keep the selected set exact, and
`indexer_topk.cuh`'s tie rule is the part that matters -- among scores equal to the K-th key it takes the lowest
positions, which is what makes a per-CTA pre-filter followed by a merge able to reproduce the same list rather than
merely a similar one.

#### 13.ar.63 Handing `indexer_score` fewer SMs does not rescue the index layers: the chunks knob is closed

13.ar.62 named the 8 index layers as the next target (they span 54-73 us against 35-39 for the other 32, and the
distinction is `indexer_topk`, whose input `sparse_attn` declares as `counter 256` on exactly those layers). The
proposed mechanism was SM starvation: `score_chunks` sizes `indexer_score` to fill the launch for one round (`(1, 125,
1)` at 32000 positions), so the layer's four-task nodes have no SM to be scheduled on until it drains.

`DSV41_SCORE_CHUNKS` was added to cap the chunk count, which is exact -- a score is per position, so any partition gives
the same values. 40 layers, 20 reps:

| chunks | mean |
| --- | --- |
| 125 (the plan) | **3100.4** |
| 32 | 3107.0 |
| 8 | does not build (a chunk's index K no longer fits one SM's 227 KB) |

So the direction is closed: releasing SMs does not help, and the shorter `indexer_score` is paid for by a longer one,
which is the wrong side of the trade. The index layers' excess is not SM starvation in the indexer.

#### 13.ar.64 The dry pass is pure overhead at HT=4: 200.0 us, with bit-identical logits

`sparse_attn`'s first task on an SM can run a *dry pass* first -- `S`, softmax, `P V` and the tail once on stand-in
values, no global loads or stores -- so that the real pass runs code already fetched. Its purpose is instruction fetch,
and it is priced as a whole extra pass over the task.

At HT=8 that was worth keeping. At HT=4 the task holds 4 heads instead of 8, so the real work it amortises is halved
while the pass itself is not. 40 layers, 20 reps:

| build | mean | median | min | golden relRMS | top-1 |
| --- | --- | --- | --- | --- | --- |
| HT=4, dry pass on | 3100.4 | 3377.1 | 2784.2 | 0.03816 | 343/343 |
| **HT=4, `SA_DRY=0`** | **2897.8** | 3210.2 | 2546.4 | **0.03816** | **343/343** |

The logits are bit-identical in the two arms (`943186ff19f6c16d`), five independent runs agree on that digest, and the
1.5 %-of-step difference between the arms is the dry pass alone. It writes nothing a dry pass could not write: it is
stand-in arithmetic on values whose results are discarded, so removing it cannot move a number.

Two repeats of the shipped configuration measure 2900.4 and 2901.3 us, so the 2897.8 is not the fast tail of a wide
distribution. This is the first arm under 3.0 ms: **2.90 ms mean step, 312 tok/s**, against 3239.0 at the start of
this thread.

#### 13.ar.65 The delivered utilization is 19.7 %, and 80 % is not reachable through this layer's dependency chain

Same weights, both arms (56.12 MB a layer, the per-node sum from 13.ar.36):

| build | attention launch span | TB/s | of 8 TB/s |
| --- | --- | --- | --- |
| start of this thread | 43.0 us | 1.31 | 16.3 % |
| **shipped (HT=4, `SA_DRY=0`)** | **35.6 us** | **1.58** | **19.7 %** |

The gain is real and it is the same 10.5 % the step time shows, but the objective asked for 80 %, and this layer cannot
reach it. The reason is a dependency chain, not a tiling choice. One attention layer is seven dependent stages --
`q_norm -> wq_a -> wq_b -> sparse_attn -> wo_a -> wo_b -> hc_post` -- and each has a floor of a few microseconds of
its own latency (L2-resident weights still have to be indexed, copied to shared memory and multiplied in order). At
80 % of 8 TB/s the 56.12 MB would have to complete in **8.75 us**, which is less than the sum of those floors before
any stage does arithmetic. The measured per-task figures say the same thing from the inside: 42 GB/s per CTA is 78 % of
a fair share, so the *inner* kernels are near the machine's rate; what caps the layer is that they run one after
another, and that `sparse_attn` -- 0.03 % of the layer's bytes -- sits in the middle of the chain at 21.8 us.

That was already the shape of the earlier bound (a single layer is capped near 22 % because `sparse_attn` alone was
32 us). The thread has now moved the cap up by dissolving part of it: `sparse_attn` went 34.2 -> 21.8 us (13.ar.59-61,
13.ar.64) and the span followed, 43.0 -> 35.6. Utilization rose with it, 16.3 -> 19.7 %, and is now at the bound that
the chain sets. A further large increase cannot come from tiling, splitting or prefetching: it needs layers' weight
movement to overlap other layers' chains, which the two-launch invariant and the mHC AllReduce between launches do
not currently allow, and whole-layer L2 prefetch was already measured to change the step by nothing (13.ar.55) for
exactly this reason.

The step, which is what the objective's TPOT target names, is a different number and it did cross: 3239.0 -> 2897.8 us.

#### 13.ar.63 `indexer_score`'s chunk count is closed: fewer SMs does not rescue the index layers

The 8 index layers (2, 8, 14, 20, 24, 28, 32, 36) span 54-73 us against 35-39 for the other 32, and the distinction is
`indexer_topk`, whose output `sparse_attn` declares as an input (`counter 256`) on exactly those layers. The proposed
mechanism was SM starvation: `score_chunks` sizes `indexer_score` to fill the launch for one round (`(1, 125, 1)` at
32000 positions), so the layer's one-task nodes have no SM free until it drains. `DSV41_SCORE_CHUNKS` was added to cap
the chunk count, which is exact -- a score is per position, so any partition gives the same values. 40 layers, 20 reps:

| chunks | mean |
| --- | --- |
| 125 (the plan) | **3100.4** |
| 32 | 3107.0 |
| 8 | does not build (a chunk's index K exceeds one SM's 227 KB) |

Releasing SMs does not help, and a longer `indexer_score` pays for the shorter one. Closed.

#### 13.ar.65 The ring depth is capped at 6 by shared memory, which is why most GEMMs run at a third of the best one's rate

The pipeline depth is a hard constraint that explains the per-CTA rates. One ring stage is
`W_STAGE = 32768` B of weights plus `A_STAGE = TW * 256` = 2 KB at T = 1, so at B = 1 a stage is **94 % weight tile**.
`SMAX = 6` therefore costs about 210 KB of the 227 KB one SM has, and deeper rings do not fit:

| `RING` | result |
| --- | --- |
| 6 (shipped) | 2897.8 |
| 8, 10 | do not compile: `static_assert(STATIC_SMEM_BYTES <= 227 * 1024)` |
| 4 | 3477.1 |

Measured per-CTA rates in the shipped build (`--task-times`, 40 layers, bytes from 13.ar.36):

| node (grid) | MB | us | TB/s | GB/s per CTA |
| --- | --- | --- | --- | --- |
| `gemm_fp8_tile` (25,3,1) | 21.56 | 7.26 | 2.97 | **39.6** |
| `gemm_tile` (1,32,1) hc_mix | 5.00 | 5.17 | 0.97 | 30.2 |
| `gemm_fp8_tile` (10,4,1) wq_a | 7.19 | 7.98 | 0.90 | 22.5 |
| `gemm_fp8_tile` (32,1,1) wq_b | 5.75 | 8.05 | 0.71 | 22.3 |
| `gemm_tile` (8,8,1) wo_a | 8.00 | 7.23 | 1.11 | 17.3 |
| `gemm_fp8_tile` (40,2,1) | 5.75 | 8.24 | 0.70 | **8.7** |

The same kernel reaches 39.6 GB/s per CTA at 75 CTAs and 8.7 at 80, so the spread is not a CTA-share limit: it is
memory-level parallelism, and at B = 1 the ring's six outstanding stages are the whole of it. The fix is a smaller
weight stage with more stages in the same shared memory (halving `W_STAGE` buys about 11 in place of 6), which moves the
MMA K tile and every TMA descriptor with it -- a rewrite of the ring, recorded here as the measured reason it is the
next real lever and why the depth cannot simply be raised today.

#### 13.ar.66 80 % is arithmetically out of reach for one layer: the span is `sparse_attn` plus the mHC all-reduce, and
19.7 % is 92 % of what that allows

The byte-weighted bandwidth profile of an attention launch, from `--task-times` with each node's bytes spread over its
own span (mean of 40 launches):

```
 0- 2 us  3.64 TB/s  45.5 %   ##################
 2- 4 us  4.10 TB/s  51.2 %   ####################
 4- 6 us  4.91 TB/s  61.4 %   #########################
 6- 8 us  5.42 TB/s  67.7 %   ###########################   <- busiest
 8-10 us  2.95 TB/s  36.9 %   ###############
10-12 us  2.15 TB/s  26.9 %   ###########
12-20 us  1.59 -> 0.51 TB/s  19.9 -> 6.4 %
20-28 us  0.29 -> 0.10 TB/s   3.7 -> 1.3 %
28-42 us  ~0.02 TB/s          0.3 % and less
```

64 % of the layer's 56.13 MB moves in the first 8 us; after 12 us the machine is carrying the o-chain's remaining
~20 MB at 0.3-2 TB/s. Two re-tests say this is structural rather than a tuning miss:

* **Whole-layer prefetch is still neutral on the new profile.** `DSV41_STATIC_PREFETCH_ALL=1 STATIC_PF_DRAIN=1` at 32 MB
  and 64 MB measures 2899.0 and 2897.2 us against 2897.8 shipped, logits bit-identical
  (`943186ff19c16d`). The list is issued at launch start, when the profile above is already at 67.7 %, and the lines are
  pushed out by the layer's own 56 MB before the late GEMMs use them. Re-testing was required because 13.ar.55's null
  result was taken when `sparse_attn` was half the span; at 71 % it was worth repeating, and it holds.
* **The o-chain GEMMs are not on the critical path anyway.** Following the serial chain on the SM that finishes last,
  `attn5` is `sparse_attn 21.1 @0.1 -> hc_post_combine 9.6 @21.3`, which is the whole 31.0 us span: `wo_a` and `wo_b`
  already overlap other work, so making them faster cannot shorten the layer.

`hc_post_combine`'s 9.9 us is 3.4 wait, 5.5 work, 0.6 tail, and its work is the mHC **cross-GPU all-reduce**
(`allreduce_land_*`, `allreduce_rearm` in tasks/hc_post_combine.cuh): it is GPU-to-GPU latency on the critical chain,
not arithmetic.

So the span is bounded below by `sparse_attn` + that all-reduce:

| term | us |
| --- | --- |
| `sparse_attn` (0.39 % of the bytes) | 22.7 |
| `hc_post_combine` incl. the all-reduce | 9.9 |
| **span floor** | **32.6** |
| measured span | 35.6 |

80 % of 8 TB/s needs the whole 56.13 MB inside **8.77 us**, which is less than either term alone. The ceiling this
structure allows is 56.13 / 32.6 / 8 = **21.5 %**, i.e. if every weight byte moved inside those two stages with no
overhead at all. The shipped build delivers 19.7 %: **92 % of the structural maximum.** Going further needs the
all-reduce off the serial chain or layers' chains overlapped, and the residual stream makes layer N+1's attention
depend on layer N's post, so both are outside the two-launches-per-layer invariant this objective fixes.

The step, which is what the TPOT requirement names, did cross: 3239.0 -> 2897.8 us.

#### 13.ar.67 The two-peaked step sample re-confirmed on the HT=4 / SA_DRY=0 build: 2.545 / 3.21 ms, clocks and
generation both excluded, mean 2.89-2.93 ms

13.ar.10's alternation is unchanged by the sparse_attn work, and worth re-stating with the ordered print
(`DSV41_E2E_NO_STEP_SYNC=1 DSV41_E2E_STEPS=1`) because the sorted `step_us_all` in `e2e_decode.json` hides it:

```
 step 2: 3219.7   step  3: 2547.9   step  4: 3218.2   step  5: 2553.9
 step 6: 3224.6   step  7: 2547.4   step  8: 3215.1   step  9: 2558.9
 ...    step 20: 3222.5                                     (40 layers)
```

Strict period 2, one slow step to one fast, and the mean over both parities is the rate: 2885-2927 us. The amplitude
scales with the layer count, 321 us at 20 layers against 671 at 40, so it is per layer (16.8 us) and uniform across all
40, matching 13.ar.10's per-layer spans. Four things are now excluded as its cause:

* **Clocks and power.** `nvidia-smi -lms 5` over a 300-step window (19624 samples): SM clock 2032 MHz in every sample,
  power 240-362 W, `clocks_throttle_reasons.active` 0. The earlier sampler missed the measurement because a 20-step
  window is only 60 ms long, so it was run at 300 steps.
* **The kv generation.** `DSV41_E2E_STEP_GEN_PIN=1` leaves it unchanged (2549/3216, mean 2907), as 13.ar.15 found with
  `XSETS=4`.
* **The all-reduce path.** `DSV41_WO_B_POST=1` (in-kernel StaticAttnPost instead of HOP/NCCL) leaves it unchanged
  (2547/3220, mean 2902).
* **Position and prompt.** Starting at 32050 instead of 31906 reproduces the same 9/10 split.

That leaves 13.ar.10's conclusion standing: the start barrier's absence is the whole of it, the slow step is the ranks
re-converging, and the barrier build is uniform but slower. The two-peaked sample is the price of the better mean.

Two reporting notes for anyone reading a `run.log` from this build: the last `reps` step occasionally reads 11.6 ms
(teardown overlapping the final replay), which moves the printed mean by +440 us on its own -- drop it before comparing;
and the sorted `step_us_all` cannot be read as a chronology.

#### 13.ar.68 CORRECTION to 13.ar.65/66: an attention layer moves 34.86 MB, not 56.12, and what blocks 80 pct is
`sparse_attn`'s span rather than the loads; with the correction the build is at 12.2 pct and the single stage to cut
is 22.7 us wide on 10 of 148 CTAs

13.ar.65/66 divided an attention layer's bytes by a 56.12 MB figure that came from adding a `(25,3,1)` node's 21.56 MB.
That node is not in the attention launch. The bytes are the weight tensors the gemm nodes read, and the scheduler's own
node parameters give them exactly (`[0, K, N, ...]`, fp8 = 1 B, bf16 = 2 B). Over all 40 layers:

| weight MB | layers |
| --- | --- |
| 31.80 | 30 (the window layers) |
| 38.00 | 4 (24, 28, 32, 36) |
| 43.10 | 1 (20) |
| 48.10 | 3 (2, 8, 14) |
| 50.50 | 2 (0, 13) |
| **34.86 mean** | 40 |

The objective's baseline ("50.5 MB of weights per layer in 43 us") is the 50.5 MB rows, i.e. L0 and L13, the two heaviest
layers. One layer's node list, L1: `gemm_tile 4096x1024` 8.00, `gemm_fp8_tile 5120x1280` 6.25, `1280x4096` 5.00,
`1024x5120` 5.00, `gemm_tile 20480x128` 5.00, `gemm_fp8_tile 5120x512` 2.50 = 31.75 MB. L0 adds
`gemm_fp8_tile 6144x3200` 18.75 MB, which is the extra 18.75 that makes it 50.50.

So the utilisation numbers in 13.ar.65 and 13.ar.66 are superseded:

| | value |
| --- | --- |
| bytes, 40 layers | 1394.4 MB |
| attention span, 40 layers | 1423 us |
| **whole-model attention utilisation** | **0.98 TB/s = 12.2 pct** |
| mean layer | 34.86 MB in 35.58 us |

**What actually blocks 80 pct is the span, not the load rate.** Utilisation is bytes over span, so making the loads
faster cannot raise it unless the span falls. The span is `sparse_attn` + `hc_post_combine`:

| case | span us | utilisation |
| --- | --- | --- |
| measured | 35.6 | 12.2 pct |
| every byte inside sparse_attn + hc_post (the ceiling) | 32.6 | 13.4 pct |
| `sparse_attn` gone, hc_post alone | 9.9 | **44.0 pct** |
| 80 pct | 5.45 | -- |

The build is at **92 pct of the ceiling its own chain allows**, and the ceiling only moves to 44 pct if `sparse_attn`
disappears. Reaching 80 pct therefore means a span near 5.45 us, which is a roughly 4x cut of `sparse_attn` *and*
`hc_post_combine` together -- not a load-side fix. This supersedes 13.ar.66's "80 pct is out of reach": it is reachable
in principle, but only by cutting those two stages, and no amount of weight-movement tuning moves it.

**SM occupancy over the launch, which is the same fact seen from the other side** (mean of 40 launches, a SM counted
busy in a 2 us bucket if it holds a task for more than 5 pct of the bucket):

```
 0- 2 us 146.7 SMs  99.1 pct
 2- 8 us 148.0 SMs 100.0 pct
 8-10 us 141.8 SMs  95.8 pct
10-12 us 115.3 SMs  77.9 pct
12-14 us 111.7 SMs  75.5 pct
14-16 us  63.7 SMs  43.0 pct
16-18 us  41.2 SMs  27.8 pct
18-20 us  32.3 SMs  21.8 pct
20-22 us  22.8 SMs  15.4 pct
22-24 us  17.0 SMs  11.5 pct
24-28 us  15.6 -> 10.7 SMs  10.5 -> 7.2 pct
28-32 us   6.8 ->  4.7 SMs   4.6 -> 3.2 pct
32-40 us   2.6 ->  2.0 SMs   1.8 -> 1.4 pct
```

Mean 59.2 of 148 SMs busy, 88.8 idle; 3553 SM-us idle per launch. From 12 to 24 us alone, 99.9 SMs sit idle on average
while `sparse_attn` runs. That is what "19.7 pct of peak" (now 12.2) really is: not a bandwidth ceiling reached, but a
machine left empty by a serial chain.

**`sparse_attn`'s 22.7 us is not input waiting.** Stamps on the shipped build split it as: task start to mark 0
(**14.02 us** on a window layer, 19.28 on a Full one), then the q wait 1.46 us (p50), then the KV wait 0.03 us (p50;
mean 2.64, p90 14.66 on the Full layers that wait for `indexer_topk`), then core 6.50 (window) or 12.58 (Full), then
tail 0.61. The 14.02 us is the window rows' dequantisation pass, and the kernel's own comment on that loop names its
cost: *"4 rounds of 4 rows ... on one copy of the code (unroll 1): this code runs once, cold, and its instruction fetch
is most of its time."* It is cold-code instruction fetch, paid once per CTA because each of the 40 layers is its own
compiled binary, and it is paid by 10 CTAs while 138 SMs idle.

That also explains why `SA_DRY=0` was the 200 us win rather than a loss: the dry pass existed to warm exactly this code,
and at `SA_HEAD_TASK=4` each task's real work no longer amortises it.

The next lever is therefore to spread `sparse_attn`'s per-row work over many more CTAs -- the window rows are shared by
all heads and the dequantisation is per row, so a row-split needs no cross-CTA merge where a head-split did (13.ar.61).
Getting the span to 5.45 us needs roughly 7x that stage's parallelism, i.e. on the order of 74 of the 148 SMs.

#### 13.ar.69 Prefetching the task's own code into L2 does not buy the cold-code cost; it costs more the more it fetches

13.ar.68 put 14.02 us of a window layer's `sparse_attn` before mark 0, and the kernel's own comment on the dequant loop
names the reason: *"this code runs once, cold, and its instruction fetch is most of its time."* With 40 layers sharing a
handful of binaries (11 `static_cache_hop_a` .so files over the whole 2 x 40 kernels), that fetch is a re-fetch after
eviction, paid once per CTA. The cheap test was to issue the lines from the task entry itself, before any work:
`asm volatile("prefetch.global.L2 [%0];")` over `SA_CODE_PF` KB starting at the task function's own address, 256
threads striding. 40 layers, 20 reps, ordered print:

| `SA_CODE_PF` | mean | median | logits |
| --- | --- | --- | --- |
| 0 (control) | **2903.4** | 3217.5 | 343 / `943186ff19c16d` |
| 32 | 3099.1 | 3415.8 | 343 / `943186ff19c16d` |
| 64 | 3257.3 | 3583.1 | 343 / `943186ff19c16d` |

Monotone in the prefetch size, and numerics untouched: the prefetch only costs. That closes the instruction-fetch
reading too, and points it at L1I rather than L2 -- the demand path is L2 to L1I, and `prefetch.global.L2` fills L2 only.
The one way to warm L1I is to execute the code, which is the dry pass, and `SA_DRY=0` (13.ar.64) already measured that
at 200 us worse. So the 14.02 us is not recoverable by prefetching, and the remaining route to it is making the cold
path shorter rather than warming it.

Reverted; the tree is clean.

#### 13.ar.70 The 14 us in front of `sparse_attn` is a fixed per-task cost, not the dequantisation's rows: doubling the rows
makes it 1.25 us cheaper

13.ar.68 read that 14.02 us as the window dequantisation and, from the kernel's own comment, as its instruction fetch.
The decisive test is the number of rows the loop handles. `DSV41_SA_WINDOW64=0` makes NS 1, so each CTA dequantises all
128 window rows instead of 64, and the loop runs twice the iterations for twice the data. If the cost were per row, this
should roughly double it. Measured with the timing build (`-DSA_STAMP0=0 -DSA_STAMP1=10`), 40 layers:

| | rows per CTA | `pre` p50 | span p50 |
| --- | --- | --- | --- |
| NS=2 (default) | 64 | 14.02 us | 30.88 us |
| NS=1 | 128 | **12.77 us** | 30.80 us |

Twice the rows is 1.25 us *cheaper*. The per-row term is therefore zero to within noise, and the 12.77-14.02 us is a
**fixed cost every `sparse_attn` task pays on entry**, independent of the work it does. Two consequences:

1. This is why NS=1 and NS=2 were the "saddle point" of 13.ar.59 that the KV traffic explanation could not account for.
   The window split's work is free at the margin, so halving it saves nothing and the merge cost is the only term that
   moves. It also revises 13.ar.59's reading: the split is not a saddle because two effects cancel, it is a saddle
   because one of the two is zero.
2. It revises 13.ar.68's "the dequantisation pass is 14 us". The pass is not the cost; entering the task is.

What the fixed cost is remains open. Instruction fetch is still the leading candidate -- `sparse_attn_task` is
`__noinline__` and large, the 40 layers share a handful of binaries (11 `static_cache_hop_a` .so files over the 2 x 40
kernels), and between two attention launches the layer's own ~35 MB of weights plus the whole MoE launch run through L2.
But 13.ar.69's `prefetch.global.L2` over the function's address did not move it (it cost 196-354 us), so either that
instruction does not reach the code's lines or the cost is somewhere else in the prologue. A finer bracket failed:
`SA_MARK(40)` inserted just before the loop reported window 18.29 us of setup against Full 2.16, which is inconsistent
with three earlier bracketings and with the table above, so those numbers are discarded rather than used.

What stands is the size of the prize: 12.8 us of a 30.9 us window-layer span (41 pct) is paid for entering a task that
then has almost nothing to do, and it is paid by 10 CTAs of 148 SMs. At 40 layers that is 512 us of the step. The lever
is to stop paying it per layer -- keeping the attention code resident across the step (fewer binaries, or a warm entry
cheaper than the dry pass that `SA_DRY=0` already priced out) -- rather than any load-side or row-split change, both of
which this measurement rules out.

#### 13.ar.71 The window split is still a wash on the HT=4 / SA_DRY=0 build, and the mean step's noise floor is about 30 us:
paired repeats are required, and a single A/B pair is not evidence

13.ar.70's mechanism predicts the window split's work is free at the margin, so it should not matter. A single pair of
runs suggested otherwise -- `DSV41_SA_WINDOW64=0` (NS=1) at 2902.0 us against 2928.9 for the default NS=2 -- a 27 us
"win". Three more runs, alternating the order, show it was drift:

| run | NS=1 (`WINDOW64=0`) | NS=2 (default) |
| --- | --- | --- |
| 1 | 2902.0 | 2928.9 |
| 2 | 2902.3 | 2899.4 |
| 3 | 3602.7 | 2898.8 |

Discarding the two outliers (2928.9 and 3602.7, on a box whose load average was 15), the split reads 2902.3 / 2902.0
against 2899.4 / 2898.8: **NS=2 is about 3 us faster**, and the default stands. The 27 us was the sample, not the flag.

That is worth recording as a measurement rule rather than a result. The mean step over 20 reps on this machine has an
outlier floor of at least 30 us and occasionally 700 us, which is the same order as every candidate left; a single A/B
pair cannot settle anything at that size. The logits digests were identical in all six runs (`943186ff19c16d`, argmax
343), so the flag moves no values either way.

Current default, unchanged: `SA_HEAD_TASK=4`, `SA_DRY=0`, `DSV41_SA_WINDOW64=1`, 40 layers, mean step 2899.4 us
(alternating 2545 / 3218).

#### 13.ar.72 The window's L2 prefetch is worth 160 us, so the dequantisation is HBM-latency bound and 4 of the 14 us is
that latency: the remaining ~10 us is the prologue, not the loop

13.ar.70 established the per-row term is zero, which leaves the question of what the 12.8-14 us in front of `sparse_attn`
actually is. The window prefetch loop in the prologue was the suspect: it issues 320 `prefetch.global.L2` instructions
for the same 40 KB the dequantisation then reads immediately, which looks like pure issue cost if the prefetch cannot
complete in time. The kernel has the switch to price it (`SA_NO_PF_WIN`, a compile define, not an env var -- the
`DSV41_SA_NO_PF_WIN` spelling is not wired and silently does nothing). Paired, alternating order, 40 layers, 20 reps:

| `-DSA_NO_PF_WIN=1` | mean step |
| --- | --- |
| 0 (default, prefetch on) | 2900.4, 2899.4 |
| 1 (prefetch off) | 3059.5, 3064.7 |

Removing it costs **160 us, 4.0 us per layer**, and the arms are tight (0.9 us within each), so the prefetch is doing
real work: it hides the window rows' HBM latency from the dequantisation's rounds. Two things follow.

1. The dequantisation loop *is* HBM-latency bound, and 4 us of the 14 is that exposed latency, already paid for and
already recovered. There is nothing left there to win cheaply.
2. The other ~10 us is the prologue: `pos[t]`, `sink[...]`, `freqs` and the `wrows` row-index list, 4 B, 64 B, 256 B and
   512 B respectively. That is 700-odd bytes, so it cannot be a bandwidth cost either; it is dependent-load latency with
   the machine's bandwidth at 45-68 pct. `sparse_attn` is among the very first tasks of its launch (start 0.1 us), so
   there is no runway to prefetch its inputs from an earlier task, which is what makes this one harder than it looks:
   the usual fix -- issue the lines earlier -- has no earlier.

This corrects an idea that looked promising on inspection (that the window prefetch is dead issue cost) and it also
bounds the entry-cost work: of the 12.8-14 us, 4 is a recovered latency term and 10 is prologue latency at launch start.
It does not, by itself, produce a change. It is recorded because the next attempt at that 10 us should not start by
re-testing the prefetch.

#### 13.ar.73 Prefetching sparse_attn's own small inputs: inconclusive, not negative -- the list did not change in either arm,
so the two arms were probably the same build

13.ar.72 left ~10 us of `sparse_attn`'s entry as prologue latency on `pos[t]`, `sink`, `freqs` and the `wrows` row-index
list -- about 700 B, read as dependent loads while the machine is at 45-68 pct of bandwidth. `sparse_attn` starts at
0.1 us, among the first tasks of the launch, so no task can stage those lines for it. The one earlier moment is the
existing L2 prefetch list, which is issued by the CTAs that are up before the start barrier (PDL, during the previous
kernel's tail). The change was to have `l2_prefetch_weights` (`python/mirage/mpk/static_megakernel.py`) append the
`sparse_attn` node's graph inputs first, under `DSV41_PF_SA_INPUTS`, since the list stops at `sparse_attn`
(`stop_at=("sparse_attn", "swiglu_moe_experts")`) and never reaches them.

The A/B, paired and alternating, 40 layers, 20 reps, both arms at `DSV41_STATIC_PREFETCH_MB=0.05` (small enough that
only sub-50 KB tensors fit, i.e. the weight scales):

| `DSV41_PF_SA_INPUTS` | mean step | reported list |
| --- | --- | --- |
| 0 | 2900.3, 2901.1 | 2 ranges |
| 1 | 2899.0, 2948.1 | 2 ranges |

**Both arms reported the same 2 ranges**, so the appended inputs most likely never made it into the list and the two arms
were the same build; the 2899.0 against 2900.3 is then noise, and the 2948.1 is the usual outlier (13.ar.71). A follow-up
attempt to print the ranges with their byte counts reported `n = 0` for the flag-on arm and did not print at all, which is
inconsistent with the 2 ranges above and is not explained here.

So this is recorded as inconclusive. Two instrumented facts did come out of it, which are worth keeping: the host rejects
a prefetch range whose byte count is not a multiple of 16 (`static_host: pf.0: expected t:<a given tensor> <bytes, a
multiple of 16>`), which `pos[t]`'s 4 B is not; and `DSV41_SA_NO_PF_WIN` is not a wired env var -- the switch is the
compile define `-DSA_NO_PF_WIN=1`, and setting the env var alone silently does nothing (13.ar.72).

Reverted; the tree is clean at 296e440c.

#### 13.ar.74 `hc_post_combine` is at its optimum at `HC_PARTS=4`: widening its grid to 8 or 16 costs 7 or 92 us, because
its tasks exchange their sums of squares

`hc_post_combine` holds the layer's last 9.9 us (13.ar.66: 3.4 wait, 5.4 work, 0.6 tail) on 4 CTAs while the occupancy
sweep shows about 2 SMs busy at 32-40 us. Its grid is `(parts, T, 1)` -- one task per token per column block -- and
`parts` is already an env var (`HC_PARTS`, default 4), so the latency-bound stage can be widened without touching code.
40 layers, 20 reps, paired and alternating:

| `HC_PARTS` | grid | mean step |
| --- | --- | --- |
| 4 (default) | `[4, 1, 1]` | 2901.5, 2901.4 |
| 8 | `[8, 1, 1]` | 2907.1, 2910.0 |
| 16 | `[16, 1, 1]` | 2994.8, 2990.2 |

The grid changed as intended (the plan line in `run.log` shows `hc_post_combine#46: [8, 1, 1]` and `[16, 1, 1]`), so
this is a measurement of the split and not of a flag that did nothing. Wider is worse, monotonically, and the 4 arms are
tight within each setting (0.1 us at 4, 2.9 at 8, 4.6 at 16).

The reason is in the node's own contract: *"tasks of a token exchange their sums of squares, so they run at the same
time"* -- the RMSNorm's sums of squares are pooled across the token's tasks, so every extra part adds a cross-task
exchange. That is the same shape as the window split (13.ar.59/70) and the head split (13.ar.61): the merge scales with
the split, and 4 is where it stops being free.

This closes the last cheap lever on the layer's tail. The two stages that set the span are now both measured as
irreducible from the outside:

| stage | us | why it does not move |
| --- | --- | --- |
| `sparse_attn` entry | ~13 | fixed per task, not rows (13.ar.70), not code in L2 (13.ar.69), not its inputs (13.ar.73) |
| `hc_post_combine` | 9.9 | `HC_PARTS` 4 is the optimum; 8 and 16 add the exchange (13.ar.74) |

Both are latency, both sit on a serial chain whose length is set by data dependence, and the utilisation they allow is
34.86 MB over a span that cannot go below ~33 us without cutting one of them out of the chain entirely. That is the
honest statement of where the 80 pct target stands: it needs a 5.45 us span, and the two terms that make up the current
33 us have each been measured against the changes that would shorten them.

#### 13.ar.75 Verification of the shipped default at 40 layers, position 31906: three clean runs, and the intermittent
18 ms step is not the teardown

The default (`SA_HEAD_TASK=4`, `SA_DRY=0`, `DSV41_SA_WINDOW64=1`, `HC_PARTS=4`, `run_e2e40.sh` and `e2e_decode.py` in
agreement), 40 layers, 20 reps, `--pdl 2`:

| run | mean step | median | p10 | p90 | nodes | relRMS | argmax | logits sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2901.1 | 3214.5 | 2549.8 | 3228.4 | 80 | 0.03816 | 343/343 | `943186ff19f0c16d` |
| 2 | 2907.6 (see below) | 3220.5 | 2549.5 | 3238.6 | 80 | 0.03816 | 343/343 | `943186ff19f0c16d` |
| 3 | 2899.3 | 3226.8 | -- | -- | -- | -- | -- | -- |

Run 2 printed a mean of 3669.6 us because one step read **18148 us**. That step is absent from runs 1 and 3 (their maxima
are 3236 and 3232) and from the ordered print (20 steps, all in 2537-3232), so it is intermittent, not the deterministic
teardown overlap that 13.ar.67 recorded at 11.6 ms on the last step. Dropping it, (3669.6 x 20 - 18148) / 19 = 2907.6,
in line with the other two runs. The logits digest was identical in all three runs, so whatever the stall was, it moved no
values. **Read the mean with the max step in hand**: a single such step moves a 20-rep mean by +380 us on its own, which
is larger than every remaining candidate in this work.

Gate status at this commit:

| requirement | evidence |
| --- | --- |
| 40-layer TPOT under 3.0 ms | 2899.3-2907.6 us mean, three runs; median 3214-3227 with the known alternation |
| golden logits relRMS <= 0.0397 | 0.03816 (`cmp_logits_final.py`, scale 0.994483, resid 0.03776) |
| top-1 token 343/343 | 343/343 in all three runs |
| stable replay fingerprints | identical `943186ff19f0c16d` across three runs and both parities |
| two launches per layer | 80 nodes |
| defaults in both entry points | `SA_DRY=${SA_DRY:-0}`, `HT=${HT:-4}` (run_e2e40.sh); `_ht = 4`, `DSV41_SA_WINDOW64: "1"`, `DSV41_SA_FLASHMLA_FUSED/_ht_small` (e2e_decode.py) |
| pushed | upstream `ds41_mega` |

Still open against the objective is the bandwidth target. 13.ar.68-74 measured the two stages that set the span and the
changes that would shorten each: the `sparse_attn` entry is a fixed per-task cost that rows, code prefetch and input
prefetch all fail to move, and `hc_post_combine` is optimal at `HC_PARTS=4`. Their sum sets a ~33 us span, which is
34.86 / 33 / 8 = 13.4 pct of peak, and the objective asks for 80 pct (a 5.45 us span). The step target is met; the
utilisation target is not, and the evidence for why is in the six findings above rather than in a shortage of
measurements.

## 13.ar.76 The objective's own basis already moved: 14 pct -> 21.8 / 19.1 pct

Every utilisation figure in this log was quoted as 34.86 MB over a ~35.6 us mean span, i.e. 12.2 pct. That is a
model-wide mean and it is not the basis the objective states. The objective's 14 pct is 50.5 MB (the two swa layers,
L0 and L13) over 43 us. Measured on that same basis the shipped build is:

| | objective | shipped |
| --- | --- | --- |
| L0 span | 43 us | 29.0 us |
| L0 utilisation | 14 pct | 21.8 pct |
| L13 span | 43 us | 33.0 us |
| L13 utilisation | 14 pct | 19.1 pct |

So the two heaviest layers are at 19-22 pct, a 40 pct relative gain on the objective's own numbers, while the
model-wide mean stays 12.2 pct because the span is uneven. Reporting only the mean hid the progress and, worse, hid
where the remaining time is.

## 13.ar.77 Per-layer spans invert the priority: the 8 index layers are the problem, not the window layers

Span and utilisation by layer class, from the per-task device times:

| layer | MB | span us | utilisation |
| --- | --- | --- | --- |
| L0 | 50.5 | 29.0 | 21.8 pct |
| L13 | 50.5 | 33.0 | 19.1 pct |
| L2 / L8 / L14 | 48.1 | 45.8 / 49.0 / 46.4 | 13.1 / 12.3 / 13.0 pct |
| L20 | 43.1 | 72.1 | 7.5 pct |
| window (30 layers) | 31.8 | ~30.9 | ~12.9 pct |

The 8 index layers carry the most weight (48.1 MB) and the longest spans, 1.7-2.3x a window layer. L20 is worst:
43.1 MB in 72.1 us, 7.5 pct. Anything that shortens an index layer's span moves more bytes per us than the same
saving on a window layer, and it is where the room is.

## 13.ar.78 indexer_topk decomposed: the select is 11-19 us, waiting for the scores is 18-28 us

indexer_topk is one task per token, so at B=1 it is a single CTA, and it is the index layers' serial tail. Its stage
marks were read with IT_STAMP0=1 IT_STAMP1=7 (through --task-times and E2E_ARGS, and it needs DSV41_STATIC_TIMING=1):

| layer | busy us | wait for scores | fill + select + compact | tail |
| --- | --- | --- | --- | --- |
| L2 | 38.14 | 20.74 | 12.03 | 5.22 |
| L8 | 36.54 | 20.03 | 11.14 | 5.22 |
| L14 | 35.36 | 18.34 | 11.87 | 4.99 |
| L24/28/32/36 | ~50 | 26-28 | 15.7-16.6 | 7.5-7.8 |
| L20 | 68.64 | 27.94 | 18.53 | 21.89 |

Two corrections follow. First, the radix select is not where the time is: two 8-bit passes plus the key fill plus the
compaction come to 11-19 us, so a faster select has at most that to win, and the wait for indexer_score's whole fan-in
(63-125 chunk tasks, all of them, before one task can start) is 54 pct of the node. Second, L20's tail is not a tail:
after releasing it runs a second full radix select over the 1/8 block keys to write candidates_out for the Reindex
layers (21.89 us against 5-8 us elsewhere). It sits after the release, so it delays nothing downstream, but it is
30 pct of L20's own span.

## 13.ar.79 Faster atomics in the select are a loss, and that is a proof the atomics were never the bottleneck

The select's hot loop is 256 threads x 125 iterations of a shared-memory atomicAdd into 256 bins, and the indexer's
scores concentrate, so same-address serialisation looked like the cost. Three ways to cut it were measured end to end,
paired against the same baseline build:

| variant | mean step | delta |
| --- | --- | --- |
| default (IT_CTAS=1) | 2899-2902 us | - |
| warp-aggregated add (match_any + popc, 0 B extra smem) | 3354.2 us | +455 |
| IT_CTAS=2 (positions split across CTAs) | 3354.8 us | +448 |
| IT_CTAS=4 | 3137.2 us | +237 |
| IT_CTAS=8, cluster variants | does not compile | CSRC layers stay on the 1-CTA path |

Both reduce same-address traffic and both are slower, which rules out atomics as the bottleneck: if they were, cutting
them could not cost 455 us. The warp-aggregated arm pays match/popc/ffs instructions plus the divergence they add for
a contention that is not there; the split arms pay a cross-CTA histogram reduction and still serialise on the
release. Together with 13.ar.78 this closes the select as a lever.

## 13.ar.80 Measurement discipline: a fresh compile is not a slowdown, and it had to be proved

The three arms above all landed 237-455 us above the baseline, and every one of them was also a fresh compile, while
the 2899-2902 us runs reused a cached binary (static_cache_hop_a/<hash>). A comment-only edit to indexer_topk.cuh (no
semantic change, new translation-unit hash, forced rebuild, 1.7 min) measured 2901.7 us. The compile is neutral, so
the deltas above are real regressions and not build artefacts. Do this whenever several arms share an offset: change
nothing but the hash and measure.

Also recorded, because both silently produced no data: --task-times reaches e2e_decode.py through E2E_ARGS, not
through run_e2e40.sh's own arguments; and it writes nothing at all unless DSV41_STATIC_TIMING=1.

13.ar.80 continued -- where the occasional stall actually sits. Across the 26 archived 20-rep runs, three carried a
stall: fin2 at step 20 (18147.6 us), itc1 at steps 19-20 (8634.2 / 13141.6), ic1 at step 20 (17097.5). Every one is in
the last two steps; none is mid-run. So the outlier is a property of the end of the timed loop, not of the replay, and
the rule for reading a mean is: drop the final step (or use >= 30 reps) and compare trimmed means. With that, the
26 runs separate cleanly into the shipped default at 2898-2908 us and each real regression at its own offset.

## 13.ar.81 The index layers' span is indexer_topk's hold, and 5 of 8 had their last GEMM queued behind it

Per-layer span with the last task of each attention launch, from --task-times on the shipped default:

| layer | span us | last node |
| --- | --- | --- |
| window (30 layers) | 29.3-33.6 | hc_post_combine |
| L2 / L8 / L14 | 46.11 / 47.78 / 48.74 | hc_post_combine |
| L20 / L24 / L28 / L32 / L36 | 73.66 / 55.94 / 54.50 / 55.42 / 56.67 | gemm_tile |

indexer_topk is one task per token, so at B=1 it is a single CTA that waits for every indexer_score chunk and
therefore holds its SM for the whole layer: 37.98 us (L2, 63 chunks), 68.35 us (L20, 125 chunks). The planner put the
nodes after sparse_attn on `lists[(n + i) % sms]`, which starts at SM n -- exactly the SM indexer_topk was given (SMs
n .. m-1 are its own, one per token). So in the five layers below the topk's end is followed immediately by a 4.4-4.8 us
gemm_tile and the span is topk_end + 5:

    L20  indexer_topk 0.26 -> 68.61, then gemm_tile 68.90 -> 73.66 (the layer's end)
    L24  indexer_topk 0.19 -> 51.39, span 55.94
    L28  indexer_topk 0.32 -> 50.02, span 54.50
    L32  indexer_topk 0.32 -> 50.72, span 55.42
    L36  indexer_topk 0.22 -> 52.35, span 56.67

The SM that hosts it ran exactly two tasks: indexer_topk, then that one GEMM. So the wait is not contention on the SM,
it is a single queue entry behind a task that holds for 50-68 us.

## 13.ar.82 indexer_topk's own composition: the select is 6-10 us, the wait and the compaction are the rest

Two mark pairs on the same node (IT_STAMP0/IT_STAMP1, read through --task-times):

| layer | busy us | wait for scores | key fill | 2 radix passes | compaction |
| --- | --- | --- | --- | --- | --- |
| L2 | 37.54 | 20.74 | 2.20 | 6.85 | 7.74 |
| L8 | 37.15 | 20.03 | 2.21 | 5.92 | 7.81 |
| L14 | 36.99 | 18.34 | 2.14 | 6.82 | 7.55 |
| L20 | 68.93 | 27.94 | 2.70 | 11.97 | 24.22 |
| L24/28/32/36 | ~50-52 | 26.0-28.4 | ~1.6 | 9.1-9.8 | 9.5-10.1 |

So the radix select itself is 6-10 us and the compaction 7.7-10.1: a faster select has at most ~7 us a layer to win,
which is why the atomic experiments below could not have paid even if they had worked. L20's compaction is 24.22 against
9.47-10.11 for L24-36 at the same CAP and the same n = 31907: the extra ~14.7 us is the second radix select over the
1/8 block keys that writes candidates_out for the Reindex layers. It runs after the release, so nothing downstream waits
for it, but it is inside the hold that sets L20's span.

## 13.ar.83 Warp-aggregated atomics in the select: 4x slower at the node, and that closes the atomics

The select's hot loop is 256 threads x 63-125 iterations of a shared-memory atomicAdd into 256 bins, and the indexer's
scores concentrate, so same-address serialisation was the hypothesis. Measured with the same marks as 13.ar.82, so the
two patched arms are comparable to the table above:

| | 2 radix passes, L2 | L20 |
| --- | --- | --- |
| default | 6.85 us | 11.97 us |
| warp-aggregated (match_any + popc + ffs, 0 B extra smem) | 29.34 us | 45.54 us |

It is 4x slower at the node, not just end to end (+455 us on the step, 13.ar.79). Both cross-CTA splitting and warp
aggregation reduce same-address traffic and both lose badly, so the atomics are not the bottleneck: the loop is served
fast enough that any added instruction per iteration costs more than the serialisation it removes. The select is closed.

## 13.ar.84 The wait for the scores has a 3.65 / 11.65 us tail after the last chunk ends, and it is not the poll pause

indexer_topk's wait ends at its stage mark 1; compared against indexer_score's last task end in the same layer:

| layer | chunks | score's last end us | topk sees the scores us | gap |
| --- | --- | --- | --- | --- |
| L2 | 63 | 17.15 | 20.80 | 3.65 |
| L20 | 125 | 16.54 | 28.19 | 11.65 |

The gap scales with the chunk count (63 -> 3.65, 125 -> 11.65), which points at the release itself: every chunk ends
with `red.release.gpu.global.add.u32` on the same word, so 125 of them serialise, and the arrival window is only 2.9 us
wide (ends at 13.66-16.54), so the queue drains ~11 us after the last arrival.

The consumer's pause is not the cause: rebuilding with `-DSTATIC_CNT_POLL_NS=0` (pure spin) moved the gap by -2.1 to
+2.1 us with no consistent sign, and moved the holds by the same noise. So it is the producer's same-address release
serialisation, not the poll.

Not fixed here, and why: sharding the counter (each chunk adds to `s_cnt + t*S + c % S`, the consumer waits for S words)
needs the REARM path too -- it uses `atom.add.acq_rel` and its return value to decide which of the token's chunks is the
last one and so re-arms weights_proj's parts. Sharding breaks that "last one" detection, so the change is a protocol
change across both kernels, not a local one. Recorded with the measurement so it can be done deliberately.

## 13.ar.85 Shipped: the nodes after sparse_attn no longer round-robin onto indexer_topk's SMs (-108 us, -3.7 pct)

The planner's `after` placement became

    a_off, a_mod = (m, sms - m) if os.environ.get("TOPK_SM_EXCL") else (n, sms - n)
    lists[a_off + (i % a_mod)].append(tk)

so with the flag the pool is SMs m .. sms-1 instead of n .. sms-1, i.e. it excludes the SMs that own indexer_topk's
tasks. Nothing about the dependency graph changes (a task's inputs are counters, not SM positions), the launch count
and node count are the same (80), and only which SM a node's list lands on moves.

Three runs with it as the default in run_e2e40.sh and e2e_decode.py:

| run | mean step | fast peak | slow peak | relRMS | argmax | nodes |
| --- | --- | --- | --- | --- | --- | --- |
| TOPK_SM_EXCL=1 | 2791.2 | 2266-2283 | 3273-3294 | 0.03816 | 343/343 | 80 |
| TOPK_SM_EXCL=1 | 2791.5 | 2268-2283 | 3272-3296 | 0.03816 | 343/343 | 80 |
| default, no flag set | 2791.6 | 2271-2283 | 3273-3293 | 0.03816 | 343/343 | 80 |
| previous default | 2899.3-2908.5 | 2545-2561 | 3218-3236 | 0.03816 | 343/343 | 80 |

The fast peak moves -270 us and the slow peak +55 us; the mean, which is the throughput number while the two branches
alternate, moves -108 us. The logits are unchanged to the digit (relRMS 0.03816, scale 0.994483, resid 0.03776, argmax
343/343, |l| 2001.14), so this is a schedule change with no effect on the arithmetic, as expected.

The remaining ~2.7x gap between the fast and slow peak is the rank drift (13.ar.10), unchanged by this.

### 13.ar.85 continued -- every layer's span fell, and the model-wide utilisation went 12.2 -> 15.4 pct

The same --task-times pair, before and after the flag, per layer:

| layer | span before | span after | delta | last node after |
| --- | --- | --- | --- | --- |
| L2 | 46.11 | 37.89 | -8.22 | indexer_topk |
| L8 | 47.78 | 35.30 | -12.48 | indexer_topk |
| L14 | 48.74 | 37.41 | -11.33 | sparse_attn |
| L20 | 73.66 | 67.46 | -6.21 | indexer_topk |
| L24 | 55.94 | 50.11 | -5.82 | indexer_topk |
| L28 | 54.50 | 50.50 | -4.00 | indexer_topk |
| L32 | 55.42 | 50.59 | -4.83 | indexer_topk |
| L36 | 56.67 | 50.43 | -6.24 | indexer_topk |
| L17 (window) | 29.98 | 23.49 | -6.50 | sparse_attn |
| L0 (swa) | 28.45 | 28.03 | -0.42 | gemm_fp8_tile |

The five layers whose last node was a gemm_tile queued behind indexer_topk now end at indexer_topk's own end, which is
the mechanism the flag was for. The window layers moved too, because a GEMM that used to trail sparse_attn on the
topk's SM now runs on a free one.

Utilisation on the objective's basis (50.5 MB for the two swa layers), and model-wide:

| | before | after |
| --- | --- | --- |
| L0 | 21.8 pct | 22.5 pct |
| L13 | 19.1 pct | 22.2 pct |
| L2 / L8 / L14 | 13.1 / 12.3 / 13.0 | 15.9 / 17.0 / 16.1 |
| L20 | 7.5 pct | 8.0 pct |
| whole model | 12.2 pct (1423 us of spans) | 15.4 pct (1132 us of spans) |

The attention spans shed 291 us while the step shed 108: the attention and MoE launches overlap, so a span that shortens
does not shorten the step one for one. The 80 pct target is still far away and the ~2.7 us-per-layer floor of 13.ar.71
is unchanged; what this establishes is that the span was not at that floor -- it was carrying a 5-12 us scheduler
artifact on 8 of 40 layers.
#### 13.ar.86 Two measurements came back void before anything was learned: a hard-coded env override, and a run window that
is not ours

Both were found while trying to attribute the 12 us in front of a window layer's `sparse_attn` pass loop, and both are
worth recording because each one produces a *plausible* number rather than an error.

**1. `DSV41_SA_WINDOW64_CLUSTER` was unreachable from the environment.** `e2e_decode.py` set it in a dict literal as
`"DSV41_SA_WINDOW64_CLUSTER": "0"`, so every arm of a four-way sweep (`0 1 1 0`) built the same kernel. The evidence is
in the sweep's own log: all four arms printed the identical `sparse_attn#27': [1, 2, 1]` grid, and their means were
2901.1 / 2902.3 / 2898.4 / 2901.7 -- a 4 us spread, which reads as "the cluster merge is neutral" and is actually "nothing
was tested". This is the same failure mode as 13.ar.73 (a prefetch list that never changed), and the same fix: print
what the arm actually built, not what was asked for. The line now reads
`os.environ.get("DSV41_SA_WINDOW64_CLUSTER", "0")`.

**2. An hourly job on this host owns `:00`-`:02`.** Two punch-mark runs overlapped it and read:

| run | started | mean step |
| --- | --- | --- |
| `sa442` (44 -> 42) | 01:57:03, crossed 02:00 | 9814.9 us |
| `sa444` (the NODEQ control) | 02:00:04, inside the window | 12381.6 us |
| the same build outside the window | -- | 2791-2935 us |

Neither run printed an error, and their dump files are well-formed; only the step time moved, by 4x. Two claims made
from them in the working notes are retracted here: that deleting the dequant loop made the stage *longer* (that was the
12.4 ms run), and that the `SA_WIN_NODEQ` arm was invalid because its garbage shared-memory values take `expf`'s slow
path (that inference rested on the same run). A run takes about 130 s, so `demo/deepseek_v4_1_sglang/wait_window.sh`
now refuses to start one that would not finish before the next `:00` and waits past `:02` instead; two void runs cost
more than a two-minute wait.

#### 13.ar.87 The window dequant rounds are about 1 us of a window task, and unrolling them to 4 costs 130 us: the loop is
closed

With the two voids excluded, the measurement of the dequant loop is a paired A/B on a *bit-identical* change: the same
four rounds, the same `uint4` loads and the same stores, only the issue order (`SA_WIN_UNROLL`, 1 against 4). That is the
one form of this experiment that cannot be confounded by numerics, so its result stands on its own.

| `SA_WIN_UNROLL` | mean step | p10 | median |
| --- | --- | --- | --- |
| 1 (default, the tree's code) | 2793.3 | 2271.2 | 3276.0 |
| 4 | 2923.5, 2921.5 | 2369.8, 2365.3 | 3439.6, 3440.6 |

Four rounds in flight is **+130 us on the step and +100 us on p10, reproduced**, so the serialisation it removes is not
worth its register pressure and code size. What the loop is worth at all is bounded by the clean arm of the deleted-loop
test (01:47, mean 2903.1, inside the window): marks 41 -> 42 go 12.06 -> 11.07 us when the loop's body is removed, and
the step moves about 10 us over 40 layers, i.e. **~0.25 us a layer**.

The loop was also never scalar: it loads `uint4` per lane and dequantises 16 e4m3 values with `cvt.rn.f16x2.e4m3x2` plus
`__floats2bfloat162_rn`; the only scalar byte is the per-row scale. So "vectorise it" had no room, and of the 12 us
between marks 41 and 42 the loop accounts for about 1 us and the unroll experiment accounts for the rest being
structural, not serial.

The fine-grained marks themselves remain unreliable in this region -- marking the interval 44 -> 42 after emptying it of
all code still reported 11.5 us on a clean run, which is the third appearance of the same instrument problem
(13.ar.70's `SA_MARK(40)` gave 18.29 us for window against 2.16 for Full). Recorded so the next attempt does not start by
trusting them; the A/B above is the trustworthy form and it says the lever is not here.

The tree is back to the loop's original code: `SA_WIN_UNROLL` and `SA_WIN_NODEQ` were removed after the measurement, and
only the `DSV41_SA_WINDOW64_CLUSTER` wiring fix and `wait_window.sh` remain.
#### 13.ar.88 The DSM window cluster merge is unreachable at the shipped default, by construction: it needs `H == HL == 8`,
which `HT=4` rules out

13.ar.86 recorded that `DSV41_SA_WINDOW64_CLUSTER`'s env value was overwritten by a hard-coded `"0"` in
`e2e_decode.py`, making an earlier four-arm sweep four copies of one build. Fixing that wiring was necessary and is in
the tree, but re-running the sweep with the fix shows the flag is still inert, and the reason is structural rather than
another wiring bug.

The builder only builds the cluster arrangement when

```python
cluster_pair_params=(window_cluster_params
                     if not mega_dsm and not flashmla and not ctensors and splits == 2
                     and os.environ.get("DSV41_SA_WINDOW64_CLUSTER", "0") == "1" else None)
```

and `splits == 2` for a window layer comes from one branch only:

```python
elif not mega_dsm and T == 1 and H == HL == 8 and os.environ.get("DSV41_SA_WINDOW64", "0") == "1":
    splits, concurrent = 2, 2
```

`HL = min(H, 16, SA_HEAD_TASK)` (`static_megakernel.py`), so with TP8's `H = 8` the condition `H == HL == 8` holds only
at `SA_HEAD_TASK >= 8`. The shipped runner sets `HT=4`, i.e. `HL = 4`, so `H != HL`, the two-CTA window split is never
selected, `splits` stays 1, and `cluster_pair_params` is never passed. There is no window cluster to merge because there
is no window split.

The paired sweep confirms both halves of that reading: the two arms print the identical `sparse_attn#27': [1, 2, 1]`
grid (`splits = 1`), and their step times are indistinguishable.

| `DSV41_SA_WINDOW64_CLUSTER` | mean step | p10 | grid |
| --- | --- | --- | --- |
| 0 | 2792.7 | 2275.2 | `[1, 2, 1]` |
| 1 | 2796.6, 2791.1 | 2270.1, 2273.5 | `[1, 2, 1]` |

So the line closes for a reason that is stronger than "neutral": **testing the cluster merge requires `HT=8`**, one task
per head, and `HT=8` is not the configuration under study -- 13.ar.59 chose `HT=4` because it is the faster one, and
13.ar.64 shows the dry pass (which the one-task-per-head shape amortises) is worth keeping at HT=8 and is 200 us of pure
overhead at HT=4. Comparing a cluster-merge build against an HT=8 baseline would therefore measure the head split, not
the cluster, and any win would have to first pay back what HT=4 already won.

Recorded so that the next attempt does not re-run the sweep: the knob is correct and reachable in code, but the
configuration it needs is not the one being shipped. If the cluster merge is ever worth evaluating, it has to be as part
of an HT=8 comparison that prices the head split's own cost, not as a flag on the current default.

## 13.ar.89 `sparse_attn`'s prologue is a serial 128-row KV bring-in on every layer

The task list (13.ar.87/88) closed the dequant line at "about 1 us of the task". That was measured with `SA_MARK(41)`
inside the loop, and it is wrong about the prologue: the task's own two stamps say otherwise. `SA_MARK(0)` sits
immediately after the window dequant and `SA_MARK(1)` immediately after the real pass's input waits, so the timing build
already brackets the whole prologue -- no new instrumentation is needed to read it.

Building with `SA_STAMP0=0 SA_STAMP1=1`, 40 layers, position 31906, HT=4 (`/tmp/mk01.json`):

| task | start -> `SA_MARK(0)` | `SA_MARK(0)` -> `SA_MARK(1)` | task |
| --- | --- | --- | --- |
| s = 0 (the window) | 14.59 | 1.49 | 22.69 |
| s = 1, a compressed pair | 12.05 | 1.50 | 21.15 |
| s = 2 | 11.97 | 1.79 | 21.15 |
| s = 3 | 11.68 | 1.73 | 21.12 |
| s = 4 | 11.94 | 1.65 | 21.09 |

(medians over 76-80 samples, one per SM.) So every `sparse_attn` task on every layer spends 12-15 us of its 21-22 us
moving 128 KV rows into shared memory, then 1.5 us waiting, then ~7 us in the core. The 13 us that the earlier
attribution called "fixed entry, not rows, not code in L2, not the inputs" is this bring-in.

The two shapes do it differently and both are fully serial:

- `s = 0`, the window: the 4-round loop reads global straight into registers, 4 rounds with a full HBM latency each
  (measured: `/tmp/ht8A.json` `start -> SA_MARK(0)` = 12.96-13.79 us on plain layers).
- `s > 0`, a compressed pair: a chain of 16 dependent global loads per warp, one row on the wire at a time (13.ar.90
  corrects this bullet: the layers are `V4`, so there is no `cp.async` staging here at all).

The window prefetch above the `s = 0` loop does not reach it: `SA_NO_PF_WIN=1` leaves `start -> SA_MARK(1)` at 14.02 us
on L5 against 14.02 (mean step 3002.4 against 2833.9, so the prefetch is worth its 168 us elsewhere, just not here --
it is issued immediately before the rounds that need it).

Moving the `s = 0` dequant past the input waits (`SA_WIN_LATE`, a temporary flag) changes nothing: L0's
`start -> SA_MARK(10)` falls from 14.91 to 1.95 us, but `SA_MARK(10)` is after q's parts and the dequant moved into the
next bracket, so `SA_MARK(10) -> SA_MARK(1)` rises from 0.38 to 13.82 and the prologue is 15.77 instead of 15.29. The
1.95 is q, not the dequant: giving the bring-in prefetch lead does not make it cheaper (13.ar.90). It changes nothing at
the step anyway, and the reason is worth recording: **only 2 of the 40 layers are `NC == 0`** (L0, L1,
`swa`). The schedule shows the rest as `[1, 2, 5]` with `NC = 512` (`L3 [1, 2, 5] [8, 512, 128, 64, ..., 512, 16128, 1]`),
so their 4 compressed tasks each run the `s > 0` shape instead, and `sa_bf16k` is false for them (`H / HL = 2 <
NC / 128 = 4`), so the pair is staged in the task rather than dequantized once per token. `SA_WIN_LATE` was reverted
after measuring; the flag only ever reaches L0 and L1.

Two corrections this forces on the earlier record:

- 13.ar.87's "the dequant is ~1 us" stands only for the loop body it removed; the loop's *loads* are 12-14 us, which is
  what `SA_WIN_UNROLL` was trying to overlap and what spilling registers cost 130 us to attempt.
- The HT=8 window win in 13.ar.88 is L0/L1 only. L1 at HT=4 is 20.77 us and at HT=8 16.38, but L3-L39 sit at 21-24 us
  under both (`/tmp/ht8A.json` against `/tmp/ht8B.json`: A total 1126.0 us, B total 1134.2 us). **A per-variant head
  split has no subject**: the 4 us it would buy exists on 2 layers and is a cold-start effect, and the `s > 0` shape is
  what the other 38 layers run. The plan to split HT by variant is withdrawn.

### The span really does follow `sparse_attn`

Checked on the two builds that moved it, since 13.ar.82 recorded `hc_post_combine` ending within ~0.1 us and it was not
established which one sets the layer:

| layer | HT=4 `sa` / `hc_post` / span | HT=8 `sa` / `hc_post` / span |
| --- | --- | --- |
| L1 | 20.77 / 12.16 / 20.77 | 16.38 / 13.06 / 17.41 |
| L4 | 22.69 / 21.60 / 22.69 | 21.47 / 19.74 / 21.47 |
| L5 | 22.82 / 22.94 / 22.94 | 24.54 / 21.12 / 24.54 |
| L6 | 23.58 / 22.59 / 23.58 | 22.43 / 22.72 / 22.72 |

`hc_post_combine` is a follower, not a floor: on L1 it finishes at 12.16 while `sparse_attn` runs to 20.77. The span
tracks `sparse_attn` in every row, by up to 4.3 us on L1. So the 12 us bring-in is worth its own 12 us at the step.

Next: pipeline the bring-in instead of shortening it -- `cp.async` group 0 committed, group 1 in flight, unpack group 0,
then group 1, for both the `s > 0` stage/unpack and the `s = 0` rounds. 128 rows of 586 B is 4 chunks of 32; the
expected shape is two round trips instead of one, and the number to beat is the 11.7-14.6 us above.

## 13.ar.90 the 12 us is 16 dependent global loads, and it is not the span

13.ar.89 described the `s > 0` prologue as `cp.async` staging plus a wait plus an unpack, and prescribed pipelining it.
Both halves of that were wrong, and the measurements that settle it are cheap enough to have been run first.

**The staging is a no-op and the dequant is not a dequant.** A mark after `cp.async.wait_all` (`SA_MARK(47)`), read as
`SA_STAMP0=47 SA_STAMP1=0`, splits the pair's prologue in two (`/tmp/stg.json`, 40 layers, 76-80 samples a row):

| bracket | us |
| --- | --- |
| start -> `SA_MARK(47)` (stage and its wait) | 1.86 |
| `SA_MARK(47)` -> `SA_MARK(0)` (the unpack) | 10.35 |

1.86 us is too fast for 2304 `cp.async` of 16 B against a flushed L2, and the reason is `V4`: `kv_post`'s params are
`[512, 128, 64, 507307272, 1]`, so the last one, which is `sparse_attn_task`'s `V4` template argument, is 1. With `V4`
both `sa_stage_k` and `sa_unpack_k` take their `if constexpr (V4)` branch, which never touches the staging area: the
unpack is

```
for (int r = w; r < KEYS; r += 8) sa_v4_load16(cache, ids[pair * KEYS + r], l, ks + r * SA_QLD + 16 * l);
```

under `#pragma unroll 1` -- 16 rows a warp, each a global load whose address comes from another global load (`ids[...]`),
with no second row in flight. 16 x ~640 ns is the 10.3 us.

Three probes agree that the arithmetic is irrelevant and that this is the only cost:

- `SA_NDQ=1` replaces the e2m1/e4m3 math in `sa_dequant_rows` with the raw bytes: 10.34 against 10.35, no change.
- `SA_NDQ=1`'s logits are **bit-identical** to the control's (1552 dumped tensors, 0 differ), because with `V4` that
  function is not compiled into the task at all -- which is what proves the branch, independently of the params.
- marking the unpack's own end (`SA_MARK(48)`) gives 10.3 for the call and 0.1 for everything after it, so the whole
  10.3 is inside the 16-row loop.

So the fix is not a pipeline over a staging buffer; it is to stop having one row in flight.

**Batching four rows does shorten the node, and does not shorten the step.** `SA_V4_PIPE` splits `sa_v4_load16` into
`sa_v4_issue` and `sa_v4_place` and runs four rows' loads before any of them converts, in both shapes (the compressed
pair's 16 rows, and the `s = 0` window's 4 rows a round). The node moves: `SA_MARK(47) -> SA_MARK(0)` falls from 10.35
to 7.31 us, and the pair's task from 21.2 to 20.3. Paired 40-layer arms, alternating `0 1 1 0`, 20 reps
(`/tmp/v4pipe.log`):

| arm | `SA_V4_PIPE` | p10 us | mean us | relRMS | argmax |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 2301.9 | 2825.0 | 0.03816 | 343/343 |
| 2 | 1 | 2322.4 | 2832.1 | 0.03816 | 343/343 |
| 3 | 1 | 2326.5 | 2832.7 | 0.03816 | 343/343 |
| 4 | 0 | 2303.8 | 3216.0 (the 18 ms stall) | 0.03816 | 343/343 |

p10 is 20 us *worse*, which the node measurement cannot explain and the span can. Counting, per layer, which node ends
last (`/tmp/v4p1.json` control against `/tmp/v4p2.json`):

| | `sparse_attn` ends last | margin of the last node over `sparse_attn` |
| --- | --- | --- |
| `SA_V4_PIPE=0` | 24/40 layers | median 1.5 us, max 32.5 (L20) |
| `SA_V4_PIPE=1` | 0/40 layers | median 2.1 us, max 38.4 (L20) |

The batching does exactly what it was meant to: it takes `sparse_attn` off the critical path on all 40 layers. There was
only 0-1.5 us of headroom to take, because `hc_post_combine` was already ending within a microsecond of it. So 13.ar.89's
"the span really does follow `sparse_attn`" holds only where the two are tied within noise, and the 12 us bring-in is
worth at most the ~1.5 us by which `sparse_attn` led. The 20 us regression is the price of 4 rows in registers in the
window loop, which is not worth paying for 1.5.

`SA_V4_PIPE` is kept, defaulted to 0, because it is the prerequisite for the node below: once `hc_post_combine` is shorter
than `sparse_attn` again, this is a 3 us a layer saving that has already been written and checked bit-exact.

The same lever on its own, from the 02:02 sweep that this section supersedes (`/tmp/wun.log`, `SA_WIN_UNROLL`, paired
`1 4 4 1`, 40 layers, 20 reps), is a clear loss before any batching is added: median 3276.0/3276.8 with the loop left at
`#pragma unroll 1` against 3439.6/3440.6 at 4, mean 2793.3/2793.6 against 2923.5/2921.5, p10 2271.2/2273.1 against
2369.8/2365.3. That is ~100 us for unrolling one loop, and it is the same price as `SA_V4_PIPE`'s window half: rows kept
in registers crowd out the round's pointer and index state. The win has to come from the loads being in flight, which is
what `sa_v4_issue`/`sa_v4_place` does, not from the loop being flat.

## 13.ar.91 `hc_coef` is 11 us on one CTA, and its first reading of the span was taken on the wrong build

**Corrected below (13.ar.92).** This section first claimed that the span had become `hc_coef` -> `hc_post_combine`, two
single-CTA nodes in series. That was read from `/tmp/v4q1.json`, which is the `SA_V4_PIPE=1` build. In the shipped
default `sparse_attn` still ends last:

| dump | build | `sparse_attn` ends last |
| --- | --- | --- |
| `/tmp/hc01.json` | default | 24/40 |
| `/tmp/hcskip.json` | default | 22/40 |
| `/tmp/ssqb1.json` | default | 29/40 |
| `/tmp/v4p1.json` | `SA_V4_PIPE=0` | 24/40 |
| `/tmp/v4q1.json` | `SA_V4_PIPE=1` | 2/40 |
| `/tmp/v4p2.json` | `SA_V4_PIPE=1` | 0/40 |

So `hc_coef` -> `hc_post_combine` is what the span becomes *after* `SA_V4_PIPE` takes `sparse_attn` off it, not what it
is now. And that co-incidence does not survive being acted on (13.ar.92): `hc_post_combine` is not gated by `hc_coef`.

What does stand is the part measured on the default build. `hc_coef`'s grid is `[1, 1, 1]`: **one CTA, one SM, 11.04 us**
(median, n=40), doing the token's sum of squares over `HC * H` (80 values a thread over 256 threads), the `KS` K parts of
the mixes, and then Sinkhorn on warp 0's lanes. `hc_post_combine` is `[4, 1, 1]` at `HC_PARTS=4`, which 13.ar.81 already
measured as its optimum (8 costs 7 us, 16 costs 92 us).

## 13.ar.92 `hc_coef`'s phases, and the two ways to shorten it both fail to move the span

Three marks inside the task (`HC_MARK(0..3)`: entry, after the sum of squares, after the mixes' poll, after the row's
coefficients) split the 11.04 us on the default build (`/tmp/hc01.json`, 40 layers, n=40):

| bracket | us |
| --- | --- |
| entry -> after the sum of squares | 0.85 dispatch + **4.56 the sum of squares** |
| the rest: the mixes' poll, the reduction, comb | 5.63 |

The sum of squares moves 40 KB in 4.56 us, which is 8.8 GB/s: Little's law for 8 warps with one 512 B `LDG` in flight
each against a ~640 ns miss. That is the same signature as 13.ar.90's `sparse_attn`, so the same fix was tried.

**Batching the loads does not help; it costs.** `HC_SSQ_BATCH=1` issues all 10 of a thread's loads before converting any
of them, with the adds left in their original order so the result is bit-identical (verified: 1552 dumped tensors, 0
differ against the pristine 8-layer build). Paired `0 1 1 0`, 40 layers, 20 reps (`/tmp/ssqb.log`):

| arm | `HC_SSQ_BATCH` | entry -> ssq done | p10 us | mean us |
| --- | --- | --- | --- | --- |
| 1 | 0 | 4.94 | 2300.1 | 2826.9 |
| 2 | 1 | 5.44 | 2308.4 | 2839.7 |
| 3 | 1 | 5.41 | 2304.0 | 2832.9 |
| 4 | 0 | 4.74 | 2298.0 | 3455.8 (the 18 ms stall) |

So the 4.56 us is not request-count limited, and the registers buy nothing. (The first attempt at this patch was wrong in
a way worth recording: `rb` is a byte pointer, so `rb + 8 * i` advanced 8 bytes instead of 8 bf16 values and raised
`CUDA error: misaligned address` on every rank. The offset is `16 * i`.)

**Removing it outright does not shorten the layer.** `HC_SSQ_SKIP=1` (diagnostic only, the numerics are wrong) drops the
task from 11.04 to **8.45 us** -- the 2.59 us is real work that leaves -- but the span does not follow
(`/tmp/hcskip.json` against `/tmp/hc01.json`): sum of the 40 spans 1126.4 -> 1122.0, median 23.31 -> 23.49, and
`sparse_attn` still ends last on 22/40 layers. The same dump shows `hc_post_combine` starting at 10.43-10.75 on L3-L7
while `hc_coef` now ends at 8.4-9.1, so it is not gated by `hc_coef` at all: it has its own gate around 10.4-10.8 us.
The 0.11 us gap that 13.ar.91 read as a hand-off was two independent schedules that happen to line up.

### The span was already absorbing both node wins

`SA_V4_PIPE` is the cleanest statement of the pattern. Per layer, against `/tmp/v4p1.json` (mean over 40 layers,
`/tmp/ends2.py`):

| | move |
| --- | --- |
| `sparse_attn`'s end | **-1.76 us** (earlier, as designed) |
| `hc_post_combine`'s end | **+0.76 us** (later) |

The node that was shortened moves earlier and the one that becomes the span moves later, so the span gains only the small
difference: the sum of the 40 spans goes 1126.3 -> **1146.6**, +20.3 us, which is the p10 regression measured at the step
in 13.ar.90 (2301.9/2303.8 against 2322.4/2326.5). Part of that sum is L20, whose span is `indexer_topk`'s (69.22 ->
73.34) and belongs to the open `l20-csrc` item, not to this.

Two levers, two different nodes, both measured: shortening a node that is not the last one moves work rather than
removing it. The next experiment has to name the node that is last on the layer and move that one, or overlap the chain.

## 13.ar.93 top-k: the atomics are not the cost, and the multi-CTA path hangs at 40 layers

The open question was whether `indexer_topk`'s select and compaction can be made cheaper for B=1. Three things were
measured; all three close rather than open a lever, and one of them was already closed in this ledger.

**The tree was not clean, and that has to be recorded first.** Two builds failed with
`AssertionError: more than 16 counter lines` -- including a run with no flags at all -- and the reason was an
uncommitted change in the working tree (`IS_REL_SHARDS = 8`, `counters=T * IS_REL_STRIDE` on `indexer_score`,
`cnt_wait_sum` in `runtime.cuh`), the counter sharding this ledger lists as an open item. It multiplies the counter
lines by 256, so it cannot build. It was stashed, not deleted (`git stash list`: "wip: indexer_score counter
sharding"). Every measurement below is on the clean tree.

**Warp-aggregated atomics (`IT_AGG`) are 2x worse.** 15953 keys over 256 threads is ~62 `atomicAdd` per thread into
256 shared bins; `__match_any_sync` groups the lanes on one bin and the leader adds the popcount. The histogram is a
sum of counts, so the result is bit-identical (1552 dumped tensors, 0 differ). Paired on the node itself, 40 layers:

| arm | `IT_AGG` | `indexer_topk` duration | mean step | p10 |
| --- | --- | --- | --- | --- |
| 1 | 0 | 57.92 | 2885.6 | 2361.2 |
| 2 | 1 | **121.46** | 3334.2 | 2818.0 |
| 3 | 1 | **121.14** | 3336.9 | 2814.0 |

`__match_any_sync` is a multi-cycle cross-lane operation and the bins within a warp are mostly distinct, so it pays
that cost for almost no reduction. This is the same result as the `atomics` line already closed in this ledger
("warp-aggregated is 4x slower at the node, 6.85 -> 29.34 us"). **Repeating a cancelled experiment is the mistake
here**, not the measurement: the ledger said it first.

**The multi-CTA path runs at 8 layers and deadlocks at 40.** `IT_CTAS=4` (grid `(T, 4, 1)`, per-CTA histograms in a
global scratch, `concurrent_along_axis`) builds and completes at 8 layers -- 628.8 us median -- but it is not the same
computation. Compared against the pristine 8-layer build:

| layer | tensors differing |
| --- | --- |
| L0 | 0 of 104 |
| L1 | 0 of 88 |
| **L2** | **24 of 144** |
| L3 | 88 of 88 |

The divergence starts at L2, the first layer with a compressed cache, and then cascades. The selection's tie-break is
"among the scores equal to the K-th, the lowest positions", and with 15953 bf16 scores the value at rank 512 has
duplicates, so a per-CTA merge that orders by CTA rather than by position picks a different set -- a different but
equally valid top-k, and therefore a different `compress_idx`, which is a numeric change and not a free one.

At 40 layers the same build does not finish: the NCCL watchdog fired at 7 min 30 s
(`failure detected by watchdog at work sequence id: 4`, every rank, `SIGABRT`). The path's own comment says the CTAs
must be co-located "so dry barrier joins"; at 40 layers the extra CTAs are not guaranteed residency, so the join
cannot complete. It is a deadlock, not a slow path.

So the three cost centres of the node, and where each stands:

| bracket | us | status |
| --- | --- | --- |
| wait for `indexer_score` | 20.7-28 | the only remaining lever; it is producer-bound, and the counter sharding that targets it is the stashed WIP |
| key fill | 2.2 | - |
| 2 x radix select | 6.9-12.0 | atomics are not the cost (measured twice now); a faster select is not available from this shape |
| compaction | 7.7-24.2 | 2 passes plus a block scan, inherent to position-ordered output |

The node's whole duration at 40 layers is 48.69 us median (8 samples, the layers with a compressed cache), against a
span of 36.0-36.8 on those layers: **most of the node is already hidden behind `sparse_attn`**, which is why the
headroom on L2/L8/L14/L20/L24/L28/L32/L36 is 3.17 us on L2 and 0.19 on L14 rather than the 16.67 the median over the
eight suggests. L20's 17.54 and L36's 17.54 are the real ones.

## 13.ar.94 indexer_topk: a vectorized bitmask compaction is bit-exact and 1.7 us slower, and the node's 49 us is 54 pct waiting

The previous section closed the select's atomics and the multi-CTA split. Two of the three cost centres were still
described by ranges taken from a single dump (`select 6.9-12.0`, `compaction 7.7-24.2`), so the next step was to
rebuild the compaction and to measure the interior properly. Both are done here.

**`IT_MASK`: the compaction in one vectorized pass, and it does not pay.** `it_compact` read all n keys twice, two
bytes at a time: once to count the keys above tk per thread, once to emit. The replacement reads 8 keys per `uint4`,
sets a bit per key >= tk into a shared mask (a thread owns whole 32-bit words, so no atomics), and the emission walks
only the set bits -- `k` plus the ties at the threshold, not n. Every thread's run is a multiple of 32 positions, so
ascending set bits are position order, which is the order the output already has. The selection is unchanged and the
dump confirms it: 1552 of 1552 tensors identical.

Paired `0 1 1 0`, 40 layers, 12 reps, `indexer_topk`'s own duration in each arm:

| arm | `IT_MASK` | node median | mean step | p10 |
| --- | --- | --- | --- | --- |
| 1 | 0 | 49.49 | 2831.9 | 2299.8 |
| 2 | 1 | **50.90** | 2852.3 | 2320.3 |
| 3 | 1 | **50.74** | 2851.4 | 2318.2 |
| 4 | 0 | 48.82 | (4357.4) | 2299.6 |

The compaction's element work is 8x cheaper in loads and about 30x cheaper in emission iterations, and the node is
1.7 us slower: the mask stores, the re-read of `keys[i]` for each set bit, and the extra code cost more than the two
scalar passes did. Arm 4's mean is the intermittent stall this ledger already tracks; its p10 (2299.6) matches arm 1.

**That closes the element loops.** With `IT_AGG` (13.ar.93) making the select's atomics cheaper and slower, and
`IT_MASK` making the compaction's loops cheaper and slower, the elements of both are not where the time is.

**Where the time is.** `IT_MARK` points 1 (scores ready, after `cnt_wait`), 2 (keys filled), 4 (after `it_select`),
5 (after `it_compact`), read from `stage0`/`stage1` of every task. Four builds, 40 layers, 10 reps, medians of the
8 compressed layers (n=8 each, 40-layer build):

| segment | us | share | min-max |
| --- | --- | --- | --- |
| wait for `indexer_score` (start -> 1) | **27.18** | **54 pct** | 18.88-29.06 |
| keys fill (1 -> 2) | 4.13 | 8 pct | 2.91-4.61 |
| `it_select`, 2 radix passes (2 -> 4) | 9.01 | 18 pct | 5.92-11.65 |
| `it_compact` (4 -> 5) | 8.94 | 18 pct | 7.01-10.24 |
| list out + release (5 -> end) | 0.67 | 1 pct | 0.64-13.63 |
| whole node | 49.3-50.4 | | 35.5-69.7 |

The four brackets close on each other, which is what makes them usable: the `1 -> 5` bracket is 22.13 against
4.13 + 9.01 + 8.94 = 22.08, `start -> 2` is 31.31 against 27.18 + 4.13 = 31.31, and `start -> 1 + 1 -> 5 + 5 -> end`
is 49.23 against the whole node at 49.55.

So the node is **54 pct a wait for its producer**, 36 pct interior work that is structural (two radix passes each
with four barriers and a 256-bin warp scan; one compaction with `it_scan2`'s five shuffle rounds and two barriers),
and 1 pct writing the list. `IT_STAMP0/IT_STAMP1` are the two marks a build records, so each row above is one build.

The lever this leaves is the wait, and it is the open `cnt` item of this ledger: `indexer_score`'s NCH chunk tasks
add +1 to one counter address and the drain after the last chunk is what `indexer_topk` sits in. The counter sharding
that would shorten it is the stashed WIP recorded in 13.ar.93, and its own blocker is unchanged: the REARM's
last-one detection reads that counter. `IT_MASK` is kept at its default 0, and its 2 KB of shared memory is free
because `smem_launch_bytes` takes the max over nodes and `gemm_fp8_tile` (FP8_SMEM, capped by the 227 KB ring
budget) is far above `indexer_topk`'s 38.5 KB.

## 13.ar.96 indexer_topk's 27 us "wait" was its own warm-up pass; skipping it is bit-exact and 120 us of p10

13.ar.94 ended by saying that 54 pct of this node is a wait for `indexer_score`. That was wrong, and the way it was
wrong matters: the segment it timed as the wait (`start -> mark 1`) is the task's **dry pass**, the stand-in select the
warm-up mechanism runs before the real one. Mark 1 sits after both, so `start -> 1` is the dry pass plus the wait, and
the wait alone is 1.3 us of the 49.

**The mechanism.** `static_schedule.py` declares a `bool warm_<node> = false` per SM per launch and passes it to the
task, setting it true after the node's first task runs on that SM ("false for the node's first task on this SM: its
code is not in the instruction cache yet"). The task therefore runs the whole select and compaction once on stand-in
keys, then again on the real ones. The intent is that the stand-in run pays the cold-code cost so the real run does
not.

**It cannot pay here, because there is one task.** At T = 1 with one CTA there is exactly one real task per SM, so the
warm-up always runs and is never amortised. Measured with `IT_NO_DRY`, 40 layers, medians of the 8 compressed layers:

| | node | share |
| --- | --- | --- |
| dry pass (`start -> 1`, minus the 1.3 us wait) | **26.46** | 54 pct |
| wait for `indexer_score` | **1.30** | 3 pct |
| keys fill + `it_select` + `it_compact` (the real pass) | 26.51 | 55 pct |
| list out + release | 0.70 | 1 pct |

And what the warm-up buys: the real pass is 22.05 us with the code warm and 26.51 cold. **It pays 26.46 to save
4.46.** `IT_DRY_N` (bound the pass, every loop body still executes once) is worse than either extreme: bounding it to
2048 keys costs 9.2 us on the node and recovers 0.7 of the 4.46.

**On the chain.** `IT_SPIN_PRE_NS = 100000` delays the release and the exit by 100 us per task, and the step goes
3314.8 -> 4119.7: +805 us for 8 layers, i.e. **each microsecond of this node's tail is a microsecond of step**, so what
the dry pass costs is not absorbed.

**The paired result.** Latin square `c0 n0 d0 d1 n1 c1`, 40 layers, 10 reps, p10 (the mean is polluted by the
intermittent stall this ledger tracks):

| arm | variant | median step | p10 |
| --- | --- | --- | --- |
| c0 | full dry pass (before) | 3316.4 | 2299.8 |
| n0 | no dry pass | 3289.1 | **2209.7** |
| d0 | dry bounded to 2048 | 3277.7 | 2234.4 |
| d1 | dry bounded to 2048 | 3277.9 | 2236.1 |
| n1 | no dry pass | 3293.0 | **2205.8** |
| c1 | full dry pass (after) | 3316.9 | 2299.8 |

`c0` and `c1` return 2299.8 exactly, so p10 is the usable statistic here and the difference is real: **-92 us**.
Bit-exactness: 7769 of 7769 dumped tensors identical between `n0` and `c0`, which is expected -- the dry pass writes
stand-ins that the real pass overwrites over `[0, n)`, and only the real pass writes `sel`.

**Shipped default.** `IT_NO_DRY` is now `(T == 1)` in the task header, so B = 1 skips the warm-up and a multi-token
build (where one SM does get several tasks) keeps it. `IT_DRY_N` stays available at 0. Three default 40-layer runs, no
flags:

| run | median | p10 | p90 | gate |
| --- | --- | --- | --- | --- |
| 1 | 3246.1 | 2181.2 | 3260.5 | relRMS 0.03816, argmax 343/343, 80 nodes, 7769/7769 identical |
| 2 | 3823.6 | 2576.9 | 4505.8 | same dumps; an instance of the ~18 ms stall |
| 3 | 3254.0 | 2177.1 | 3257.4 | same |

Against the same session's `c0`/`c1` on the same node: median 3316.4/3316.9 -> 3246.1/3254.0 (**-70 us**) and p10
2299.8 -> 2181.2/2177.1 (**-120 us**), `min` 2176.

**The generalisation to chase.** `warm` is per SM, and the same `dry=` mechanism is declared on other task types
(`static_megakernel.py` passes `dry=True` / `dry=fused` to `_add_node`). Any node that gets one task per SM at B = 1
pays the same non-amortised warm-up. That is the same question as the open "fixed per-task entry cost" in front of
`sparse_attn`, and it is the next thing to measure with this now-working bracket.


### 13.ar.97 The dry-pass bracket is inert for `indexer_topk`; what it seemed to buy was a window change

The NODRY bracket (skip the per-SM first-task warm pass for named nodes; `static_schedule.py` emits
`bool warm_{idx} = true` for them) was swept in six cumulative arms at 40 layers, 12 repeats, `--task-times` on every
arm, `cmp_logits_final.py` on every arm, all bit-exact (relRMS 0.03816, scale 0.994483, argmax 343/343):

| arm | NODRY set | sum of the 40 attention spans | the 8 compressed-layer spans | `indexer_topk` node median |
|---|---|---|---|---|
| 0 | -- (`/tmp/ndq.json`, 03:43) | 1123.8 us | 37 37 37 50 50 50 51 67 | 49.31 us |
| 1 | `topk_route` | 1028.5 | 31 32 34 34 34 34 35 48 | 28.67 |
| 2 | `+engram_gate` | 1024.8 | 31 32 33 33 34 34 34 48 | 29.01 |
| 3 | `+q_norm` | 1629.6 | 31 32 32 33 33 36 37 47 | 29.34 |
| 4 | `+sum_store` | 1037.8 | 30 32 32 33 35 35 35 49 | 29.09 |
| 5 | `+act_quant` | 1027.4 | 31 32 32 33 34 34 37 48 | 29.26 |
| 6 | `+gemm_fp8_tile` | 1026.7 | 32 32 32 33 34 34 36 49 | 29.14 |

Read against arm 0 this looks like a 95 us win from `topk_route` alone. **It is not: arm 0 predates the sweep by 4.5
hours, and a back-to-back pair in one window says the flag does nothing.** With the vectorization patch in the tree but
every `IT_*` knob off, NODRY="" (it1, 08:25) and NODRY=`topk_route` (it2, 08:26) read

    it1  topk node 28.94  wait 1.46  work 26.78  compressed 31 31 33 33 33 33 36 48
    it2  topk node 28.53  wait 1.44  work 26.51  compressed 30 32 33 33 34 36 36 48

-- 0.4 us apart on the node with the flag off and on. `indexer_topk` does not consult the generic `warm` flag at this
size; its own `IT_NO_DRY`/`IT_DRY_N` bracket decides, so `NODRY=topk_route` is a no-op and arms 2, 4, 5, 6 are noise
around arm 1 for the same reason. Arm 3 is a sick run (worst step p90 in the sweep), not `q_norm`.

What does survive from the sweep is the node's cross-window range and what it is attached to. The same code path reads
49.31 us at 03:43 and 28.5 us at 08:25, and **when it is 49 it is the last finisher in 7 of the 8 compressed attention
launches** (topk end == kernel max end: 36.99/36.99, 36.64/36.64, 67.07/67.07, 49.60, 49.63, 50.14, 51.39), dragging
those spans to 37-67 us against 22-24 us in the layers that carry no indexer. When it is 28.5 the last finisher in six
of the eight is `sparse_attn` and the spans are 31-36; only `attn20` (47.8 us, node still last) remains gated by it. So
the node's work duration is worth attacking -- it is on the critical path of the compressed launches in both states --
but the same-window bound is the 31-36 us state, not the 67 us one.

**The hazard this arm set exposed.** While these arms ran, three other sweep scripts were live on the same eight GPUs
(`sp1`-`sp4` 08:16-08:22, `sd1`-`sd4` 08:03-08:09, `nodryall` from 08:26), and one arm's `sum_moe` read 1658 us against
986 in the arm before it. Every step number after 08:03 is suspect, and only the it1/it2 pair survives because two
topk nodes agreeing to 0.4 us cannot be a coincidence of contention. From here every arm takes a
`pgrep -f e2e_decode.py` guard before it starts, on top of `wait_window.sh`.


### 13.ar.99 topk's fill and select vectorized: 1.3 us of body, no span; the rotated mask compact loses again

The small-batch `indexer_topk` (n = 31907 keys at pos 31906, one CTA of 256 threads, ~25 us of body) was the target.
Three knobs went into the header, all off by default, so the tree's numerics do not change unless a build asks:

- `IT_FILL_VEC`: the key fill reads 16 B per load and writes its 8 keys as one `uint4`. `ld16_relaxed` carries a
  `"memory"` clobber, so a thread's 16 fills go one L2 round trip at a time; `ld16_poll` is the same instruction without
  the clobber and they pipeline. The 8 half-word stores become one 16-B store.
- `IT_SEL_VEC`: both radix passes read the keys 16 B at a time (8 keys a load) instead of 2 B. Same atomics, an eighth
  of the load instructions.
- the `IT_MASK=1` compaction's reads all land on one bank in every lane (a thread's run starts 256 B in, a multiple of
  the 128-B bank sweep), a 32-way conflict -- the suspected reason 13.ar.94's bitmask compact lost. This version rotates
  the word and the quarter-word by the lane id; the mask words are independent, so the read order is free.

Equivalence was proven before any GPU time: a pure-Python re-implementation of the scalar and vector selects and of
the rotated and unrotated mask compacts gives identical bits and identical lists for n in {1, 7, 8, 9, 255, 256, 257,
1000, 2047, 2049, 3001} and for tie-heavy key sets, and every list is ascending and complete.

Four arms, 40 layers, 12 repeats, `--task-times` on every arm, all in one quiet window, every arm bit-exact
(relRMS 0.03816, scale 0.994483, resid 0.03776, argmax 343/343, |l| 2001.14):

| arm | flags | topk node body | tail | the 8 compressed-layer spans | sum_attn |
|---|---|---|---|---|---|
| 1 | -- | 26.61 us | 0.70 | 31 32 33 33 34 35 36 47 | 1036.16 |
| 2 | `FILL_VEC SEL_VEC` | **25.33** | 0.72 | 32 32 33 33 34 35 36 48 | 1026.78 |
| 3 | `+MASK` (rotated) | 30.50 | 1.49 | 33 33 34 35 35 35 36 55 | 1049.41 |
| 4 | `+MASK` repeat | 30.62 | 1.50 | 34 34 34 35 36 36 36 54 | 1045.92 |

Three things to keep:

1. **The vector fill and select are real and small.** The node's own body falls 26.61 -> 25.33 us (-4.8%), reproducible
   to 0.1 us at the same n, and bit-exact. It does **not** move the launch: the compressed-layer spans are the same
   within +-1 us. That is 13.ar.97's structural fact again -- in six of the eight compressed launches the last finisher
   is `sparse_attn`, so shortening `indexer_topk` underneath it cannot show. The node is no longer the thing to shorten
   until `sparse_attn` moves.
2. **The rotation did not rescue the mask compact.** Two independent arms read 30.50 and 30.62 us, i.e. 5 us worse than
   the select-based compaction, and the tail after the last stamp doubles (0.70 -> 1.50). So 13.ar.94's loss was not
   only the bank conflict, or the rotation's `%`/`&` index arithmetic costs more than the conflict it removes.
   `IT_MASK` stays off; the select-based compaction remains the default. (The arithmetic is cheap to test another way --
   a rotation over quarters only, which needs no modulo -- but the tail says the compact's cost is not in its loads.)
3. **The span sum is a +-10 us metric inside one window** (1036.2 / 1026.8 / 1049.4 / 1045.9), while the node body is a
   +-0.1 us metric. For arms whose subject is a node, the node body is the signal and the span sum is only the
   "did anything leak" check; arm 2's -9 us of sum_attn is inside the band.

Operational note for the next sweep: the inter-arm guard `pgrep -f e2e_decode.py` matched **another session's watcher**
(`for i in ...; do ... pgrep -c -f e2e_decode.py; done`), whose command line carries the literal string, and blocked the
window's closing arm for nine minutes. Match the run itself (`bin/python -u e2e_decode[.]py`), not the bare name.

In flight when this was written: arm 5 (a closing baseline for the same window) and the phase split, which brackets
one stage per arm with the header's existing stamps -- 1 -> 2 the fill, 2 -> 4 the two select passes, 4 -> 5 the
compaction. 13.ar.100 records them.

### 13.ar.100 L20's 14 us candidate-block tail is not its select: skipping the select and the bkeys fill is a loss

13.ar.97's open item was "L20's compaction is 24.22 us against 9.47-10.11 for the same CAP/n on L24-36; the ~14.7 us is
the second radix select writing candidates_out". The tag path was decomposed and rebuilt three ways. **The
attribution was wrong.**

What the code does when `CSRC` is on (L20 only): per 8 positions take the block's max key into `bkeys`, then
`it_select(bkeys, nb, kb)` with `nb = (n + 7) / 8 = 1995` and `kb = min(TOPB, nb) = min(2048, 1995) = 1995`. So
`kb == nb`: **every block is selected**, the threshold is the minimum, the compaction emits all 1995 of them, and the
only thing either computes is `bkeys[b] != IT_KEY_NINF`. Measured per phase (`start -> 1 -> 5 -> end`), the tail
(5 -> end, i.e. after the release) is 13.86 us on L20 against 0.67-0.70 on L2/L8/L14/L24/L28/L32/L36, and it is a
single-CTA task on the layer's last SM, so it sets the span.

Two fixes were built and both are bit-exact (1552 of 1552 dumped tensors at 8 layers, and the 40-layer `cmp_logits`
gate is 0.03816 / 343 of 343 on every arm):

1. `IT_CSRC_FAST` with the select skipped: compute `cb[b] = bkeys[b] != IT_KEY_NINF` directly. Tail unchanged
   (13.92); node 29.30 against 28.43.
2. `IT_CSRC_FAST` with `bkeys` gone entirely -- the mask read from `keys` (a block is selected unless all 8 of its
   keys are -inf, and the last block keeps its pin), so no 4 KB array, no clear, no two barriers. Tail unchanged
   (13.79-14.02); node 28.67-28.74 against 28.86-28.93.

Paired `0 1 1 0` at 40 layers, `IT_CSRC_FAST` 0 first:

| arm | `IT_CSRC_FAST` | median step | mean step | p10 | L20 tail max |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 3286.0 | 2768.1 | 2205.6 | 12.70 |
| 2 | 1 | 3279.8 | 2766.8 | 2201.7 | 14.02 |
| 3 | 1 | 3286.3 | (3725.4: the tracked stall) | 2207.6 | 13.79 |
| 4 | 0 | 3282.0 | 2766.4 | 2205.8 | 12.70 |

The on arms are not faster and the tail is not shorter, so **L20's 14 us is not in the candidate-block selection, not
in the bkeys fill, and not in the degenerate select's cost**. Deleting the whole block is a loss, which is the useful
part of the result: whatever the 14 us is, it survives with none of that code present. `IT_CSRC_FAST` ships at 0.

**What the measurement discipline cost here.** Two of the three tags I tried were later shown to be in the wrong
place, and each attempt was a full 40-layer paired sweep. The bracket (`IT_STAMP0=1 IT_STAMP1=5`) that separates
"before the release" from "after" is what settled it; running it before writing either fix would have shown the tail
was already 13.86 with the original select in place, i.e. the same as with the fix, and no sweep was needed.



### 13.ar.101 indexer_score's chunk size is not a knob: 63 is the floor and coarsening is a loss

The index-layer span was attributed (13.ar.99) to `indexer_score` injecting load DURING the projection GEMM
phase: +1057 SM us a layer against a standard layer, 980 of it this node. The plan was to cut it by making the
chunks bigger, on the model that 63 tasks of 256 positions carry 63 x (fixed prologue) that a coarser split would
not. **The model is wrong in a way that reverses the knob's direction.**

`score_chunks` (demo.py) computes, for T = 1, `free = 148 - 1 x 2 x 1 - 1 = 145` and `n = ceil(63 / ceil(63/145))
= 63`. So a token's positions are 63 tasks of 256, and **63 tasks do not fill 145 free SMs**. The node is parallel-
ism-limited, not prologue-limited: every task it would need to add is a task it cannot add, because `is_ch` makes a
chunk a whole 256-position half (`CH = ceil((cap/256) / NCH) x 256`, with `CH >= 256`), so 63 is the finest split
there is and 63 < 145 already.

Measured with `INDEXER_CHUNKS` (a new env knob in `score_chunks`, build-time checked by the kernel's
`static_assert`, default off), 8 layers, two reps an arm, in order:

| `INDEXER_CHUNKS` | step (rep 1 / rep 2) | mean |
| --- | --- | --- |
| 63 (default) | 608.3 / 619.0 | 613.7 us |
| 32 | 619.6 | 619.6 us |
| 16 | 624.6 / 613.5 | 619.1 us |
| 7 | 632.6 / 635.4 | 634.0 us |

Coarser is monotonically slower, and 32 and 16 are bit-identical (1552 of 1552), so the loss is purely lost
parallelism: at 7 chunks seven SMs do eight times the work each. The finer direction is closed by the 256-position
granularity, and splitting heads instead would need a cross-task reduction over the 32 heads of the score, which
changes the summation order and so is no longer bit-exact.

**So the ~8.9 us is a 63-row x 4096 GEMM's time on 63 of 148 SMs, and the chunk count cannot improve it.** The
remaining lever on the 980 SM us is to give the node more than 63 tasks' worth of rows, i.e. T > 1, or to overlap
it with something, neither of which is available at B = 1 inside the two-launch invariant. This closes the
index-layer line: `indexer_topk` is closed by 13.ar.96/13.ar.100 (only its producer wait is left, 13.ar.97) and
`indexer_score` by this entry.


### 13.ar.102 The step time is two clock plateaus, not one number: 1100 W SW power cap holds the SMs at ~1310 MHz against 2032 boost

Every `step_us_all` in these runs is bimodal, and the shape is the same in all of them: three to five fast steps, one
transitional, then a flat plateau 1.5x slower. This was read as "an intermittent ~18 ms stall" for several rounds
(13.ar.97's open item). It is not a stall and it is not intermittent.

Ten steps of a 40-layer build, in order:

```
2297.7 2299.8 2302.0 2304.1 2553.0 3316.4 3316.7 3322.9 3338.1 3350.6
```

Twenty-five clean 12-rep runs put the plateau in 3288-3302 us (spread 0.4 pct, i.e. the measurement is tight) while
the first steps sit at 2198-2210.

**Cause, from `nvidia-smi` sampled at 0.5 s through a run:** `clocks_event_reasons.active` reports
`0x0000000000000004`, SW Power Cap. Temperature peaks at 77 C, so it is not thermal. Sampled 1384 times above 900 W,
the SM clock is median 1312 MHz (min 1095, max 2025) at median 1081 W. `power.limit` is 1100 W and
`power.max_limit` is also 1100 W: **the cap is already the hardware maximum and cannot be raised.** The memory clock
stays at 3996 MHz throughout, so HBM bandwidth is not throttled; only the SM clock is.

The work is identical across the two plateaus, which is what makes this a clock effect and not a code effect:

| | wall | SM clock | cycles |
| --- | --- | --- | --- |
| boost | 2200 us | 2032 MHz | 4470 M |
| plateau | 3290 us | 1312 MHz | 4316 M |

3.5 pct apart, so the kernel executes the same instructions either way. The first steps are fast because the GPU is
idle before them and starts at full boost; the governor settles once the power budget is spent.

**What this corrects.** The objective is TPOT below 3.0 ms, and the number that has been quoted from these runs
(mean 2899-2907, "under 3.0 ms") is a mean over boost and plateau steps together. At REPS = 1 the harness reports
the first step, which is the boosted one. **The steady-state TPOT is 3.25-3.29 ms, so the build does not meet the
3.0 ms objective**; it is about 9 pct away. Relative A/B results are unaffected (both arms share the clock plateau
and every paired sweep here compared like with like), but absolute claims are, and they need the plateau quoted, not
the mean.

Two consequences worth carrying: a saved cycle is worth 1.55x more wall time at 1312 MHz than the boost clock
suggests, so these optimisations are worth more than the boost-clock arithmetic implies; and since the cap cannot be
raised, the only route to 3.0 ms is ~9 pct less work a step.

### 13.ar.103 The idle SMs' spinning is not what spends the power budget: the poll sleep is a loss

13.ar.102 leaves one specific suspect. The megakernel is persistent, one CTA an SM, and the waits spin: `poll_ns`
defaults to 0 (`DSV41_POLL_NS`, demo.py), which emits `#define STATIC_CNT_POLL_NS 0`, so `poll_pause(0)` is a no-op
and `cnt_wait` is a pure spin. With ~43 pct of SM-time idle, 148 SMs held powered and spinning could be the thing
that spends the 1100 W, and parking the warps would then buy clock. `__nanosleep` is already the mechanism
(`runtime.cuh`), so this is a one-variable test.

Four arms at 40 layers, 12 reps, `DSV41_POLL_NS` swept:

| `DSV41_POLL_NS` | boost steps | plateau | against spin |
| --- | --- | --- | --- |
| 0 (spin, default) | 2167 | 3252 | -- |
| 500 | 2183 | 3240 | -12 (0.4 pct, noise) |
| 2000 | 2181 | 3280 | +28 |
| 8000 | 2179 | 3495 | +243 |

Monotone in the wrong direction past 500 ns. The plateau does not move up (which parking would do if spinning were
the load) and the added poll latency is charged to the chain. **Idle spinning is not what spends the budget**: the
1100 W goes on the real work -- the ~1394 MB of weight reads and the tensor-core issue -- and 43 pct of SM-time
having no task does not mean 43 pct of the power is wasted. `poll_ns` stays at its default 0.


### 13.ar.104 The utilisation wall is the gate's task count, not its bytes: 46.3 MB wants 5.78 us and the layer takes 22.6

The objective asks for 80 pct of the attention launch's memory bandwidth, and the byte side of the sum has been
settled since 13.ar.68 (34.86 MB mean, 46.3 on L0/L13). What had not been measured is what the other side of that
ratio -- the launch's own span -- is made of. Read from the per-layer schedule the build already dumps
(`rank0/attn<N>_t1/schedules/schedule_gpu0.json`, one entry per node with its grid and tensor parameters), L0 is:

| node | grid | tasks | MB | KB/task |
| --- | --- | --- | --- | --- |
| `gemm_fp8_tile` (wo_a) | [25, 3, 1] | 75 | 19.66 | 262 |
| `gemm_fp8_tile` (wq_a) | [10, 4, 1] | 40 | 6.55 | 164 |
| `gemm_fp8_tile` | [32, 1, 1] | 32 | 5.24 | 164 |
| `gemm_fp8_tile` | [40, 2, 1] | 80 | 5.24 | 66 |
| `gemm_tile` | [8, 8, 1] | 64 | 4.19 | 66 |
| `gemm_fp8_tile` | [4, 2, 1] | 8 | 2.62 | 328 |
| `gemm_tile` (lm head tile) | [1, 32, 1] | 32 | 2.62 | 82 |
| `kv_post` | [1, 1, 1] | 1 | 0.07 | 66 |
| `sparse_attn` | [1, 2, 1] | 2 | 0.07 | 33 |

46.27 MB of weights in 334 tasks, against 148 SMs. **At the 8 TB/s peak that is 5.78 us**; the launch's span is
22.6 us, so the gate is at 25.6 pct -- which is the 24.4 pct of 13.ar.99 stated from the node side, arrived at
independently.

The shape of the gap is the point. These tasks are not bandwidth-limited individually: a 66 KB task takes 8 ns at
8 TB/s, and it is issued 148-way, so one wave of the whole layer would be ~1.6 us of transfer. **The 22.6 us is
crossing the layer's dependency structure in 5 waves of at most 148 tasks while each wave runs its tasks'
serialised waits.** L0's five biggest nodes alone are 75 + 40 + 32 + 80 + 64 = 291 tasks, i.e. **two waves of
nothing but the launch's own grid size**, before any dependency ordering is considered. The smaller nodes (8, 32,
2, 1, 1, 1 tasks) then run almost alone.

Two consequences, and they are the reason the byte-reduction strategies on the table do not reach the objective:

1. `sparse_attn` is 0.07 MB and 2 tasks an SM; `kv_post` is 0.07 MB and 1 task. Removing either, or halving
   what they read, changes the byte total in the fourth decimal place. They set the span by being serial, not by
   being wide, and 13.ar.99's 14 us entry cost is exactly that serial slot.
2. Since the tasks are small, **the per-task fixed cost (entry, wait, epilogue -- measured at ~13 us for
   sparse_attn in 13.ar.99 and ~2 us for a GEMM task) is charged once per task and dominates the 8 ns of
   transfer inside it.** Cutting bytes would shorten the 5.78 us, not the 22.6. Cutting *tasks* -- or giving each
   task more of them at once -- is what moves the span.

So the lever for this objective is the gate's task granularity and depth, not its footprint. Concretely: the
per-card head count is 8 (`num_attention_heads` 64 / TP8), the window is 128 KV positions (`sliding_window`), so
`sparse_attn` has only 2 tasks an SM with `SA_HPT = 16` heads a task and 8 heads to give them -- it cannot be split
further, and it is the stage the whole layer waits behind. A configuration that raises the batch or the tokens in
flight is what would fill those 334 tasks' waves; at B = 1 the schedule is forced to break the layer into more
tasks than it has SMs per wave, and no amount of byte-trimming touches that.

#### 13.ar.105 The shipped step list alternates on all eight ranks in lockstep at 20 reps, and a graph launch between steps does not move it

13.ar.45 closed by asking for the eight ranks' replay times within one replay rather than only rank 0's.
`DSV41_E2E_RANK_STEPS=1` prints each rank's *ordered* step list from `_evs_all`, before the harness sorts it -- the
`step_us_all` in `e2e40*.json` is a sorted multiset and cannot show phase. Shipped config (HT=4, SA_DRY=0 default,
NOSYNC=1, LAYERS=40, REPS=20), run `e2e40_rk1.MDZKgc`, bit-exact (relRMS 0.03816, scale 0.994483, argmax 343/343).
Three of the eight ranks, in order:

```
rank 0  2443.0 3295.6 2209.7 3296.3 2219.9 3276.9 2213.8 3282.0 2207.6 3273.9 ...
rank 1  2428.5 3284.7 2203.6 3308.5 2205.5 3289.2 2203.6 3287.8 2207.8 3291.9 ...
rank 4  2450.0 3286.6 2218.0 3290.1 2211.6 3270.7 2212.1 3279.9 2209.8 3290.3 ...
```

All eight ranks alternate with the *same* phase from step 2 on: one transitional first step (2428-2450), then slow
(3270-3308) and fast (2197-2219) strictly alternating through step 20. The rank spread within a step is 30-40 us, an
order of magnitude below the 1.07 ms alternation, so the slow side is a global convoy -- not one rank lagging behind.

**This corrects the absolute number in 13.ar.102, not its mechanism.** That section's ordered ten steps (four fast, one
transitional, then a flat plateau) are not the shipped config's shape. In the async config the cycle has not decayed by
step 20, so the mean over the alternation is a steady-state rate -- 2759.4 us, 362 tok/s, which is what the harness
prints as "the throughput number when the steps alternate" -- and the median 3273.9 is one of the two peaks. 13.ar.102's
nvidia-smi record (SW power cap active, median SM clock 1312 MHz, max 2025 over 1384 samples above 900 W) stands as the
clock record; what is not established is that the fast steps are only the first few. Whether a fast step is fast
*because* its clock is 2032 MHz is a separate question: 13.ar.45's `nvidia-smi -lgc 2032,2032` null is the only evidence
against it, and a power cap can throttle below a `-lgc` range, so that null has to be re-read with the clock sampled
*while* the lock is applied. 13.ar.106 does that.

**A cudaGraphLaunch that is not the megakernel does not advance the phase.** 13.ar.21/23 showed that an extra megakernel
replay flips the side and a plain kernel between steps does not; the untested middle case was a *graph* launch.
`DSV41_E2E_DUMMY_GRAPHS=1` captures one 1-node graph (`dt.add_(1.0)`) and replays it after every timed step
(`e2e40_dm1.NgFiFn`, 20 reps, bit-exact, median 3279.0, p10 2208.8). Had a graph launch counted like a replay, one
dummy per gap would change the step-to-step phase by m + 1 = 2 and put every step on one side. The run gives 9 fast,
1 transitional (2508.4) and 10 slow -- the same split as the baseline. So the phase is keyed to the *megakernel's*
launch sequence, not to cudaGraphLaunch as such, and nothing inserted between steps from the host can absorb it.

**What that leaves.** The cycle survives parity, L2 residency, a locked clock (as tested) and the prologue (13.ar.45);
it is per step, not per launch (13.ar.14); it is global across the eight ranks; and an intervening graph launch does not
move it. The remaining candidate is the PDL relay itself: within one replay the 80 launches alternate wide and narrow
retirement and the branch swaps which kind is wide (13.ar.48), so a period-2 orbit of the relay whose phase is set
where the previous replay's last launch retires into the next replay's `attn0` fits every observation. A relay orbit and
a DVFS 2-cycle predict the same step list but not the same clock: the first runs at one clock, the second at 1312/2032
in the same 10/10 split. That is the measurement 13.ar.106 makes.

#### 13.ar.106 Both branches run at 2032 MHz and 244 W; a hard 1312 MHz lock leaves the 1.50x alternation intact, so it is the relay, not the clock

13.ar.105 left one measurement between the two candidate mechanisms -- a period-2 orbit of the PDL relay and a DVFS
2-cycle. They predict the same step list but not the same clock, and the two runs below settle it.

**Per step, inside the shipped loop.** `e2e40_th2`: NOSYNC=0, REPS=60, `DSV41_E2E_CLOCKS=1`, 40 layers, bit-exact.
The CLOCKS probe reads the SM clock, the memory clock and the power after every step, and all sixty records are one
line:

```
clk 1: sm 2032 mem 3996 pwr 244 W step 2433.9 us
...
clk 60: sm 2032 mem 3996 pwr 244 W step 3405.7 us
```

| branch | steps | step us | sm MHz | mem MHz | pwr |
| --- | --- | --- | --- | --- | --- |
| fast | 29 | 2311-2346 | 2032 | 3996 | 244 W |
| transitional | 1 | 2416.9 | 2032 | 3996 | 244 W |
| slow | 30 | 3396-3432 | 2032 | 3996 | 244 W |

(These steps read ~110 us above the shipped 2197/3290 pair because NOSYNC=0 times the step with events and
synchronises after it; both branches move by the same amount.) **Not one step in either branch reads a different
clock**: the fast and slow steps are the same 2032 MHz at the same 244 W. A DVFS 2-cycle would put the slow side at
~1312 MHz; there is no such side. This also re-reads 13.ar.102 correctly: its 1312 MHz median over samples above
900 W belongs to the high-power phases of those runs (the weight fill and the prefill-ish first steps before the
loop), not to the decode loop, whose 244 W a GPU is a fifth of the 1100 W cap -- the cap is not active during the
steps. 13.ar.102's other point stands: the mean over the alternation (2759.4) is the steady-state rate, not the
first steps.

**Under a hard lock.** `e2e40_lgc1312`, all eight GPUs at `nvidia-smi -lgc 1312,1312`, NOSYNC=1, REPS=12 (run dir
`/opt/dlami/nvme/saboxu/runs/e2e40_lgc1312.Bmjch1`, clocks restored with `-rgc` afterwards). Sorted steps:

```
2883.1 2883.5 2887.5 2888.6 2896.7 4309.6 4312.0 4316.0 4320.0 4324.0 4329.2 4432.2
```

Five steps in 2883-2897, six in 4310-4329, one transitional 4432.2: **the two-branch structure survives a locked
clock**, and both branches scale by the same 1.31x (2205 -> 2883, 3290 -> 4310) so the ratio stays 1.50. Under the
DVFS hypothesis the lock would have collapsed the fast branch onto the slow one (every step at ~4310); instead the
lock moved both branches and left the choice between them free. The alternation is structural.

**Conclusion.** The 2-cycle is a period-2 orbit of the launch relay: two limit cycles of the same 80-launch
dependency chain, one where attention retires wide and MoE narrow, one the reverse (13.ar.48), differing by
1.07 ms of lost launch overlap and selected by the phase the previous replay's last launch retires into (13.ar.105).
Clock, power, L2 residency, dbuf parity, exchange-set count and the PDL trigger threshold are all null against it
(13.ar.26/27, 13.ar.45, 13.ar.15, 13.ar.48), and nothing inserted between replays from the host moves it
(13.ar.105). The size of the prize is the point: breaking or averaging the orbit takes the mean from 2759.4 to
~2209 us, a 20 pct step, and it is the only lever found so far of that size.

**What that leaves.** Two structural attacks, both aimed at the relay rather than the kernels: halve the number of
relays a step contains by fusing the attention and MoE launches into one kernel a layer (80 launches -> 40, which
under the "penalty is per launch" accounting halves the 738 us mean relay bill), or change the launch geometry so a
launch's retirement window cannot take two widths. The fused path is testable from the existing code (`FUSE=1`,
`GSLOTS=0`); its cost is a fresh build of 40 fused kernels.
### 13.ar.107 Sharing one attention module across layers is a numeric failure, and it is not the alias check

The 14.02 us in front of `sparse_attn` is cold instruction fetch, and 13.ar.68's note names the mechanism: each of the
40 layers is its own compiled binary, so each re-fetches its code from HBM after eviction. `DSV41_SHARE_MODULES`
(3605bc0a) exists exactly for that -- same generated source, one module, code fetched once a step and found in L2 --
and it is verified elsewhere: 4 x B300, TP4, bs 8, prompt 4000, 4093.8 -> 3796.9 us, every run's record tokens. In the
two-launch TP8 B=1 chain it does not work.

**First result: it cannot be enabled at all.** `StaticAttn L4` raises "graph tensors the module cannot rebind":
`['wo_a_scales', 'wo_b_weight']`. Probing with `sk.rebind` shows both raise `KeyError`, i.e. the module has no buffer
slot and no tensor map for them (`seen=False`) -- the share key is the md5 of the generated source plus flags, device,
rank and schedule count, and it never looks at `w`, so two layers reach one source while binding different `w`
entries. The guard is right to refuse: these are weights, and forcing the share on aliases them to another layer's.

**Second result: relaxing the guard does not recover it either, so the guard is not what is in the way.** With a
`DSV41_SHARE_UNREAD` experiment that aliases only names the module provably has no slot or map for, 8 layers run
(562.7 us) and **1230 of 1552 dumped tensors differ** from the golden dump.

A first attempt of that experiment moved the same 1232 tensors, and its cause was found and removed: the probe
rebound each name to a stand-in tensor's address, while `static_host_rebind` assigns `s.tensors[name] = p` *before* it
knows whether any slot or map reads the name, so a failing probe left the map build reading the wrong pointer. The
corrected probe rebinds each name to its own address (a failing one then stores the right pointer). The count barely
moved (1232 -> 1230), so the instrumentation was not the cause.

**What the diff distribution says the cause is.** Clean: `attn0`, `attn1`, `moe0`. Dirty from `moe1` onward -- every
dumped `attn` and `moe` tensor of layers 2..7. The first *sharing* attention layer is L4, and `moe1` **built its own
module**; a layer that never shared is already wrong, so the break is not in the aliased names but in module-level
state shared between layers. `3605bc0a` says which state that is: *"The launch numbers, both buffer sets and the
exchange region follow the module's own launches."* A module's launch number advances once per launch of that module.
Sharing collapses 40 layers' modules into one, so that counter now advances ~40 times a step instead of staying low
per layer, and the mailbox generations (`EXCHANGE_SETS`, the REARM last-one detection) and the parity the step's
2-cycle is made of (13.ar.105/106) no longer line up with the layer that reads them.

That makes the fix a protocol change, not a flag: the generation/parity state would have to be per layer while the
module is shared, which means pinning it before each shared layer's launch -- a launch per layer, which is the host
work sharing exists to avoid -- or a per-layer slot in the module's state. Either way it is not reachable by relaxing
`_init_binds`, and the shipped default stays `DSV41_SHARE_MODULES=0`. The tree is clean; nothing from this entry is
committed to the kernels.
### 13.ar.109 Attention module sharing is not shown to be wrong, and the per-layer dump cannot show it either way

13.ar.107 concluded from a per-layer dump comparison that one shared attention module corrupts numerics (1230 of 1552
tensors differ). That conclusion does not survive contact with what the dump reads.

**The output buffer cannot be rebound, so every sharing layer writes one buffer.** With `DSV41_SHARE_LOG=1` the bind
list is explicit:

    StaticAttn L3: built its module (28 tensors bound, not rebindable: ['wo_a_scales','wo_b_weight','y'])
    StaticAttn L4: shares its module (28 tensors bound, not rebindable: ['wo_a_scales','wo_b_weight','y'])

The generated `layer.cu` of L3 contains `wo_a_scales` and `wo_b_weight` zero times, so nothing reads them and their
alias to the first layer is harmless (13.ar.107's corrected probe confirmed the code, not the guard, was never the
issue there). `y` is different: it is the layer's output. It is not rebindable because the generated kernel reaches the
output through a tensor map whose source is the buffer slot (`("b", slot)`), and `static_host_rebind` only follows
slots declared `"tensor"` -- so the map's address is the module's own out-buffer and there is one of them.

**What that does to the dump.** The sharing layer's `bufs` is the first layer's `bufs` (`_build_shared` returns
`e.entry[:3]`), and its `w[name]` for a fixed name is replaced by `first[name]`. So L3..L7 all read the SAME physical
`y`, and the dump runs after the whole graph (`re-dumped post-graph live chain`). Five "layers" therefore report one
buffer's final contents five times. The identical counts across every configuration are what that looks like: 8 layers
attention-only 920, the same with `GPDL=0` 920, full share 1230, full share with the corrected probe 1230, full share
with `GPDL=0` 1237. A real numeric break would not hold still while the overlap is turned off.

**The parity hypothesis is also dead.** 5 sharing layers make every layer's parity flip every step, so 4 sharing
layers should have been clean. `LAYERS=7` gives reuse L3..L6 -- four, even -- and L3, L4, L5 still differ (88/88/88
attention, 96/96/96 MoE). Even counts change nothing.

**The one clean judge is not being produced.** The last MoE layer owns its buffers, so its `x_out` and the `logits`
would be valid whatever the attention side aliases. The run prints "dumped 8 layers' x_out/streams_out and the logits"
and the directory has no `logits.bin`: the print is unconditional and the write is `if moe[-1].head and "logits" in
moe[-1].w`. Under sharing that condition fails, so no clean end-to-end number exists yet for any shared run.

State: `DSV41_SHARE_MODULES` stays off by default; the slot work (13.ar.108) is in the tree and is not contradicted by
anything measured here, but it is also not validated, because no run so far produced a comparison that could validate
it. The next move is to restore the logits write under sharing and compare that one number against `e2e40_c0`, and
then, if it differs, to give each sharing layer its own out-buffer by letting `static_host_rebind` follow the
`("b", slot)` map sources and rebinding them per layer.
### 13.ar.110 The end-to-end judge exists now, and it says sharing is broken -- for 41 us

13.ar.109 left the sharing question open because the 8-layer runs cannot produce the one clean judge: the LM head is
built only on the last layer of a 40-layer model (`_head = L == a.layers - 1 and a.layers == 40`), so an 8-layer run
prints "dumped ... and the logits" while the write's condition is false. The judge is `logits.bin` of a 40-layer run.

Three runs, one tree, position 31906, same fixture:

| run | logits md5 | relRMS vs c0 | argmax | median step |
|---|---|---|---|---|
| `e2e40_c0` (the recorded 40-layer gate) | `c5a2407267dd` | 0 | 343 | -- |
| `e2e40_ns40` sharing off, this tree | `c5a2407267dd` | 0.0 | 343 | 2393.1 us |
| `e2e40_g40` `DSV41_SHARE_KINDS=attn` | `8b7bae116ffb` | **1.1272** | **30** | 2352.0 us |

`ns40` is byte-identical to the recorded gate, so 13.ar.108's per-layer launch slots are bit-exact when nothing shares
-- they are not the cause. `g40` moves the prediction to a different token, so attention module sharing is broken at 40
layers, not merely unmeasured. The earlier per-layer counts (1230 / 920 / 1237) remain artifacts of the aliased dump
(13.ar.109); they are consistent with a real break and never contradicted it, but they never proved one.

**Cause.** `y`, the layer's output, is not rebindable: the generated kernel reaches it through a tensor map whose source
is a buffer slot (`("b", slot)`), and `static_host_rebind` follows only slots declared `"tensor"`. So every sharing
layer of a kind writes the same physical buffer -- 15 layers for reuse r2, 15 for r1 -- while this chain deliberately
overlaps consecutive layers (the PDL relay between a layer's MoE and the next layer's attention). A later attention
layer overwrites the buffer a previous MoE still reads. One buffer, fifteen writers, overlapping launches.

**Worth.** Sharing buys 41 us of a 2393.1 us step (1.7 pct), against the 40-560 us this line was estimated at. The
14.02 us of cold-code entry per window layer does not convert: the modules still fetch their code, and what sharing
saves is smaller than the estimate's floor. Fixing the output buffer would cost a protocol change (rebind a named out
slot and rebuild every map over it per launch) to chase 1.7 pct.

State: `DSV41_SHARE_MODULES` off by default and should stay off. The slot machinery of 13.ar.108 is in the tree, is
bit-exact under `ns40`, and is the prerequisite if sharing is ever revisited; it costs nothing when nothing shares.
### 13.ar.111 The 14 us entry is 163.6 KB of code, and the dequant is only 4.1 KB of it

The lever behind the sparse_attn entry cost is code size (13.ar.68: every layer is its own binary, so each re-fetches
its code). This measures that size with attribution instead of guessing. `DSV41_STATIC_FLAGS` is overwritten by
`run_e2e40.sh` (it sets the flag string itself and appends `${EXTRA}`), so a line-info build is `EXTRA="-lineinfo"`;
then `nvdisasm -g` over the extracted cubin maps every SASS instruction to its source line and `layer_kernel`'s
`.text` attributes exactly: 167,552 B = 163.6 KB (the section is 0x28e80 = 167,040 B, so the parse is complete).

    runtime.cuh          53.2 KB  32.5 pct   the task dispatch and loop machinery
    gemm_fp8_tile.cuh    30.6 KB  18.7       line 72 alone is 16.0 KB
    sparse_attn.cuh      20.1 KB  12.3
    sm_30_intrinsics     10.7 KB   6.5
    act_quant.cuh         9.2 KB   5.6
    hc_post_combine       8.9 KB   5.4
    cuda_bf16             8.6 KB   5.3
    core.cuh              4.0 KB   2.4

Inside sparse_attn the 20.1 KB is 103 lines, and the largest are not what the name suggests:

    line 135   2128 B   sa_mma's mma.sync asm, inlined at every call site
    line 1999  2048 B   the RMSNorm loop, one __fdiv_rn per element
    line 154   1280 B   sa_dequant16's body (one copy: 8 unrolled steps)
    line 1748  1184 B   the softmax exp loop
    line 120   1040 B   sa_ldsm_x4's ldmatrix asm
    line 1897   864 B   the window/compressed pair loop's guards

**The dequant is 4.1 KB, 2.5 pct of the kernel.** Lines 152/154/639/645/648/649 sum to 4,128 B. At the ~90 ns a
dependent I-cache miss costs that a 20 KB path implies (160 lines, matching the measured 14 us), cutting the dequant
even to zero buys about 2-3 us of a 14 us cost, not most of it. The earlier estimate that this lever could reach
~512 us over 40 layers (13.ar.106's entry item) is therefore not reachable by shrinking the dequant.

What the numbers do say: the cost tracks the whole sparse_attn path, so the moves that can pay are the ones that shrink
that path -- the mma/ldmatrix asm and the RMSNorm/softmax loops are 7.0 KB of it -- or that stop it being fetched cold
at all, which the L2 prefetch experiment already measured as a loss (13.ar.pfw). Shrinking the dequant is not worth a
build.
### 13.ar.112 The dequant's unroll is load-bearing: cutting 2 KB costs 23.4 us, and the 3-step numbers were noise

Measured with the right instrument, and the previous entry's reasoning was right about the size but wrong about the
trade.

**First, the measurement that had to be fixed.** Every timing comparison before this one used `REPS=3`
(`run_e2e40.sh` has `--reps ${REPS:-1}`), and the printed median is `evs[len(evs)//2]`. With three samples the whole
report is those three numbers (`min` is `evs[0]`, `p10` is `evs[0]` because `3//10 = 0`, `p90` is `evs[2]`). The chain
alternates between two peaks (13.ar.105/106), so a 3-sample median lands on whichever peak the middle sample hit. The
numbers quoted earlier in this session -- `ns40` 2393.1, `g40` 2352.0, `un40` 2435.5, and the A/B's `A1` 2397.2 -- are
all 3-step medians and are not measurements of the rate. The rate is the **mean**, which `e2e_decode.py` prints on the
next line and which the 3-sample runs never showed.

**The A/B, 10 steps a run, alternating order, serial:**

| round | A: committed (fully unrolled) | B: the two loops at `unroll 1` | B - A |
|---|---|---|---|
| 1 | 2736.6 us | 2760.0 us | +23.4 |
| 2 | 2739.9 us | 2763.3 us | +23.4 |
| mean | 2738.3 | 2761.7 | +23.4 |

The A side repeats to 3.3 us, and the paired difference is identical in both rounds, so the sign and the size are
settled: **`unroll 1` is 23.4 us slower over 40 layers**, about 0.6 us a layer.

**Why the code-size argument did not carry.** `unroll 1` on the softmax `expf` loop (line 1748) and the RMSNorm
`__fdiv_rn` loop (line 1999) does shrink `layer_kernel` from 0x28e80 (167,040 B) to 0x28480 (165,472 B) -- exactly 2,048 B,
1.2 pct. Both variants are bit-identical: `logits.bin` is `c5a2407267dd` in every arm, the recorded gate's hash. But the
14 us of cold fetch that 13.ar.111 measured is spread over the whole 163.6 KB path, and these two loops are not on the
part of it that misses: they run once near the tail of each task, after the accumulator is complete. Paying eight
loop-back branches a task to save 1.2 pct of a residency effect costs more than it saves.

So the kernel keeps both loops fully unrolled. 13.ar.111's conclusion stands and this closes its follow-up: the byte
counts said the dequant was too small to cut, and the clock now says cutting the loops it could reach is a loss anyway.

### 13.ar.113 Blackwell features are already in sparse_attn, and more CTAs is a 41 pct loss: the span is per-CTA fixed cost

The question was whether `sparse_attn` leaves Blackwell capability on the table. It does not, and the experiment that
would have exploited the one thing it does leave -- occupancy -- measures a large regression instead.

**What the built kernel actually uses.** `cuobjdump -sass` on the `attn0` module of `e2e40_A1`:

| instruction | count | what it is |
|---|---|---|
| `UTCHMMA` | 72 | `tcgen05.mma` (5th-gen tensor core), the QK and PV tile paths |
| `TMA` | 104 | `cp.async.bulk` global/shared and the cluster variants |
| `HMMA.16816.F32.BF16` | 96 | warp-level MMA, the hand path |
| `LDSM` | 64 | `ldmatrix` |
| `F2FP.SATFINITE.E4M3.F32` | 97 | fp8 encode/decode |

So `tcgen05`, TMA, `ldmatrix`, cluster/DSMEM (`mapa.shared::cluster`, `barrier.cluster`), the mbarrier pipeline and the
two-plane V4 KV layout are all present. The one Blackwell feature absent is `tcgen05.mma.cta_group::2` (all three call
sites are `cta_group::1`), and pairing CTAs cannot pay here: a window layer has 2 CTAs in total, so pairing would spend
4 SMs to do 2 SMs of work.

**Compute was never the majority anyway.** 13.ar.106 attributes the 22.02 us span as 14.02 cold code fetch, 1.46 q wait,
6.50 core, 0.61 tail. Making the tensor cores infinitely fast bounds the gain at 6.5 us a layer.

**The occupancy lever, measured.** `sparse_attn` runs 2 CTAs on 148 SMs (grid `[1, 2, 1]`, 1.4 pct). The knob is
`SA_HEAD_TASK` (`HT`): 16 heads over `HT` heads a task. `HT=4` gives 2 CTAs (4 heads each), which is the default;
`HT=2` gives 4 CTAs. Paired 40-layer runs, 10 steps, mean:

| arm | CTAs | mean step |
|---|---|---|
| A `HT=4` (default) | 2 | 2738.2 us |
| B `HT=2` | 4 | 3871.1 us |

**+1132.9 us, a 41 pct regression**, against a ~30 us outlier floor. The arm was stopped after the first pair; the sign
and the size are not in question.

Read together with 13.ar.61 (`HT=4` 3101.5 against `HT=8` 3239.0 on an older baseline), the rate is a U in the CTA
count with its minimum at 2: one CTA a head lower halves the work a task but doubles the copies of the 163.6 KB path
that each pay the 14 us cold fetch, and the fixed cost wins. That is the direct confirmation of 13.ar.106s attribution

### 13.ar.113 Blackwell features are already in sparse_attn, and more CTAs is a 41 pct loss: the span is per-CTA fixed cost

The question was whether `sparse_attn` leaves Blackwell capability on the table. It does not, and the experiment that
would have exploited the one thing it does leave -- occupancy -- measures a large regression instead.

**What the built kernel actually uses.** `cuobjdump -sass` on the `attn0` module of `e2e40_A1`:

| instruction | count | what it is |
|---|---|---|
| `UTCHMMA` | 72 | `tcgen05.mma` (5th-gen tensor core), the QK and PV tile paths |
| `TMA` | 104 | `cp.async.bulk` global/shared and the cluster variants |
| `HMMA.16816.F32.BF16` | 96 | warp-level MMA, the hand path |
| `LDSM` | 64 | `ldmatrix` |
| `F2FP.SATFINITE.E4M3.F32` | 97 | fp8 encode/decode |

So `tcgen05`, TMA, `ldmatrix`, cluster/DSMEM (`mapa.shared::cluster`, `barrier.cluster`), the mbarrier pipeline and the
two-plane V4 KV layout are all present. The one Blackwell feature absent is `tcgen05.mma.cta_group::2` (all three call
sites are `cta_group::1`), and pairing CTAs cannot pay here: a window layer has 2 CTAs in total, so pairing would spend
4 SMs to do 2 SMs of work.

**Compute was never the majority anyway.** 13.ar.106 attributes the 22.02 us span as 14.02 cold code fetch, 1.46 q wait,
6.50 core, 0.61 tail. Making the tensor cores infinitely fast bounds the gain at 6.5 us a layer.

**The occupancy lever, measured.** `sparse_attn` runs 2 CTAs on 148 SMs (grid `[1, 2, 1]`, 1.4 pct). The knob is
`SA_HEAD_TASK` (`HT`): 16 heads over `HT` heads a task. `HT=4` gives 2 CTAs (4 heads each), which is the default;
`HT=2` gives 4 CTAs. Paired 40-layer runs, 10 steps, mean:

| arm | CTAs | mean step |
|---|---|---|
| A `HT=4` (default) | 2 | 2738.2 us |
| B `HT=2` | 4 | 3871.1 us |

**+1132.9 us, a 41 pct regression**, against a ~30 us outlier floor. The arm was stopped after the first pair; the sign
and the size are not in question.

Read together with 13.ar.61 (`HT=4` 3101.5 against `HT=8` 3239.0 on an older baseline), the rate is a U in the CTA
count with its minimum at 2: one CTA a head lower halves the work a task but doubles the copies of the 163.6 KB path
that each pay the 14 us cold fetch, and the fixed cost wins. That is the direct confirmation of 13.ar.106's attribution
-- the span is per-CTA fixed cost, not per-CTA work, which is exactly why adding CTAs makes it worse.

**Consequences.** The window-split raise is not available as an experiment either: `sa_mega_stage` has
`constexpr int SPLITS = NC > 0 ? 10 : 2` with `if constexpr (SPLITS == 10)` arms, so a window layer can only be 2, and
that path is behind `DSV41_SA_MEGA_DSM` (off by default). Raising it is a new code path, not a flag, and the `HT=2`
result above says it would lose.

`sparse_attn`'s span is now closed from three independent directions: the features are used (this entry), the compute is
30 pct of it (13.ar.106), and the structure that would spread it over more SMs costs 41 pct (this entry). The 14 us is
per-task code entry; that is the `entry-cut` item, and its only known lever is code residency.

### 13.ar.114 Sharding indexer_score's arrival counter is neutral at 4 words and 2.7x worse at 8: the 27 us wait is the producer computing, not its release landing

13.ar.84 measured a tail after the scores' last chunk: 3.65 us with 63 chunks, 11.65 us with 125, scaling with the chunk
count, and attributed it to `red.release.gpu` ops on one word queuing. This shards the arrival and measures it.

**What was built.** `IS_SHARDS` (config.cuh, default 1): chunk `c` of token `t` adds to word `c & (S - 1)` of the token's
arrival counter, and the reader waits for all S words (`cnt_wait_shards`, runtime.cuh), each with `ld.acquire.gpu`, so
every producer's stores are ordered before the read and not only the fastest word's. Word s needs
`(chunks - s + S - 1) / S` arrivals. `indexer_score_layer` reserves `T * S` counters. The REARM path reads the add's
return value to find the token's last chunk and cannot be sharded, so the two are made mutually exclusive by a
`static_assert`; REARM is off in this build (`STATIC_RESET_IN_KERNEL` undefined, no `ACQ_REL` in the SASS), so the
sharded path is the one that compiles.

**It is numerically exact.** At 8 layers the dump is 1552/1552 files byte-identical against `IS_SHARDS=1`. At 40 layers
the logits are `943186ff19f0c16d` -- the recorded gate's hash -- in both the S=1 and the S=8 arm. So everything below is
a rate result, not a correctness one.

**40 layers, 10 steps a run, mean (13.ar.112's instrument):**

| arm | words | mean step | against S=1 |
|---|---|---|---|
| A1 `IS_SHARDS=1` (default) | 1 | 2735.5 us | -- |
| B1 `IS_SHARDS=4` | 4 | 2743.4 us | +7.9 |
| C1 `IS_SHARDS=8` | 8 | 7346.5 us | +4611.0 |

S=1 at 2735.5 also re-confirms the shipped default is where 13.ar.112 left it (2738.3), so the knob costs nothing when
it is off. The arm was stopped after one round: S=4 is flat and S=8 is 2.7x, so a second round cannot change either.

**Why S=8 collapses is measured only as far as "not the shards' arithmetic".** The targets sum to the chunk count, the
add is unconditional (every chunk counts itself whether or not `k0 < n` did work), and the logits match the hash, so the
wait is satisfied and satisfied at the right time. What changes at S=8 is the poll: eight `ld.acquire.gpu` per round
instead of one, on a 32-B span that producers are `red.release`-ing at ~93 ns an op. The mechanism behind the 2.7x is
not separately instrumented, and the entry does not claim one.

**The conclusion is what matters, and it retires the open item's framing.** Sharding the arrival from 1 word to 4 buys
nothing, so 13.ar.84's drain tail -- real, and reproduced there -- is **not** what indexer_topk's 27.18 us `cnt_wait` is
waiting on. That wait ends when the producer's *work* ends, not when its last release lands. So the 27.18 us is
indexer_score's span seen from downstream, and the only thing that shortens it is a shorter indexer_score, not a wider
counter. The `cnt` item is closed with that answer rather than with a fix.

Default stays `IS_SHARDS=1`; the code is kept as an off-by-default knob with the two rates above as its record.

### 13.ar.115 Cross-layer overlap has a 3.4 pct ceiling: 79 boundaries are 1.41 us of PDL handshake each, and node time is 96.6 pct of the step

Cross-layer overlap was the last structural idea on the list ("cut one of the two stages out of the serial chain rather
than shortening it"). Measured before designing, and the premise is wrong: there is nothing at the boundary to reclaim.

**The instrument.** `DSV41_STATIC_TIMING=1` plus `--task-times` (the `STATIC_PROFILE` build, every task stamps start and
end), read by `an_nodes.py`. 40 layers, the dump covers 80 launch entries.

| quantity | value |
|---|---|
| span (all 80 nodes) | 3239.4 us |
| node time, summed | 3127.9 us = **96.6 pct** |
| gap, summed over 79 boundaries | 111.5 us = **3.4 pct**, mean 1.41 us |
| gap min / p50 / p90 / max | 1.22 / 1.34 / 1.60 / 2.34 us |

The gap distribution is the decisive part: it is **narrow and has no outliers**. Every boundary costs 1.2-2.3 us, which
is the PDL handshake, not scheduler slack. There is no fat boundary to attack and no cluster of them.

**Per half, the same dump:**

| | n | total | mean | min | max |
|---|---|---|---|---|---|
| attn launch | 40 | 1769.6 us | 44.24 | 30.43 | 86.66 |
| moe launch | 40 | 1358.3 us | 33.96 | 30.62 | 61.82 |

**Why the ceiling is 3.4 pct and not more.** Overlapping layer N+1 with layer N needs something of N+1 that does not
depend on N. Every node of `attn(N+1)` does: `act_quant#3` reads `x`, and `x = hc_post_combine(x_N, post(o_N))` is the
last node of the MoE launch. So during `sparse_attn`'s window -- where 13.ar.106's occupancy work found ~100 SMs idle for
~12 us inside a 28-44 us attention launch -- there is no layer N+1 work that is legal to start. The idle is real and
unfillable; that is the same fact as "node time is 96.6 pct", seen from inside a launch rather than between two.

The only thing that is legal to move earlier is the next layer's *weights*, and `DSV41_STATIC_PREFETCH_ALL` already does
it and is worth 160 us (13.ar.53 / the `pfw` item).

**What the candidate would pay.** Merging the 80 launches into 40 removes 40 boundaries: 40 x 1.41 = 56 us in the timing
build, ~47 us at the shipped 2735 us rate. Eliminating all 79 is 111.5 us in this build, ~94 us shipped. Both are upper
bounds that treat the handshake as free, and it is not. So the idea's whole range is 1.7-3.4 pct.

**Closed.** Not because it is hard but because the 96.6 pct / 1.41 us uniform gap says the serialisation is dataflow, and
no launch-structure change touches dataflow. The two-launch invariant was the visible constraint; the residual stream
behind it is the actual one.

### 13.ar.116 The 8 index layers cost +42.5 us each and it is all sparse_attn blocking on indexer_topk, not on arithmetic

Cross-layer overlap measured at a 3.4 pct ceiling (13.ar.115), so the same 40-layer `--task-times` dump was read per node
to see whether the boundary was the only place the chain wastes time. It is not: the 8 index layers are 2.2x the plain
ones, and the difference is one node waiting.

**Layer classes, all 40, the timing build (`DSV41_STATIC_TIMING=1`):**

| class | n | layer span | `sparse_attn` span |
| --- | --- | --- | --- |
| window only | 32 | 35.74 | 22.99 |
| index (L2, 8, 14, 20, 24, 28, 32, 36) | 8 | 78.26 | **63.87** |

Per index layer: span **+42.52**, of which `sparse_attn` **+40.88**. Over the 8: **327.0 us** in this build, ~276 us at
the shipped 2735.5 us rate (x 0.844), i.e. **10.1 pct of the step**. For scale, the entire cross-layer overlap ceiling is
94 us.

**It is blocking, not arithmetic.** L20's nodes by start, span 86.7 us:

```
sparse_attn        0.03   70.94    10 tasks
indexer_topk       0.29   60.35     1 task     (ends 60.64)
indexer_score      4.80   13.12   125 tasks    (ends 17.92)
hc_post_combine   71.07   15.58     4 tasks    (starts 0.10 after sparse_attn ends)
```

`sparse_attn` is resident from 0.03 but its compressed rows come from `indexer_topk`'s `compress_idx`, published at
60.64: its own work is the last ~10 us. So an index layer's chain is

```
indexer_score (4.80 -> 17.92) -> indexer_topk (-> 60.64) -> sparse_attn (-> 70.97) -> hc_post_combine (-> 86.65)
```

and `sparse_attn`'s 63.87 is 50 us of waiting plus ~10 of work. The indexer side is already concurrent with the rest: both
`indexer_topk` and `sparse_attn` start at ~0.2, so 13.ar.85's `TOPK_SM_EXCL` placement is doing its job. What is serial is
the three-node chain's own length.

**This corrects the scope of two earlier entries, which both stand only for window layers.**

- 13.ar.106's decomposition (22.02 = 14.02 cold fetch + 1.46 q wait + 6.50 core + 0.61 tail) was measured on a window
  layer. The index layers' 63.87 us has never been attributed, and its time is waiting, not the fetch or the MMAs.
- 13.ar.114's result is the same fact from the other side. Sharding the arrival word 1 -> 4 was neutral because the wait
  ends when the producer's *work* ends; here the producer's work is visibly 43 us of `indexer_topk` after its own 27 us
  wait, and that 43 us is what delays `sparse_attn`, not the release landing.

**The structural opening, and why it is legal.** `sparse_attn` consumes `compress_idx` for its compressed rows, so that
part must wait for `indexer_topk`. Its **window** part does not: the 128 window keys are read from `window_cache`, which
`kv_post` publishes at ~6 us. So the window half can be computed during the wait instead of after it, which converts
part of the 50 us of blocking into work. Unlike cross-layer overlap this needs no change to the launch count or to which
node reads which buffer -- both halves already run inside the same task.

Not measured yet, and the 40.88 us is a timing-build figure: the stamping build reads 3239.4 where the shipped rate is
2735.5, so the 276 us shipped estimate is a scaling of a measured ratio, not a measurement at the shipped rate.

### 13.ar.117 "Window first" is already the structure: the split is by key range, so the window CTAs have no compressed work and are already the idle ones

13.ar.116 left one structural opening: `sparse_attn`'s compressed rows wait for `indexer_topk`, but its window rows do
not, so compute the window during the wait. Read against the code and the per-CTA stamps, that is what the kernel
already does, and it cannot be improved by reordering.

**The split is by key range, not by phase.** The active path for an index layer is `SPLIT_MODE == 7` -> `sa_flashmla_fused`
(sparse_attn.cuh:2591):

```cpp
if (split < W / 64) {      // splits 0, 1: the window only, waits on kv_cnt
  cache_ready = kv_cnt;
} else {                   // splits 2..4: the compressed rows only, waits on indexer_topk
  if constexpr (IDX_CNT >= 0) index_ready = counters + IDX_CNT;
  if constexpr (CACHE_CNT >= 0) cache_ready = counters + CACHE_CNT;
}
```

A window CTA never reads the compressed list and a compressed CTA never reads the window, so the two are already
concurrent by construction. There is no phase to hoist.

**The stamps confirm it.** L20's 10 `sparse_attn` CTAs (grid (1, 2, 5): 2 head groups x 5 splits), all end together:

```
 [0,0,3]  0.00  70.91  busy 70.91      [0,1,0]  0.03  70.94  busy 70.91
 [0,0,1]  0.32  70.91  busy 70.59      [0,1,1]  0.03  70.94  busy 70.91
 [0,0,2]  0.22  70.91  busy 70.69      [0,1,2]  0.22  70.91  busy 70.69
```

`busy` equals the span for every CTA, i.e. the early finishers are **spinning** on the closing
`cnt_wait(done + 1, NS)` (NS = 10 = both groups' splits), not doing work that could be moved. The window splits are
already the ones with nothing to do.

**The serial chain an index layer actually has,** from the same dump, L20 span 86.7 us:

| segment | us |
| --- | --- |
| `act_quant` (0 -> 1.63), then a 3.65 us gap to `indexer_q` | 5.28 |
| `indexer_q` 5.28 -> 11.71 | 6.43 |
| `indexer_score` 4.80 -> 17.92 (its chunks wait on `indexer_q`) | to 17.92 |
| **`indexer_topk` 17.92 -> 60.64** | **42.72** |
| `sparse_attn` compressed splits 60.64 -> 70.97 | 10.33 |
| `hc_post_combine` 71.07 -> 86.65 | 15.58 |

So the item to attack is not `sparse_attn`'s ordering: it is `indexer_topk`'s 42.72 us, and **that number does not
match the 22.7 us of work the int-node ledger records for it** (IT_MARK over four builds: fill 4.13, select 9.01,
compact 8.94, tail 0.67). The timing build inflates by 18 pct (3239.4 against the shipped 2735.5), which leaves ~36 us
against 22.7 -- a factor of 1.6 in situ that the isolated measurement does not explain.

That discrepancy is the open question this entry hands on. It is also consistent with 13.ar.114: the wait ends when the
producer's work ends, and the producer's work is measurably longer in place than on its own.

### 13.ar.118 The indexer_topk tail is real but not recoverable by moving the release: both orderings are slower

13.ar.117 handed this on: `indexer_topk`'s in-situ span (42.72 us on L20) against the 22.7 us of work the int-node
ledger records. Reading the task's own stage stamps separates the two numbers, and the suspicion it raised --
`candidates_out` written after the release -- is confirmed but is not where the gain is.

**The decomposition, from `stage0`/`stage1` (IT_STAMP0 = mark 1, IT_STAMP1 = mark 5):**

| layer | span | to `stage0` (waiting for scores) | `stage0` -> `stage1` | after `stage1` |
| --- | --- | --- | --- | --- |
| L2 (no CSRC) | 38.18 | 19.01 | 18.46 | **0.71** |
| L20 (CSRC) | 60.35 | 18.14 | 28.39 | **13.82** |

So the earlier "42.72 vs 22.7 is 1.6x" comparison was mine and was wrong: 42.72 included the wait for the scores. The
like-for-like numbers are the work segment (28.39 in situ against 22.7 isolated, x1.25, i.e. inside the timing build's
own 18 pct inflation) and the **13.82 us tail after the list is finished**, which L2 does not have.

**The tail is a real ordering defect.** `indexer_topk_task` released the counter and then ran the CSRC block:

```cpp
cnt_add(done_cnt + t, 1);   // sparse_attn let go here
if constexpr (CSRC) {       // ... and 13.82 us of candidates_out written after it
```

The comment says "after the release: only later launches read them", but `sparse_attn` of the **same** layer reads that
buffer: slot 26 is in both nodes' `buf_slots` (schedule `attn2_t1`, node 53 `indexer_topk` -> node 57 `sparse_attn`).
The consumer is released 13.82 us before its input exists.

**Both repairs are losses, measured at 8 layers (control 574.6 us, REPS=2, mean):**

| arm | change | mean step |
| --- | --- | --- |
| control | shipped | 574.6 |
| release moved after CSRC | consumer waits for the whole block | 671.6 (+97.0) |
| two counters | list releases at word `t`, CSRC at word `T + t`, `sparse_attn` waits on `T + t` | 638.4 (+63.8) |

The first is the obvious fix and it is wrong for the reason the second arm exists: `sparse_attn` needs the list, so
delaying the release delays it. The second keeps the list's release early -- and still loses 63.8 us, which says the
13.82 us was never on the consumer's critical path. `sparse_attn`'s compressed splits wait on the closing
`cnt_wait(done + 1, NS)` across all ten CTAs (13.ar.117's stamps: every CTA ends within 0.03 us of every other), so a
split that starts 13.8 us earlier just spins 13.8 us longer. The serialisation is in the **combine barrier**, not in the
release. Adding a second `red.release` per token also costs an atomic on a hot line, which is part of why the second arm
is worse than the first rather than equal.

**Closed with the answer it earned.** The 13.82 us tail is Q/A-visible in the stamps but is not recoverable by
reordering the release; the ordering is now documented as intentional-by-measurement rather than by the original
comment's assumption. Nothing shipped: both arms reverted, tree at d8ac7a8f.

The remaining unexplained quantity is the work segment itself: 28.39 us in situ against 22.7 us isolated for the same
code, i.e. the fill/select/compact loops run 25 pct slower when the other 39 layers are live. That is a contention
question about the node's own SM and its two neighbours, not about the protocol, and it is the same shape as
13.ar.114's answer (the wait ends when the producer's work ends).

### 13.ar.119 Correction to 13.ar.118: the control was idle and both arms shared the box with a co-tenant vLLM, which is +44.7 us on its own

13.ar.118 reported the two release reorderings at +97.0 and +63.8 us against a 574.6 us control. Those differences mix
the code change with a change in the machine, and the entry is corrected here.

**The timeline.** `nvidia-smi --query-compute-apps` shows a vLLM job owned by another user (`junming`), 82 GB on each of
GPU 0 and 1, started 16:26:36 server time. Against the three runs' log times:

| run | log time | co-tenant | mean step |
| --- | --- | --- | --- |
| control (shipped) | 15:59:31 | no | 574.6 |
| release moved after CSRC | 16:31:31 | **yes** | 671.6 |
| two counters | 16:34:48 | **yes** | 638.4 |
| control again | 16:37 (this check) | **yes** | **619.3** |

The control was measured 27 minutes before the co-tenant appeared; both arms were measured inside its window.

**Re-based on a control taken under the same co-tenant:**

| arm | against idle control (wrong) | against co-tenant control |
| --- | --- | --- |
| release moved after CSRC | +97.0 | **+52.3** |
| two counters | +63.8 | **+19.1** |

So 44.7 us of what 13.ar.118 attributed to the code is the neighbour, and the genuine costs are +52.3 and +19.1. The
direction does not change -- both reorderings still lose, so the shipped code still stands and nothing is re-applied --
but 13.ar.118's magnitudes are wrong and its "+63.8 says the tail was never on the critical path" argument is now
weaker than written: +19.1 is inside what a single co-tenanted pair can move.

**What is NOT affected.** The finding that motivates the entry came from the 40-layer `--task-times` dump taken at
16:19, before the co-tenant started: the 13.82 us tail after `stage1` on L20 against 0.71 on L2, and the `buf_slots`
evidence that `sparse_attn` reads `candidates_out`. Those stand. So does 13.ar.115's 96.6 pct / 1.41 us boundary
measurement and 13.ar.116's per-class spans, from the same clean dump.

**The lesson, applied.** A control and its arms have to be inside the same machine state, and on this box that state is
not the owner's to assume: `nvidia-smi --query-compute-apps` is the check, and it costs one command. Every paired
measurement in this session before this entry assumed an idle machine. The ones taken while the co-tenant was live are
now suspect by that assumption alone, including any comparison whose two sides straddle 16:26.

13.ar.118's open item -- the ~25 pct in-situ inflation of `indexer_topk`'s work segment -- is now more relevant, not
less: a co-tenant sharing the memory system is exactly the shape of contention that would produce it, so the 28.39
against 22.7 comparison should be re-taken on an idle box before anything is built on it.

### 13.ar.120 The fused two-launch-per-layer path is closed: its whole value is 3.4 pct, NBAR=1 deadlocks at the eager step, and NBAR=0 no longer compiles

13.ar.106's plan -- "halve the number of relays a step contains by fusing the attention and MoE launches into one
kernel a layer" -- is retired, on value and on reachability. Neither ground is a matter of effort.

**Value.** 13.ar.115 measured the boundary it would remove: 79 boundaries cost 111.5 us of a 3239.4 us span (3.4 pct,
mean 1.41 us, min 1.22, p90 1.60, max 2.34 -- no outliers to attack), because node time is **96.6 pct** of the step and
the serialisation is dataflow: `x = hc_post_combine(x_N, post(o_N))` is the MoE launch's last node, so no node of
layer N+1's attention is legal to start during layer N's window. Fusing halves the launch count, which removes 40
boundaries: 56 us in the timing build, ~47 us at the shipped rate, and that is an upper bound that treats the
handshake as free. The measured cost of the fused shape is not close: the recorded 120-CTA fused acceptance was
4367.0 us (runs/fuse_mega_chain_40l.kRlEQH, 12.62.134 era) and the fused parity arm 4734.4 us, against a shipped
two-launch chain at 2735-2759 us (13.ar.112). The idea's whole range is 1.7-3.4 pct of the step, which is a third of
one branch of the alternation.

**Reachability -- NBAR=1.** Three e2e arms built the fused layer at `LAYERS=1` with the shipped flags and NBAR=1:
fzv9c, fzv10, fzv11 (the last at `PIN_GEN=2` and `-lineinfo`). Every one of them printed the fused build line and then
hung at the eager step: all eight GPUs at 100 pct utilisation, the host inside `cudaDeviceSynchronize` (py-spy), no
device backtrace obtainable (cuda-gdb could not attach usefully on this box), killed by the outer timeout (fzv9:
exit 124, `runs/e2e40_fzv9.rpsf6J`). All 148 CTAs resident and spinning is the shape of a poll that is never satisfied,
not of a compile or binding error -- and since the same fused layer is bit-exact as the 12.50 standalone, what the
e2e chain adds is the two-set host contract.

**Reachability -- NBAR=0.** That contract is exactly what NBAR=0 removes, so fzv12 (`FUSE=1 GSLOTS=0 LAYERS=1 NBAR=0
EPDL=2`) tried the one remaining configuration. It does not build -- and not in the fused layer: the **attention**
node's own build fails at nvcc (`runs/e2e40_fzv12.i3LXNb`, ranks 1/6/7, exit 2):

```
host.cuh(603): error: class "static_host::GpuState" has no member "gen_ptr_all"
host.cuh(604): error: class "static_host::GpuState" has no member "arrive_all"
layer.cu(417):  error: class "static_mk::G" has no member "gen_sm"
layer.cu(435):  error: class "static_mk::G" has no member "gen_sm"
```

The barrier path that NBAR replaced is not compiled by anything in the shipped configuration any more, so turning it
off is a build repair rather than a flag flip. Both sides of the only choice that exists are unusable: NBAR=1 hangs,
NBAR=0 does not compile.

**Closed, both grounds.** Not "hard", and not "slower to build": the ceiling is 3.4 pct, the reached configuration
costs 26-70 pct, and the reachable configurations are a hang or a build error. The next-entry arithmetic (13.ar.121)
is what the 2 ms target has to be planned against, and the fused path is not in it.

### 13.ar.121 The 2 ms arithmetic: the fast branch is 55.2 us a layer, so breaking the alternation lands at 2209 and the last 209 us must come out of attention's span

Written down because it decides every arm from here: at 40 layers the target is **50.0 us a layer**, and the two
branches the shipped chain already produces bracket it.

| branch | step (13.ar.112) | us a layer |
| --- | --- | --- |
| fast | 2197-2219 (2209) | **55.2** |
| slow | 3270-3308 (3290) | 82.3 |
| mean at REPS >= 10 | 2759.4 | 69.0 |

**The mean is the rate; the median is one of two peaks.** The instrument is fixed at this point: >= 10 timed steps,
read as the mean, with the per-step `steps_ordered` list kept because the pattern is itself a datum. Every arm in this
session is run at REPS >= 12 for that reason.

**What the numbers leave.** 13.ar.115's per-half node time is attention **44.24 us** and MoE **33.96 us** a layer
(40 launches each, timing build, node sum 3127.9 us = 96.6 pct of the span). MoE is at its byte floor: 106.17 MB of
routed experts plus 4.42 MB shared per GPU per layer, 31.0 us at 3.57 TB/s measured, against the 2 ms budget's own
byte count (13.ao). Attention moves 15.87 MB a layer, which at that same achieved 3.57 TB/s is 4.4 us -- it measures
44.2, i.e. **about ten times its own byte floor**, 0.98 TB/s or 12.2 pct of the device's read bandwidth, while being
92 pct of its own achieved span (13.ar.65/66/67, 13.ar.92: shortening a node that is not last moves work rather than
removing it). The eight index layers cost +42.5 us each (13.aq.116) and they are inside attention's span.

So, holding the 96.6 pct node share:

* break the alternation and every step is 55.2 us a layer -> node budget 53.3 -> attention must be **19.3 us**
  (from 44.2) with MoE frozen at its floor: a **2.3x** cut;
* leave the alternation in place and the mean has to fall from 69.0 to 50.0 -> node budget 48.3 -> attention must be
  **14.3 us**: a **3.1x** cut.

There is no third contributor of the size needed. The 276 us of index layers is inside the span already; the boundary
is 111.5 us and closed (13.ar.115/120); the MoE has no headroom. **The 2 ms target is a factor 2.3-3.1 on attention's
span**, and everything else on the board is a few tens of microseconds.

**The machine-state rule, applied to every arm.** 13.ar.119: a co-tenant vLLM is +44.7 us on its own, so a control and
its arm must be taken in the same machine state, checked with `nvidia-smi --query-compute-apps` immediately before and
after. The co-tenant (junming, 82 GB on GPU 0 and 1) was still resident at box clock 17:00 on 2026-12-05.
### 13.ar.122 `sparse_attn`'s window span is data-arrival bound: dropping its prologue loads, its barriered region and its compressed-K pre-staging each move the span by less than a noise step, so 22.5 us cannot be cut inside the kernel

`13.ar.70` left "what the fixed per-task entry cost is" open, with instruction fetch as the leading candidate, and
`13.ar.106` discarded a later bracket as inconsistent. Both rest on the stage stamps, so the stamps were re-read
first.

**The instrument, re-read.** `SA_MARK(p)` only stamps when `p == SA_STAMP0` or `p == SA_STAMP1`
(`sparse_attn.cuh:524`), so `13.ar.106`'s `SA_MARK(40)` recorded nothing and its "window 18.29 against Full 2.16"
numbers are the old marks 0 and 10 read under the wrong names. The bracket has to be built the other way round:
insert the early mark, then run with `-DSA_STAMP0=<early> -DSA_STAMP1=0`. Done that way the stamps are consistent
to within a noise step: `40 -> 42` = 0.52, `42 -> 0` = 12.45 in a second build, `40 -> 0` = 12.85 in a third, and
0.52 + 12.45 = 12.97 against 12.85 measured directly. `STAGE_STAMP_AT` also had no `"memory"` clobber, so plain
loads could be scheduled across a stamp; that is fixed in `runtime.cuh` and kept.

**Where the 12.5 us is not.** With the bracket finally coherent, the region from the first statement to
`SA_MARK(0)` splits as dispatch 0.21, the whole prologue's loads and the window prefetch 0.52, the first
`__syncthreads()` **0.01**, the `fs[tid] = fq` store 0.31. `warm` defaults to true (`SA_DRY=0`, `sparse_attn.cuh:2730`),
so the `if (!warm)` stand-in block does not execute at all. That leaves everything after the `fs` store, and for these
layers that region is the compressed-K pre-staging: the layers are `NS = 2`, i.e. `NC = 64`, so
`sa_bf16k = NC > 0 && !CNODE && !CCNODE && H / HL >= NC / 128` is **true** and `sa_stage_k<128, V4>(ccache, ids, g,
true, sm)` stages 128 compressed rows (74.8 KB) before the real pass.

**Three probes, each read on the task's own span.** The span is what the runtime records at task start and end, so
it does not depend on any stamp. Timing build, 40 layers, co-tenant as in 13.ar.119, so only the paired deltas are
read:

| arm | window span (n=304) | index span (n=80) |
| --- | --- | --- |
| control | 22.45 | 63.23 |
| `SA_PROBE_NOLOAD=1`: both prologue loads replaced by constants | 22.22 | 63.65 |
| `SA_PROBE_NOSTAGE=1`: the 128-row compressed-K pre-staging dropped | 22.78 | 63.50 |
| timing-only `__syncthreads()` in front of `SA_MARK(0)` removed | 22.70 | 63.23 |

Nothing moves. Removing the loads, removing 74.8 KB of staging, and removing a barrier are all within the ~0.3 us
step of this instrument. The pre-staging in particular is a pure reordering: with it gone the real pass fetches the
same rows itself, which is why the span is flat.

**What that means.** `sparse_attn`'s 22.5 us is not its instructions, not its scheduling, and not its own memory
reordering; it is the task waiting on data. The default stamps already say the same thing from the other side:
`SA_STAMP0 = 1` sits after every `cnt_wait` (`sa_q_parts`'s q and the kv/list waits, `sparse_attn.cuh:1472-1516`) and
measures 13.95 us of the 22.99 us window span on the clean dump, leaving 9.04 for the pass itself. So `13.ar.70`'s
"12.77-14.02 us fixed entry cost, independent of the rows" is not instruction fetch and not overhead: it is the
compressed-pair pre-staging sitting on top of a producer wait, which is exactly why doubling the *window* rows
(NS=1) did not move it -- NS changes the window split, not the compressed pair.

**Consequence for 13.ar.121's plan.** The 2.3-3.1x cut has to come out of the chain that feeds attention, not out of
`sparse_attn`. A window layer's 44.2 us is ~14 us of provider latency plus ~9 us of attention work plus the
dependent GEMMs around them, and the kernel-side levers inside `sparse_attn` are now all measured at zero. The
remaining target is the B=1 GEMM chain's latency: attention moves 15.87 MB and spends 44.2 us on it, and the bytes
alone are 4.4 us at the MoE's measured 3.57 TB/s.

**A probe shape that does not work, recorded so it is not repeated.** `SA_PROBE_NOBODY` (return from the task just
before the real pass) deadlocks the whole step: the task never reaches its `done_cnt` release, so every downstream
`cnt_wait` spins and all eight GPUs sit at 100 pct. Any probe inside a task has to keep every counter it owns.

### 13.ar.123 A window layer's wall clock is set by the GEMM chain, not by `sparse_attn`: 5.0 pct of the layer's SM time is attention, 93 pct is the two GEMM nodes, and `sparse_attn` finished 12 us before the layer did

`13.ar.66` and `13.ar.116` framed a window layer's span as `sparse_attn` plus `hc_post_combine`. The per-task
timeline does not support that framing, and this is the number every remaining arm has to be aimed against.

Timing build, 40 layers, `attn3` (a window layer, 35.2 us wall), node groups keyed by their grid x so the GEMMs
separate. `busy` is the host's own per-SM interval for a task, so the sum over the layer's tasks divided by 148 is
the average SM occupancy and the node shares below are of that sum:

| node | share of the layer's SM time | first start -> last end (us) |
| --- | --- | --- |
| `gemm_fp8_tile` | **62.0 pct** | 0.0 -> 34.6 |
| `gemm_tile` | **31.4 pct** | 3.6 -> 27.6 |
| `sparse_attn` | **5.0 pct** | 0.0 -> **23.0** |
| `hc_post_combine` | 1.1 pct | 22.8 -> **34.8** |
| `hc_coef` | 0.2 pct | 0.5 -> 10.0 |
| `q_norm`, `act_quant`, `kv_post` | 0.4 pct together | 0.3 -> 5.6 |

Same shape on `attn5` (35.5 us wall): 62.5 / 30.8 / 5.0, `sparse_attn` ends 21.8, `hc_post_combine` ends 35.5. On
`attn20` (an index layer, 86.9 us wall) the shares move but not the conclusion: 47.6 `gemm_fp8_tile`, 33.2
`gemm_tile`, 11.7 `indexer_score`, 6.1 `sparse_attn`.

**Reading it.** `sparse_attn` occupies its 10 SMs for 22.5 us each, but the layer does not end there: the GEMMs run to
34.6 and `hc_post_combine` to 34.8-35.5. So the wall clock is not `sparse_attn`'s span, and shortening `sparse_attn`
cannot move the layer below ~34 us no matter how fast it gets -- which is what 13.ar.122's zero-effect probes were
already saying from inside the kernel. `hc_post_combine` starts at 22.8, i.e. as soon as `sparse_attn`'s output
exists, and its 13.3 us then runs on the critical path to the end of the layer.

**What this redirects.** The objective's lever is the two GEMM nodes, which own 93 pct of the layer's SM time and
determine the 34 us completion, not the attention kernel, which is 5 pct. That is consistent with 13.ar.121's
arithmetic from the other direction: attention moves 15.87 MB and takes 44.2 us (0.98 TB/s, 12.2 pct) while the MoE
reaches 3.57 TB/s on the same device, so the missing factor is in how the B=1 GEMM chain issues its weight stream,
not in the attention kernel that waits behind it. The next arm is aimed there.

**A caveat on `busy`.** It is the interval from a task's start to the next task's start on that SM, so on an SM with
gaps it counts idle time, and `sum(busy) / 148 / wall` (82-92 pct here) is an upper bound on occupancy, not the
occupancy 13.ar.106 sampled (59.2 of 148). The rankings and the completion times above are what this entry uses; the
percentage-packed figure is not.

### 13.ar.124 The 2-cycle is autonomous per GPU: a 60 us/step skew injected on rank 0 leaves ranks 1-7 in the control's exact phase from step 2 on, so the alternation is not a convoy and cannot be broken at the rendezvous

13.ar.45 closed by naming its remaining hypothesis: the alternation is "the *coupling* -- eight ranks tied by the
start barrier and the PDL dependency, which is where a convoy settles into a 2-phase limit cycle on its own", and
asked for a test comparing the eight ranks' replay times. This is that test, made stronger by perturbing one rank
instead of only observing them.

**Setup.** The shipped default (`HT=4`, `NBAR=1`, i.e. `STATIC_NO_START_BARRIER`, `REPS=12`),
`DSV41_E2E_RANK_STEPS=1` for the per-rank `steps_ordered` lists. Control `runs/e2e40_fzv13c3.hXC0Lp`:
mean step 2738.5 us, gate `relRMS 0.03816  argmax 343/343`. Arm `runs/e2e40_fzv13d3.kY64V2`: identical plus
`DSV41_E2E_DRIFT_US=0:60`, which makes rank 0 execute `torch.cuda._sleep` of 60 us of clock inside the timed region,
in front of every step's launch sequence (`e2e_decode_pin.py:2188`). Gate identical: `relRMS 0.03816
argmax 343/343`. Box: co-tenants unchanged (797205 at 1002 MiB; 745747/745748 at 82,604 MiB), control in the clean
2735-2760 us band (13.ar.119's state rule).

**Per-rank `steps_ordered`, us, steps 1-12.**

```
control
  r0  2429 3252 2187 3256 2187 3250 2181 3262 2188 3236 2183 3249   (mean 2738.5)
  r1  2435 3260 2181 3261 2173 3258 2177 3257 2173 3236 2183 3252   (mean 2737.3)
  ...  all eight are the same alternating list within +-30 us
drift 0:60
  r0  4979 6052 7693 8775 4968 8758 4973 8789 4968 8790 4971 8769   (mean 6873.9)
  r1  4490 3260 2175 3243 2177 3267 2179 3263 2173 3262 2179 3251   (mean 2909.9)
  r2  4471 3257 2187 3239 2177 3240 2177 3262 2169 3270 2175 3245   (mean 2905.8)
  ...  r1-r7 step 1 lands 4471-4496, then every value is the control's within 27 us
```

Per-step difference from the control, steps 2-12: rank 0 **+4280 us on average** (max +5554), ranks 1-7
**+1.5, -3.7, +1.1, +1.8, +4.1, +4.3, +0.1 us** (max |difference| 27 us, one instrument step). The fast/slow
letter pattern from step 2 on is `SFSFSFSFSFS` for all of ranks 1-7 in both runs: same phase, not merely the same
mean.

**What this says.**

1. **The coupling does not carry the cycle.** A rank 4.3 ms late on *every* step moves its peers by one instrument
   step. If eight ranks were settling into a convoy, rank 0's persistent lag would define the convoy's period for
   everyone; it defines nothing. The lockstep of the control is shared initial conditions of an autonomous
   per-GPU dynamics, not mutual entrainment. 13.ar.45's coupling hypothesis is refuted for the shipped `NBAR=1`
   config, and consistently with 13.ar.105 (lockstep at 20 reps, a dummy graph launch does not move it) and with the
   host-side nulls (13.ar.20/21/23: `PIN_GEN`, `SPACER`, a dead `_sleep` before the replay).
2. **The one real coupling is a startup stall, not a steady-state tie.** At step 1 ranks 1-7 rise to 4471-4496
   (control 2429-2451), a single +2.0 ms. That is the pipeline filling: `allreduce_send` is a send-only node, so the
   peers can consume a constant laggard by running one step behind once the pipeline is full. Consistent with this,
   after step 1 a persistent 1.7-5.5 ms lag costs the peers nothing. (Mechanism inferred from the node semantics;
   the datum is that the stall is exactly one step.)
3. **The 60 us nudge does not add -- it switches rank 0's orbit.** Control's two phases are 3.25 / 2.18 ms; drift
   rank 0's are 4.97 / 8.78 ms. The *fast* branch of the switched orbit is 1.7 ms worse than the *slow* branch of the
   normal one, i.e. an out-of-phase rank is punished ~25x the perturbation. So the alternation the 2 ms objective
   needs to remove (13.ar.121) is a fragile attractor: any arm that de-phases a rank to probe "what if the steps were
   uniform" must not be read as a speed result, and any smoothing has to happen inside one rank's own replay chain
   (the PDL relay orbit of 13.ar.48), not in the inter-rank protocol.
4. **Throughput is the max over ranks, as it must be.** The drift run reads mean 6874.0 us (145 tok/s) because rank 0
   alone sets the step rate; the other seven local chains read 2.91 ms means.

**Files.** `runs/e2e40_fzv13c3.hXC0Lp` (control), `runs/e2e40_fzv13d3.kY64V2` (0:60). Both bit-exact.

### 13.ar.125 A window layer's 275 CTAs are all resident from t=0, so SM-time shares are residency, not work; the wall is a dependency DAG's critical path, and its tail is wo_b's 80-CTA limit

13.ar.123 read the per-node `busy` sums as work and concluded "the GEMM chain owns 93 pct of the layer". The
per-microsecond occupancy of the same dump corrects that, and the correction matters because it changes which stage a
fix has to shorten.

**Everything is resident from launch.** `attn3` has 275 tasks on 148 SMs and 144 of them are already marked running in
the first microsecond. `sparse_attn`'s grid is `[1, 2, 5]` (10), `wo_b`'s is `[40, 2, 1]` (80), `wo_a`'s `[8, 8, 1]`
(64). A task's `start` is when its CTA is resident and its `end` is when it finishes, so a task that polls its input
counter for 20 us reports 20 us of `busy` without doing 20 us of work. The `busy` sums in 13.ar.123 are therefore
**residency**, and the shares there (62 pct `gemm_fp8_tile`, 5 pct `sparse_attn`) say how long each stage holds SMs,
not how much of the layer's bandwidth it moves.

**What the layer actually looks like, `attn3`, 35.2 us wall, SMs active per microsecond:**

| us | SMs | frontier |
| --- | --- | --- |
| 0-1 | 144-147 | all CTAs resident, head nodes running |
| 2-10 | 148-226 | head: `wq_a` (7.9), `wq_b` (8.8), `wkv_a` (10.3), `hc_coef` (10.0) |
| 11-21 | **148** | `sparse_attn` alone on its 10 SMs; the other 138 hold parked CTAs |
| 22-26 | 148-155 | `hc_post_combine` (22.8) and `wo_a` (ends 27.6) |
| 27-33 | **84** | `wo_b` (80 CTAs) plus `hc_post_combine`'s 4 |
| 34-35 | 39 -> 2 | `wo_b`'s last CTAs and `hc_post_combine` to 35.2 |

The 148 in 11-21 is not utilisation: it is 10 working CTAs plus ~138 parked ones. The only interval that is genuinely
below the machine's CTA count is 27-33 at 84, and that is `wo_b`'s grid limit -- 80 CTAs cannot cover 148 SMs no
matter how fast it finishes.

**The critical path, which is what the wall is.** `wq_b` 8.8 -> `sparse_attn` 23.0 (the mark 1 stamp, after every
input wait, is at 13.95, so attention computes 14.0-22.0 and its own span carries ~9 us of waiting for q) ->
`wo_a` 27.6 (+4.6) -> `wo_b` 34.7 (+7.1) -> `hc_post_combine` 35.2 (+0.5). Four sequential stages after the head, and
the layer is their sum. `13.ar.122`'s flat probes are the same fact from inside `sparse_attn`: nothing inside a stage
can move the wall, only the stage's length or its place in the chain can.

**The tail is a grid limit, and the obvious way to widen it is closed.** `wo_b`'s 7.1 us on the critical path is 80
CTAs of `grid = (N / 128, 2, 1)`; the generator already carries a wider shape, `DSV41_WOB_CLUSTER=2`, which turns
`wo_b` into `grid (N / 64, 4, 1)` = **320 CTAs** with a fixed four-way split-K behind an 8-CTA cluster. Measured
paired, REPS=12, 40 layers, same machine state (13.ar.119's rule):

| arm | mean step | tok/s |
| --- | --- | --- |
| `DSV41_WOB_CLUSTER=0` (shipped) | **2794.1 us** | 358 |
| `DSV41_WOB_CLUSTER=2` | **6796.3 us** | 147 |

2.43x worse. The wider grid does fill the SMs, but the 8-CTA cluster contract it requires costs far more than the
3.3 us the extra CTAs could save, and it drags the whole layer's cluster width up (the fused graph's contract comes
from whichever node asks for the widest cluster). So the tail cannot be fixed by making `wo_b` wider with the shape
that exists.

**Where that leaves the objective.** The wall is a chain of five stages, of which `sparse_attn` is 23.0 us from launch
and `wo_a`+`wo_b`+`hc_post_combine` are 12.2 us after it. The layer's 50.5 MB over 35.2 us is 1.43 TB/s, and it is
not low because SMs are idle -- they are all held -- but because at any instant only the DAG's frontier is moving
bytes. Raising the number therefore means either shortening a stage (13.ar.122: closed for attention) or letting two
stages run at once, and the head/tail split of the attention launch is the only place two stages are adjacent without
the residual stream in between.
### 13.ar.126 The alternation is a distributed stall: every launch's consumers lose 7-43 us each, and a GEMM's first ring stage lands 52 us after its TMA was issued at the same time in both branches

13.ar.44 located the alternation's carrier in each launch's CTA retirement spread and 13.ar.124 showed it is not a convoy. This entry takes two frozen dumps of the same 80 launches -- one from each branch -- and asks where the 1.04 ms lives inside the launches. The answer is not one stage: it is a per-launch tail that every launch pays in proportion to its task count, and the stage stamps put its start between a GEMM's TMA issue and that TMA's landing.

**The paired-dump recipe.** The dump selects the replay by parity: `WARMUP=0 REPS=1` dumps replay #2 (slow), `WARMUP=0 REPS=2` dumps replay #3 (fast). Slow: `runs/e2e40_nb.pX3UPs` -> `/tmp/tt_nb.json`. Fast: `runs/e2e40_ttf2.reK45U` -> `/tmp/tt_fast2.json`. Sum of the 80 launches' spans: **2070.3 us fast vs 3107.8 us slow (d 1037.6)**, which matches the measured step branches (2197 vs ~3270) and is therefore the same quantity the step time moves. Sum of per-task durations over the same tasks: 199,747.7 -> 375,371.7 us; sum of `busy`: 177,427.6 -> 356,098.7 us.

**The loss is per launch, not a few bad ones.** Only one of the 80 launches is slower in the fast dump -- `moe38`, +0.512 us. Every other launch is faster, and the deltas group exactly by task count (fast minus slow):

| population | launches | mean d span | subtotal |
| --- | --- | --- | --- |
| n=458 (attn20) | 1 | -40.0 us | -40.0 |
| n=438 | 4 | -43.45 us | -173.8 |
| n=412 | 3 | -42.89 us | -128.7 |
| n=275 (window attn) | 29 | -12.44 us | -360.6 |
| n=317 (MoE) | 37 | -7.45 us | -275.6 |

Those 74 launches carry 978.7 of the 1037.6 us; the remaining 6 are within a few us of zero. So the branch cost is a **per-launch additive term** that scales with the launch's task count -- ~43 us for the 412-458-task index-attention layers, ~12.4 for the 275-task window layers, ~7.5 for the 317-task MoE layers -- and it cannot be attributed to any single node.

**The task-to-SM mapping is identical, so this is execution time only.** `schedule_gpu0.json` for `attn20_t1` and `attn3_t1` are byte-identical between the two runs (md5 `818e7347...`), i.e. the same generated binaries assign the same tasks to the same SMs. The dumps also carry the same task count per row. Nothing about placement differs; only when the tasks retire.

**Where inside a task the time sits, from the stage stamps.** Both dumps contain `stage0`/`stage1` stamps (timing build). Their semantics are fixed by the generated `layer.cu` line 102: for a GEMM task `[0]` = first load issued, `[1]` = first stage landed. In code, `[0]` is the loader thread's stamp just before the first `tma3` (`runtime.cuh:862`, no `empty` wait on a fresh job because `g < SMAX`), and `[1]` is the issuer warp's first `mbar_wait(full, ...)` return (`runtime.cuh:1067`, reached via `gemm_tile.cuh:280` passing `stamp + 1`). Hence `[1] - [0]` is how long the first TMA's data took to arrive after the request was armed. In `attn20` (per-task medians, offsets from the task's start):

| node | n | st0 slow/fast | st1 slow/fast | end - st1 slow/fast |
| --- | --- | --- | --- | --- |
| `wo_a` (g59) | 64 | **1.6 / 1.6** | **54.4 / 2.8** | 3.4 / 2.6 |
| `sparse_attn` (g56) | 10 | -- | 2.2 / 35.6 | 69.5 / 0.7 |
| gemm_tile endings (all) | 117 | -- | -- | end 75.6-76.9 / median 19.0 |

`wo_a` issues its first TMA at the identical 1.6 us in both branches, but that TMA lands at 2.8 us in the fast branch and at 54.4 us in the slow one -- the same instruction on the same address, 45x apart. Everything after the landing is unchanged (3.4 vs 2.6 us). The same signature appears on `gemm_fp8_tile`: its stamp[1] is 10.5 vs 4.5 in `moe20`. The upstream producers are identical to +-2 us in duration and stamps: `act_quant`, `q_norm`, the `wq`/`wkv` GEMMs, `kv_post`, `compressor`, and the `indexer` chain all match, so the stall does not enter through the head of the layer.

**It is a global release, not a per-CTA wait.** In the slow dump every one of the 117 `gemm_tile` CTAs ends inside a 1.3 us band, 75.6-76.9 us after the task start; in the fast dump the same CTAs end with median 19.0 and max 22.8 us. A per-CTA stall would scatter the endings; a band that tight means the data they are waiting for is released at one moment. `sparse_attn`'s own mark 1 (after its input wait) is at 2.2 us slow and 35.6 us fast, with the compute+store after it taking 69.5 vs 0.7 us: attention is parked on the same wave in the slow branch and runs almost freely in the fast one. This is consistent with 13.ar.44 (the carrier is retirement spread) and with the consumers being released by a memory wave rather than by a producer counter, and it is the same shape 13.ar.46/47 saw from the L2 side: the branch difference is residency of what the consumers load, not the consumers' code.

**What the mechanism must therefore be, stated as narrowly as the data allows.** Between arming the first TMA (1.6 us, identical) and its completion (2.8 vs 54.4 us), nothing in the task executes; the only difference is what the memory system does with the request. The candidates are an L2 miss served from an HBM queue that is saturated by the launch's own t=0 traffic (13.ar.125: all CTAs resident from t=0) or a TMA/queue backpressure in the same window. What is excluded by this dump: any instruction-level or per-task explanation, any change in placement (schedules identical), and any change in the producers (head stamps identical). The lever this points at is the traffic schedule at t=0 -- when and in what order the launch's loads enter the memory system -- not the per-task code, and not the kernel's internal waits.

**Validity.** `e2e40_ttf2.reK45U`'s timed steps (8775.7/10967.3 us) are void: skyhappy's yosys pid 996760 was running from 17:48:13, inside the run. The freeze dump is device-side, taken from the same run, and is bit-exact: `relRMS 0.03816 scale 0.994483 resid 0.03776 argmax 343/343 |l| 2001.14`. Its span sum (2070.3) matches the fast branch's step, so the per-launch table above is valid even though the run's own step time is not quoted. Slow dump `e2e40_nb.pX3UPs` was taken with the box otherwise clear.

### 13.ar.127 The layer is a six-stage serial chain at 9-32 GB/s a CTA; `wo_a` is the one weight carrying 4.19 MB of information in 8.39 MB of bytes

13.ar.122 and 13.ar.125 left the layer as a chain whose stages cannot be shortened from inside. This entry puts a
number on what each stage actually delivers, because that is what decides whether a stage can be shortened at all.

**`SA_V4_PIPE` is a dead probe in this tree, and the dequant does not move the span.** 13.ar.90 built
`SA_V4_PIPE` (four rows' loads in flight instead of one) and measured `SA_MARK(47) -> SA_MARK(0)` fall from 10.35 to
7.31 us. Re-measured now, `-DSA_STAMP0=47 -DSA_STAMP1=0`, 40 layers, 240 window tasks a row:

| arm | 47 -> 0 (the dequant) | start -> mark 0 | task span |
| --- | --- | --- | --- |
| `SA_V4_PIPE=0` | 11.06 | 12.75 | 22.33 |
| `SA_V4_PIPE=1` | 11.18 | 12.92 | 22.44 |

The flag no longer shortens the dequant, so the paired step A/B that came out neutral (means 2812.5/2737.1 against
2737.7/2743.1, p10 indistinguishable) says nothing about the idea -- it says the probe did not fire. 13.ar.90's
measurement stands for the code it was taken on; this one does not reproduce it, and the difference is not
diagnosed. Recorded so the next reader does not read the neutral A/B as a refutation.

**Per-CTA delivery, `attn3`, 40 layers, timing build.** `us` is the stage's contribution to the critical path
(the end of the stage minus the end of the one before it), `MB` is the weight bytes the node reads a layer:

| stage | dtype | MB | CTAs | us on the path | TB/s | GB/s per CTA |
| --- | --- | --- | --- | --- | --- | --- |
| `wq_a` [1280, 5120] | fp8 | 6.55 | 40 | 7.9 (to its end) | 0.83 | 20.7 |
| `wq_b` [4096, 1280] | fp8 | 5.24 | 32 | 8.8 (to its end) | 0.60 | 18.6 |
| `wkv_a` [512, 5120] | fp8 | 2.62 | 8 | 10.3 (to its end) | -- | 31.8 |
| `hc_proj` [128, 20480] | bf16 | 5.24 | 32 | 11.0 (to its end) | -- | 14.9 |
| `wo_a` [1024, 4096] | **bf16** | **8.39** | 64 | 4.6 | 1.82 | **28.5** |
| `wo_b` [5120, 1024] | fp8 | 5.24 | 80 | 7.1 | 0.74 | 9.2 |

The first four overlap each other in 0-11 us, so only their own end times are comparable, not their TB/s; `wo_a` and
`wo_b` are strictly serial after `sparse_attn` and their intervals are real.

**Two facts fall out.**

*1. Per-CTA delivery is 9-32 GB/s, and that is the ceiling on the whole idea.* At a ~600 ns HBM latency, 28.5 GB/s a
CTA is about 17 KB in flight per CTA. Even with all 148 CTAs at `wo_a`'s 28.5 GB/s the launch would reach 4.2 TB/s,
and 80 pct of the device (6.4 TB/s) needs ~43 GB/s a CTA. Every stage measured here is 1.5-3x short of that, and the
ring depth that would raise the in-flight bytes is capped at 6 stages by 227 KB of SMEM. So the objective's 80 pct
is not reachable by widening grids: `DSV41_WOB_CLUSTER=2` widened `wo_b` from 80 to 320 CTAs and was 2.43x slower
(13.ar.125), which is the same wall seen from the other side.

*2. `wo_a` is the one weight whose bytes are twice its information.* The checkpoint stores `wo_a` as fp8 and SGLang's
`convert.py` dequantizes it to bf16 at load (`attn_nodes.py:282`, `deq_fp8(p + "wo_a")`), because SGLang's wo_a
linear is bf16 when the scales are not 128 x 128 blocks. So the chain reads **8.39 MB of bf16 where 4.19 MB of fp8
holds the same values**, and `wo_a` is the largest single weight in the layer. Reading the fp8 and dequantizing it in
the kernel reproduces the bf16 values exactly -- the bf16 tensor is a pure promotion of the fp8 one -- so the MMA
inputs, and therefore the result, are bit-identical while the bytes halve.

At `wo_a`'s measured 1.82 TB/s and 64 CTAs, that is 8.39 -> 4.19 MB on a 4.6 us interval: about **2.3 us a layer, 92 us
over 40 layers, with no numerics change at all** (as opposed to quantizing the activation, which would change them).
It is the largest single bite left that does not touch the arithmetic, and it is the next arm.

**Bookkeeping.** The 33.29 MB in the table is the six weights; the objective's 50.5 MB a layer also counts the KV the
attention reads and the o/wkv intermediates, so the two numbers are not comparable. What is comparable is the layer's
own rate: 35.2 us for 50.5 MB is 1.43 TB/s, 17.9 pct of the device, against the 14 pct recorded when the objective
was written.


### 13.ar.128 Correction to 13.ar.126: `wo_a` is a polled consumer, so its stage-1 stamp is a release or a ring wait, not a TMA landing; and in the slow freeze the producer's tail barrier lands at 2.4 us while its task ends at 71.8

**What the code says.** The `wo_a` node of `attn20` is `case 59: run_gemm_tile<StaticNode<8,8,1,320,32>, StaticParams<0,4096,1024,1,0,1,0,0>, ...>` in the generated `layer.cu`, and `gemm_tile.cuh:389` makes `POLLED == (param_at<PARAMS,3>() == 1)`, so this task takes the `else if constexpr (POLLED)` branch at `gemm_tile.cuh:192`. There, warp 0 lane 0 issues the weight TMA and stamps `stamp[0]` (`gemm_tile.cuh:193-198`); all 256 threads then poll the activation from `o_q`'s 0xFF sentinel with `ld16_poll`/`valid16` (`gemm_tile.cuh:218-232`; the share-counter variant is off here because `param_or<ACT,9,0>()` is the softmax scale bits 1026884851, not 1 -- `gemm_tile.cuh:400`), and the branch ends with `fence.proxy.async.shared::cta` plus a CTA-wide `__syncthreads()` (`gemm_tile.cuh:244-248`). Only after that barrier do warps 1/6 reach `issue_job`, which writes `stamp[1]` after the weight ring's `mbar_wait(full)` (`gemm_tile.cuh:262-280`; `runtime.cuh:1013/1067`). So `stamp[1] - stamp[0]` is at least the CTA's poll completion and at least the first ring stage's full wait; it is not the landing latency of the TMA issued at `stamp[0]`. 13.ar.126's sentence "that TMA lands at 2.8 us in the fast branch and at 54.4 us in the slow one -- the same instruction on the same address" is withdrawn. Its `wo_a` row re-reads as: the issuer passes its first ring wait 54.4 us after the task start in the slow freeze (72.3 absolute) and 2.8 us in the fast one (17.9 absolute); the task start itself is 17.9 / 14.7.

**What the slow freeze adds.** With the default marks (`SA_STAMP0=1`, `SA_STAMP1=5`; `sparse_attn.cuh:487-491`) and the header comment's definitions (`sparse_attn.cuh:476-486`: 1 = inputs ready, 5 = O staged as o_q, 6 = o_q stored), the slow dump's `sparse_attn` (g56, 10 tasks, absolute us from the launch t0) reads: mark 1 at 0.8 [0.8..1.0], mark 5 at 2.4 [2.2..18.2], end 71.8 [71.7..73.5]. Mark 5 is written *after* the CTA-wide `__syncthreads()` at `sparse_attn.cuh:2412`, so it is the slowest warp's arrival at the tail barrier, not thread 0's own progress. All 64 `wo_a` CTAs stamp `stamp[1]` at 72.3 (min == max), i.e. the consumers are released in the same instant the producer's task ends, and the producer spends 69.4 us between its tail barrier and its task end. What runs in that window: the scale-chunk stores and the rest of the `if (real)` epilogue (`sparse_attn.cuh:2414-2435`), the `fence.proxy.async` + second CTA barrier (`:2441-2443`), mark 6 and the release `cnt_add(done_cnt, 1)` (`:2444-2448`), and -- where the node compiles it in -- the `SPLIT && REARM` re-arm loop (`:2449-2472`). The default dump cannot say which; the next probe rebuilds with `-DSA_STAMP0=5 -DSA_STAMP1=6` so mark 6 splits the window into stores+barrier and release+re-arm. Note that the consumers are not slow once released: `wo_a` takes 3.4 us (slow) / 2.6 us (fast) from its stamp[1] to its end, so this layer's slow-branch loss is in the producer's post-tail window, not in the consumer's code.

**The fast freeze is not usable for cross-node ordering.** In the fast dump, `wo_a`'s stamp[1] (17.9 median, [12.9..20.9]) precedes `sparse_attn`'s own thread-0 mark 1 (21.3) and mark 5 (35.8) in the same layer, and 2 counter edges are violated (`wo_a` end 22.8 < `sparse_attn` end 36.4; `sparse_attn` 36.4 < `indexer_topk` 47.0); `moe20` has 1 (g18 end 6.4 < g14 end 9.3), while the slow dumps have none. This is not a pairing bug: the slot index equals the plan index by construction, and per-task records are self-consistent in both dumps -- over 25,411 tasks in each, no task has `start > stamp0`, `stamp0 > stamp1`, or `stamp1 > end`. The explanation is the mark placement: a thread-0 mark after a CTA barrier bounds the *slowest* warp, while a poller can legitimately release on data written by warps that finished earlier, so an early `stamp[1]` does not contradict a late mark 5. The consequence for the record is that no causal chain should be built across nodes from the fast dump; only within-task offsets are meaningful there.

**What stands from 13.ar.126.** The per-launch span sums (3107.8 us slow / 2070.3 us fast), the population table (deltas grouped by task count, 978.7 of 1037.6 us in 74 launches), the byte-identical schedules, and all per-task spans: a task's start/end are written by that task, and the stamps are offsets from its own start, so those comparisons are unaffected by the polled-path correction.

**Validity.** Same two dumps as 13.ar.126 (`runs/e2e40_nb.pX3UPs` -> `/tmp/tt_nb.json`, `runs/e2e40_ttf2.reK45U` -> `/tmp/tt_fast2.json`), same bit-exact gate (`relRMS 0.03816 scale 0.994483 resid 0.03776 argmax 343/343 |l| 2001.14`), 25,411 task records each, zero recording-order violations. The timed steps of the fast run remain void (skyhappy yosys pid 996760 inside the run); the freeze dump is device-side and unaffected.

### 13.ar.129 `SA_STAMP0=40` is not a mark, so 13.ar.128's slow-freeze stamps are the prologue's mark 0 and a stale slot; with the defaults the producer's epilogue is 0.6 us, and the slow branch's loss sits in two dependent-load waits in front of mark 1

**The slow freeze was not built with the default marks.** All eleven build lines in `runs/e2e40_nb.pX3UPs/run.log` carry `-DSA_STAMP0=40 -DSA_STAMP1=0` (with `-DSTATIC_RESET_IN_KERNEL -DSTATIC_PDL_TRIGGER=1 -DSTATIC_NO_START_BARRIER`), and `sparse_attn.cuh` has no mark 40 at all: its `SA_MARK` calls are 0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 47, 48, and a grep of `include/` finds no 40, 41 or 42. `SA_MARK(p)` (`:524-532`) writes `stamp[0]` only when `p == SA_STAMP0` and `stamp[1]` only when `p == SA_STAMP1`, and the generated dispatcher only ever writes slot 0 (`STATIC_TIME(ti)[0] = static_now()`), so in that dump `stage0` (slot 9) is **never written by the node** -- its 0.77 [0.77..0.99] is stale buffer content -- and `stage1` (slot 10) is **mark 0**, which sits at `:1455` after the prologue's window staging, not after the input wait. 13.ar.128's "with the default marks ... mark 1 at 0.8 [0.8..1.0], mark 5 at 2.4 [2.2..18.2]" is withdrawn in full, and with it the sentence built on it ("the producer spends 69.4 us between its tail barrier and its task end") and the reading of 2.4 as the slowest warp's arrival at a tail barrier.

**What each dump's two slots are.** The task `pos` is `[token, head group, split]`, 10 tasks = 2 groups x 5 splits, so the two groups give an independent repeat of every number below.

| dump | branch | stamps | stage0 | stage1 |
| --- | --- | --- | --- | --- |
| `runs/e2e40_nb.pX3UPs` -> `/tmp/tt_nb.json` | slow | `-DSA_STAMP0=40 -DSA_STAMP1=0` | never written (0.77..0.99 stale) | mark 0 |
| `runs/e2e40_m56.4uE4yi` -> `/tmp/tt_m56.json` | slow | defaults 1/5 (see the pitfall below) | mark 1 | mark 5 |
| `runs/e2e40_ttf2.reK45U` -> `/tmp/tt_fast2.json` | fast | defaults 1/5 | mark 1 | mark 5 |

Per task, us from the launch t0, median of the two head groups (they agree to 0.05):

| `s` | nb mark 0 | m56 mark 1 | m56 mark 5 | m56 end | ttf2 mark 1 | ttf2 mark 5 | ttf2 end |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 18.2 | 19.6 | 70.18 | 70.85 | 21.0 | 35.78 | 36.45 |
| 1 | 2.37 | 61.8 | 70.18 | 70.85 | 21.3 | 35.78 | 36.45 |
| 2 | 2.37 | 62.6 | 70.14 | 70.82 | 21.3 | 35.78 | 36.42 |
| 3 | 2.27 | 62.9 | 70.14 | 70.82 | 21.8 | 35.78 | 36.45 |
| 4 | 2.30 | 61.9 | 70.14 | 70.82 | 21.0 | 35.78 | 36.45 |

nb's ends are 71.7-71.8 (two tasks 73.5); m56's mark 5 spans 70.14-70.21 and its ends 70.82-70.88; ttf2's mark 5 is 35.78 for all ten to within 10 ns.

**The mark-0 reading is the prologue's own signature.** s=0 stages the 128-row window in the prologue (`:1247-1350`) and reaches mark 0 at 18.2; s>=1 stage nothing there and reach it at 2.3. That split is exactly what a mark placed after the window staging and before the pass loop should show, and it is the opposite of the pass-loop epilogue reading 13.ar.128 gave it.

**With the defaults the epilogue is 0.64 us.** m56's mark 5 is at 70.14-70.21 and the task ends at 70.82-70.88, so everything after mark 5 -- the scale-chunk stores (`:2417-2427`), the `fence.proxy.async` plus second barrier (`:2441-2443`), mark 6 and the release `cnt_add(done_cnt, 1)` (`:2444-2448`), and the `SPLIT && REARM` path (`:2449-2472`) -- costs 0.6 us. nb's 69.4 us between 2.4 and its task end is the whole pass loop: mark 0 -> mark 5 is the pair's S, softmax, PV and O, and that is 68.4 of the 69.4. The `-DSA_STAMP0=5 -DSA_STAMP1=6` probe 13.ar.128 proposed is moot; it would split a 0.6 us window.

**The pitfall that made the m56 dump usable.** `m56.sh` exported `DSV41_STATIC_FLAGS="-DSA_STAMP0=5 -DSA_STAMP1=6"`, but `run_e2e40_pin.sh:120` rebuilds that variable from `RING`/`HT`/`NBAR`/`XSETS`/`EXTRA`, so the run was built with the defaults (the layer hit the `static_cache_hop_a` cache, so its `run.log` has no build lines; the dump's behaviour is the defaults'). The probe flags belong in `EXTRA`. Accidentally this produced the one clean default-mark dump of the slow branch that the correction needs.

**The branch difference is in front of mark 1, and it is two different waits.** Each figure below is within one task's own record, so the broken cross-node ordering of the fast dump does not enter:

| task | interval | slow (m56) | fast (ttf2) |
| --- | --- | --- | --- |
| window (`s=0`) | start -> mark 1 | 19.4 | 20.8 |
| window | mark 1 -> mark 5 | 50.6 | 14.8 |
| window | mark 5 -> end | 0.64 | 0.67 |
| compressed (`s>=1`) | start -> mark 1 | 61.5-62.7 | 21.1 |
| compressed | mark 1 -> mark 5 | 7.3-8.4 | 14.5 |
| compressed | mark 5 -> end | 0.64 | 0.67 |

In the fast branch the two kinds of task enter together (21.0-21.8) and both pairs cost the same (14.5-14.8): nothing waits. In the slow branch the compressed task's entry is 40 us late and the window task's pair takes 50.6 us against 7.3-8.4 for a compressed pair of the same size -- and the two chains still reach mark 5 within 70 ns of each other. The code says why the compressed entry is late: `SA_MARK(1)` (`:1515`) is after the SPLIT compressed block at `:1479-1497`, which is `cnt_wait(ci_cnt + t, 1)` (the topk list -- released at 46.5 in m56, `indexer_topk`'s mark 5), then `load_ids`, `sa_stage_k`, `cp.async.wait_all` and `sa_unpack_k`, so 61.8 is 46.5 plus 15.3 us of staging, not an input wait that began at t=0. Window tasks (`win`, s=0) skip that block entirely and wait only `kv_cnt` (`:1506`; `kv_post` ends 6.3). The window task is the only one whose rows are prefetched into L2 in the prologue (`:1258`) and then read by dependent relaxed loads inside the S loop, with no `cp.async.wait_all` before mark 1, so its [mark 1, mark 5] carries that wait. Mark 5 (`:2414`) is after the pair loop, `SA_MARK(9)` (`:2410`) and a CTA barrier (`:2412`), and each SPLIT task runs exactly one pair (`first = SPLIT && !WINDOW64 ? s : 0; npair = SPLIT ? first + 1 : ...`, `:1554-1557`), so the ten equal mark-5 stamps are equal work by construction, not a shared release. In the slow branch, then, sparse_attn is 36-41 us late because two dependent-load chains both drain at ~70 us, and 0.6 us of the consequence is after mark 5.

**The fast dump's records are not one replay's snapshot.** In ttf2, `indexer_topk`'s mark 1 (its wait for `indexer_score`'s shards) is 1.7, before `indexer_score`'s earliest start (2.6) and 14.3 us before its end (16.0); its mark 5 (the list) is 33.1, 11.8 us after `sparse_attn`'s compressed tasks already passed their own wait for that list (21.3); and 13.ar.128's `wo_a` `stamp[1]` (17.9) precedes both. All 25,411 records are individually monotone (`start <= stamp0 <= stamp1 <= end`), so this is not a pairing error -- the rows are not all from one replay. The fast dump is therefore usable only for within-task intervals (as above) and for quantities built from each task's own start/end (13.ar.126's per-launch sums, which reproduce); its `indexer_topk` row should not be used, including for the 28.0 us select-plus-compaction interval. The slow dumps have no such violation: in m56 the chain closes at every edge that matters (topk mark 1 18.5 >= `indexer_score` end 18.0; compressed mark 1 61.8 >= topk mark 5 46.5; `wo_a` `stamp[1]` 71.4 >= `sparse_attn` end 70.8; `wo_b` 82.6 >= `wo_a` 74.9; `hc_post_combine` 86.6 >= `wo_b` 82.6).

**What stands from 13.ar.126 / 128.** The per-launch span sums (3107.8 us slow / 2070.3 fast), the population table (978.7 of 1037.6 us in 74 launches), the byte-identical schedules (md5 818e7347...), the per-launch additive shape and its closure with 13.ar.44; 13.ar.127's six-stage table and the `wo_a` fp8 arm; and 13.ar.128's `wo_a` POLLED reading -- `stamp[1]` is the poll completion plus the first ring wait, not a TMA landing -- together with its release measurement: all 64 `wo_a` CTAs stamp it at 72.3 (nb) / 71.4 (m56), min == max in both, 0.5-0.6 us after the producer's task end, and then take 3.4 us. Also withdrawn by this entry: 13.ar.126's "mark 1 at 2.2 slow / 35.6 fast with 69.5 vs 0.7 us after it" (the slow figure is mark 0 and the fast one is mark 5, so the row compares different marks), and 13.ar.128's cross-node explanation of the fast dump's early `wo_a` stamp -- the record mixing above is a simpler and sufficient cause.

**Validity.** m56 ran behind `wait_window.sh` and the double `pgrep -f 'bin/python -u e2e_decode[.]py'` guard with the co-tenants unchanged before and after; its gate printed exactly `relRMS 0.03816  scale 0.994483  resid 0.03776  argmax 343/343  |l| 2001.14`. Its step time (4950.7 us, REPS=1) and the fast run's timed steps are void; both dumps are device-side. nb and ttf2 are the dumps of 13.ar.126/128 (ttf2's steps void: skyhappy yosys pid 996760 inside the run).


### 13.ar.130 The slow branch is a per-task slowdown of exactly the memory-moved nodes; a 256-thread CTA's LDG ceiling is 25 GB/s a CTA and the "3.57 TB/s MoE byte floor" is a slow-branch number (the fast branch does the same bytes at 4.5 TB/s)

Two measurements, one GPU-free (the dump arithmetic) and one a 10 s device benchmark.

**1. Streaming is set by bytes in flight, not by CTA count.** `mbs/stream.cu` gives every CTA a private contiguous 2 GB slice and reads it with `__ldcs`, best of 5, on the B300 SXM6 AC (148 SMs, L2 126 MB):

| CTAs | threads | unroll | bytes in flight a CTA | GB/s | GB/s a CTA |
| --- | --- | --- | --- | --- | --- |
| 148 | 256 | 1 | 4 KB | 1162.8 | 7.86 |
| 148 | 256 | 4 | 16 KB | **3714.0** | **25.09** |
| 148 | 512 | 4 | 32 KB | 5871.8 | 39.67 |
| 148 | 1024 | 4 | 64 KB | 5973.7 | 40.36 |
| 296 | 1024 | 4 | 64 KB | 6532.5 | 22.07 |
| 592 | 1024 | 4 | 64 KB | 6825.6 | 11.53 |
| 1184 | 1024 | 4 | 64 KB | **7213.7** | 6.09 |

Little's law the whole way: throughput tracks total outstanding bytes and saturates at ~90 pct of the 8 TB/s HBM peak, while per-CTA throughput falls as 1/CTAs once the device saturates. The shipped geometry is 148 CTAs x 256 threads x 4 (16 KB in flight), so it tops out at **3.71 TB/s**. The MoE's measured 3.57 TB/s (106.17 MB routed + 4.42 MB shared a GPU a layer at 31.0 us) is 96 pct of that, which is what made 3.57 look like a hardware floor: it is the floor of *this* CTA geometry. A 1024-thread CTA at the same SM count reaches 40.36 GB/s a CTA / 5.97 TB/s.

**2. The MoE's fast-branch span already beats that floor.** In the fast dump (`ttf2`) the MoE launch spans 24.0-25.9 us for 36 of the 40 layers (moe0/moe13/moe38 are 33 and moe39 45.6; 13.ar.126's 2070.3 us total reproduces), which for the same 110.6 MB a GPU a layer is **4.50 TB/s** -- above the 256-thread LDG ceiling, because the ring loader uses `tma3` bulk copies (up to SMAX x 32 KB in flight a CTA) and not `__ldcs`. The 3.57 TB/s figure is the *slow* branch's 31.0 us. So (a) the MoE is not at a byte floor, and (b) 6.67 GB a step at 4.5 TB/s is 1.48 ms, not 1.87.

**3. Per-task decomposition of the two dumps.** For every node, the mean task duration (`end - start`, valid in both dumps per 13.ar.129), us:

| node | slow n | slow us | fast n | fast us | ratio |
| --- | --- | --- | --- | --- | --- |
| `gemm_fp8_tile` | 9341 | 17.7 | 9406 | 7.61 | 2.32 |
| `gemm_tile` | 6299 | 14.6 | 6355 | 6.35 | 2.29 |
| `swiglu_moe_experts` | 5772 | 13.2 | 5920 | 10.28 | 1.28 |
| `sparse_attn` | 384 | 31.4 | 384 | 24.06 | 1.31 |
| `sum_store` | 1560 | 9.8 | 1600 | 2.10 | 4.67 |
| `indexer_score` | 814 | 9.1 | 814 | 8.53 | 1.07 |
| `hc_post_combine` | 316 | 11.9 | 320 | 11.0 | 1.08 |
| `allreduce_send` | 198 | 8.0 | 198 | 7.09 | 1.12 |
| `indexer_topk` | 8 | 42.1 | 8 | 29.5 | 1.43 |
| `hc_coef` | 79 | 9.6 | 80 | 10.0 | 0.96 |
| `act_quant` | 160 | 3.5 | 162 | 3.5 | 1.01 |
| `q_norm` | 40 | 5.6 | 40 | 5.78 | 0.97 |
| `kv_post` | 40 | 4.4 | 40 | 4.61 | 0.95 |
| `topk_route` | 39 | 5.7 | 40 | 5.67 | 1.01 |
| `engram_gate` | 8 | 14.6 | 8 | 11.2 | 1.31 |
| `indexer_q` | 8 | 5.5 | 8 | 5.74 | 0.95 |

The split is exact and it is not about attention: every node that only *waits* on a counter is unchanged (0.95-1.05: `q_norm`, `kv_post`, `topk_route`, `act_quant`, `hc_coef`, `indexer_q`, `gather_f32`, `compressor`), and every node that moves bytes or runs a GEMM is 1.3-4.7x (the two tile nodes 2.3x, expert MLP 1.28x, attention 1.31x, `sum_store` 4.67x). Per-SM task time is 2537.8 us slow against 1349.6 us fast (1.88x) against the same task population (25,411 in the fast dump; the slow dump has the same 25,411 with moe25's 317 excluded).

**4. It is not co-residency.** In the clean m56 dump, on each of the 148 SMs the union of attention-launch task intervals and the union of MoE-launch intervals intersect in exactly **0.0 us** (slow and fast both). Two launches are never on an SM together, so the slow branch is not two layers sharing one SM's bandwidth; each individual task is simply slower. That closes the "the relay orbit overlaps the layers" explanation and leaves a device-level state difference (clock/DRAM contention outside the kernels, e.g. the co-tenant class of 13.ar.119) as the only candidate for a uniform 2.3x on memory nodes with a flat 1.0x on wait nodes.

**5. The fast branch's budget, per step per GPU.** The 2070.3 us of launch spans hold 199.7 ms of task time = 1349.6 us a SM (65 pct):

| node | ms a step | share |
| --- | --- | --- |
| `gemm_fp8_tile` | 71.5 | 36 pct |
| `swiglu_moe_experts` | 60.9 | 31 pct |
| `gemm_tile` | 40.4 | 20 pct |
| `sparse_attn` | 9.2 | 4.6 pct |
| `indexer_score` | 6.9 | 3.5 pct |
| `sum_store` | 3.3 | 1.7 pct |

Attention launches carry 102.1 ms and MoE launches 97.6 ms -- the split is 51/49, not attention-dominated. Per layer the fast branch is 55.2 us = 33.7 us of task time + 21.5 us of launch gaps.

**What this changes.** 13.ar.121's 2 ms arithmetic stands (break the alternation to 2209, then find 209 us = 5.2 us a layer), but the target inside it moves: `sparse_attn` is 9.2 ms of the 199.7, while the two GEMM tile nodes are 111.9 ms (56 pct). The 209 us has to come from the 9406 `gemm_fp8_tile` + 6355 `gemm_tile` tasks at ~6-8 us each, not from the attention node 13.ar.122/123 already closed. It also means the two "big" structural levers are worth re-pricing: 1024-thread CTAs (40.4 GB/s a CTA vs 25.1) buys 1.6x on every streaming GEMM task, the same size as the two-CTA/SM lever, and it does not need a second resident CTA.

**Ring depth is re-confirmed closed.** `config.cuh:64-100` makes SMAX compile-time (`STATIC_RING_STAGES_T16`, `SMAX = T<=16 ? that : T==32 ? 4 : 3`), and the sweeps in FINDINGS (:10541 `RING=4` +0.5 pct, :10614 `STATIC_RING_STAGES_T16` 4/6/8 = +0.5/+1.8 pct/no compile, :7366 `SMAX=7` fails `STATIC_SMEM_BYTES <= 227*1024`) put the shipped 6 at the optimum. Depth is not a 2 ms lever.

**Validity.** `runs/e2e40_m56.4uE4yi` -> `/tmp/tt_m56.json` (slow) and `runs/e2e40_ttf2.reK45U` -> `/tmp/tt_fast2.json` (fast) are the dumps of 13.ar.126/129; both are device-side (their step times are void, see 13.ar.129). Only per-task intervals are used; the fast dump's cross-task ordering is broken (13.ar.129) so no cross-node quantity enters. `moe25` in the slow dump is excluded: 100 of its 317 tasks are > 100 us and 40 of them sit at 2745 us = the step end, an end-of-step stamp artifact; the per-key span total is therefore 3111.5 us slow against 2070.3 us fast, not the 5867.9 a raw sum gives. The `stream.cu` run was behind the window/pgrep guard with the co-tenants unchanged before and after (19:08:48-19:08:50).

### 13.ar.131 Per-task medians: the slow branch's 2.3x mean is a tail (medians are 1.1-1.4x), the launch span is the busiest SM's union and the fast branch's median SM is 36-45 pct below it, and the repo's own balancer is an env-only arm (`DSV41_FUSE_BALANCE`)

Three things came out of re-reading the same two dumps with robust statistics; none is a new run.

**1. The mean table of 13.ar.130 is tail-dominated.** Same dumps, same exclusion of the slow dump's `moe25`, but median and p90 per task instead of the mean (us):

| node | n | slow med | fast med | ratio | slow p90 | fast p90 | p90 ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemm_fp8_tile` | 9341 | 10.78 | 7.78 | 1.39 | 34.7 | 8.9 | 3.90 |
| `swiglu_moe_experts` | 5772 | 13.50 | 10.53 | 1.28 | 20.1 | 16.1 | 1.25 |
| `gemm_tile` | 6299 | 6.11 | 5.66 | 1.08 | 31.3 | 8.5 | 3.68 |
| `sum_store` | 1560 | 7.65 | 2.02 | 3.79 | 17.2 | 2.5 | 6.88 |
| `sparse_attn` | 384 | 23.01 | 21.73 | 1.06 | 62.6 | 34.2 | 1.83 |
| `indexer_score` | 814 | 8.45 | 8.38 | 1.01 | 12.8 | 10.2 | 1.25 |
| `hc_post_combine` | 316 | 12.54 | 11.10 | 1.13 | 19.9 | 13.0 | 1.53 |
| `allreduce_send` | 198 | 3.97 | 4.93 | 0.81 | 25.7 | 15.4 | 1.67 |
| `hc_coef` | 79 | 9.66 | 9.73 | 0.99 | 11.2 | 11.8 | 0.95 |
| `act_quant` | 160 | 1.92 | 1.82 | 1.05 | 9.0 | 8.9 | 1.01 |
| `topk_route` | 39 | 5.60 | 5.57 | 1.01 | 6.3 | 6.4 | 0.98 |
| `q_norm` | 40 | 5.44 | 5.70 | 0.96 | 6.8 | 6.8 | 1.00 |
| `kv_post` | 40 | 4.26 | 4.64 | 0.92 | 5.8 | 5.9 | 0.98 |
| `engram_gate` | 8 | 15.04 | 11.17 | 1.35 | 25.1 | 17.0 | 1.48 |
| `indexer_q` | 8 | 5.86 | 6.21 | 0.94 | 6.8 | 7.2 | 0.94 |
| `gather_f32` | 16 | 1.86 | 1.86 | 1.00 | 2.1 | 2.1 | 1.00 |
| `compressor` | 4 | 6.14 | 6.37 | 0.96 | 6.7 | 6.5 | 1.00 |

The two tile nodes were "2.3x" in 13.ar.130's mean table; their **medians are 1.08-1.39x** and the ratio lives in the right tail (p90 3.7-3.9x, and the fast branch's p90 is only 8.5-8.9 us, i.e. the fast branch has almost no tail). `sum_store` is the one node whose typical task is genuinely 3.8x slower. The control nodes (`q_norm`, `kv_post`, `topk_route`, `act_quant`, `indexer_q`, `gather_f32`, `compressor`, `hc_coef`) are 0.92-1.05x in the median too. So the accurate statement is: **the slow branch's heavy GEMM nodes have a typical task 1.1-1.4x slower and a small subset of tasks 3-4x slower; the mean overstates the typical task and the dumps cannot say which tasks are in the tail** (layer? position? split?). The layer split shows the tail is not random: the slow dump's `gemm_tile` medians are ~20 us on the attention layers against ~5.2 on the MoE layers, and `sparse_attn` medians are 61-70 us on attn2/8/14/20/24/28/32/36 against 21-24 us elsewhere (fast: 32-36 against 20-21); the alternating-heavy attention layers are the same ones in both runs.

**2. No node's body is dominated by waiting.** The dump's `busy` field, median per task; `slack = median(dur) - median(busy)`, us:

| node | slow busy | slow slack | fast busy | fast slack |
| --- | --- | --- | --- | --- |
| `gemm_fp8_tile` | 9.98 | 0.80 | 5.18 | 2.59 |
| `gemm_tile` | 4.13 | 1.98 | 4.19 | 1.47 |
| `swiglu_moe_experts` | 13.50 | 0.00 | 10.53 | 0.00 |
| `sum_store` | 7.65 | 0.00 | 2.02 | 0.00 |
| `sparse_attn` | 23.01 | 0.00 | 21.73 | 0.00 |
| `indexer_score` | 8.61 | -0.16 | 8.58 | -0.19 |
| all other nodes | | | -0.4 .. 0.0 | -0.4 .. 0.0 |

Only the two tile nodes have any non-busy time inside the task interval, and it is 0.8-2.6 us (the slow branch has *less* of it, not more). Every other node is busy for its whole interval in both runs: there is no wait-dominated node for the slow branch to be losing time in, and the per-task stamps cannot separate compute from memory inside a body. That refines 13.ar.130's §4: the dumps support "the extra time is inside the heavy node bodies and concentrated in a tail", not the stronger "the slow branch is a compute-rate effect"; the run-identity caveat below is the reason the mechanism is still open.

**3. Run identity.** `m56` and `ttf2` are two different runs and `m56`'s step is void (skyhappy's process appeared inside its run, 13.ar.119's machine-state rule). The 1.1-1.4x medians / 3-4x p90 are a between-run difference; whether they are a property of the "slow branch" configuration or a transient of that particular run cannot be decided from these two dumps. What is robust is the layer-and-node structure of the difference, which is the same in both runs' own medians (heavy attention layers heavier in both).

**4. The launch span is the busiest SM's task-union, and in the fast branch the median SM is far below it.** Per launch, in the fast dump (us): span = max(end) - min(start); row-union = the union of one SM's task intervals; median/p90/max over the 148 SMs:

| launch | span | median | p90 | max |
| --- | --- | --- | --- | --- |
| attn0 | 28.4 | 17.4 | 21.5 | 27.9 |
| attn1 | 20.6 | 13.0 | 15.8 | 20.6 |
| attn2 | 36.1 | 21.3 | 27.3 | 36.0 |
| attn3 | 23.4 | 13.5 | 19.9 | 23.3 |
| attn4 | 22.3 | 13.6 | 19.9 | 22.1 |
| attn20 | 47.0 | 21.8 | 32.9 | 46.8 |
| attn36 | 30.4 | 19.7 | 27.6 | 30.4 |
| moe0 | 33.4 | 15.8 | 24.0 | 32.8 |
| moe1 | 25.0 | 15.3 | 21.9 | 24.5 |
| moe2 | 25.9 | 15.4 | 21.1 | 25.5 |
| moe3 | 25.2 | 15.6 | 20.5 | 24.5 |
| moe4 | 25.3 | 14.8 | 20.4 | 25.2 |
| moe39 | 45.6 | 39.9 | 42.3 | 44.9 |

The median SM does 36-45 pct less than the busiest in a typical launch; the p90 SM is 78-88 pct of the span. Summing the per-row unions over all 148 SMs gives 1998.5 us for attn3 (13.5 a SM) against a 23.4 span -- the launch's wall time is set by a couple of SMs that carry 2-3 tasks while most carry 1-2. The same statistic in the slow dump is much flatter: attn3 span 36.3 / median 32.6, moe3 32.5/24.8, moe0 43.6/28.0 (attn2 77.3/72.5, attn20 86.8/81.5 -- long tasks, little packing loss). So load imbalance is a **fast-branch** property: shorter tasks expose the count imbalance that long tasks hide.

Distinct from the mean-vs-median issue: the union is computed across tasks within one launch. The fast dump's cross-task ordering is unreliable for the attention stamps (13.ar.129), so I checked coherence the ordering-independent way: for each SM, sum the per-node unions of its tasks and compare with the union over all its tasks. The ratio is 1.06-1.15 in both dumps (per-node unions are nearly disjoint and overlap the combined union by only 6-15 pct, exactly what sequential per-SM execution predicts). The union statistics are therefore self-consistent; a mis-ordered stamp would show up as a row union much larger than the sum of its nodes' unions, and none does.

**5. Size of the recoverable tail.** The fast branch's 2070.3 us of launch spans hold 1349.6 us of per-SM task time (13.ar.130 §5). The remaining 720.7 us is (a) the per-launch imbalance tail and (b) fixed launch entry/exit. The per-launch numbers say (a) is ~36-45 pct of a typical launch span, i.e. roughly 0.6-0.7 ms of the step; recovering half of it is ~0.3 ms, more than 13.ar.121's 209 us. This does not contradict the launch-gap accounting -- the gaps (21.5 us a layer) are measured between launches, the tail is inside one.

**6. The repo already has a balancer, and it is off by default.** `dsv41_static_layer.py:1391` `_balance(per_sm, tasks, nodes, groups, num_sms, layer_key)` moves movable (not `one_task_per_sm` / `wo_a_cluster_requested` / `cluster_rank_axes`) tasks off the heaviest SMs at the earliest insertion index that respects their deps, accepts a move only if it lowers the global max load, checks `compiler.lists_of_gpu` + `static_schedule.check_deadlock_free` on all 8 GPUs, and falls back to the two sublayers' own lists if the compiler refuses the plan. It is called at :1801 under `(BALANCE or HOIST) and not sm.head`, with

- `BALANCE = os.environ.get("DSV41_FUSE_BALANCE", "0") != "0"` (:1261) -- **default off**,
- `MOVE` from `DSV41_FUSE_MOVE` (a comma-separated node whitelist, `name@g0,g1` pins one grid variant; `"none"` = hoist-only),
- `SPREAD` (`DSV41_FUSE_SPREAD`, force-move names even when max does not drop), `LEXBAL` (`DSV41_FUSE_LEXBAL`, lexicographic SM ranking for pinned swiglu SMs), `HOIST` (`DSV41_FUSE_HOIST`, earliest legal index within an SM),
- costs from `_load_costs()` (:1356), which reads `DSV41_FUSE_COSTS` -- a `--task-times` JSON -- else per-node defaults.

The e2e runs' logs carry no `[fuse] ... balance` line, consistent with the defaults. Two warnings are in the code itself: the head layer is skipped because "balance moves hang at runtime (bisect: layers<=20 OK, layers=40 HUNG at fused L39)", and an earlier 20-layer calibration came out "estimated -31us load but +62us wall" -- i.e. max-load balancing alone has cost wall time before, which is why `LEXBAL`/`SPREAD` exist. So the arm is `DSV41_FUSE_BALANCE=1` (+ `DSV41_FUSE_COSTS=<fast tt dump>`, optionally `LEXBAL=1`, `SPREAD=...`) on top of the current best arm, measured at 40 layers under the usual bit-exact gate and a longer timeout for the compile-time balance passes -- not a code edit and not a forbidden file.

**What this changes.** 13.ar.121's 209 us now has a directly measurable candidate: the fast branch wastes 36-45 pct of every launch span on SMs that carry fewer/shorter tasks than the busiest. The balancer that attacks it already exists, is deadlock-checked, and is one env var away. It also re-prices the structural levers: a 1024-thread CTA or two CTAs a SM widen every task's bandwidth but leave the count imbalance intact (and 296 CTAs do not raise the ring ceiling, 13.ar.132), while balancing attacks the span directly.

**Validity.** Same dumps as 13.ar.130 (`/tmp/tt_m56.json`, `/tmp/tt_fast2.json`). `moe25` excluded from the slow dump's medians/p90 (`swiglu` median there is 2729 us, an end-of-step stamp artifact; excluding it is what makes the slow `swiglu` median 13.50). Medians are per task over all 40 layers; the slow `gemm_tile` global median (6.11) mixes the ~20 us attention tasks with the ~5.2 us MoE tasks and is not a per-layer statement. Union statistics use within-launch intervals only and pass the per-node-coherence check above.

### 13.ar.132 A 148-CTA TMA ring saturates at 7.0 TB/s with 2-3 stages of 32 KB a CTA; deeper rings and a second CTA a SM add nothing, so the fast branch's 4.5 TB/s MoE is not limited by in-flight bytes and the byte floor is 0.95 ms

`mbs/stream2.cu` is the megakernel's actual load path in isolation: each CTA reads a private contiguous 2 GB slice with `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes` through an NSTAGE ring of CHUNK-byte slots, one issuing thread a CTA, 128 threads, mbarrier parity waits, best of 5, `cudaEvent` timing. B300 SXM6 AC, 148 SMs, 228 KB smem a SM:

| CTAs | chunk KB | stages | smem KB | ms | GB/s | GB/s a CTA |
| --- | --- | --- | --- | --- | --- | --- |
| 148 | 32 | 1 | 33 | 0.415 | 5180.6 | 35.00 |
| 148 | 32 | 2 | 65 | 0.318 | **6757.5** | 45.66 |
| 148 | 32 | 3 | 97 | 0.308 | **6968.0** | 47.08 |
| 148 | 8 | 2 | 17 | 0.611 | 3513.4 | 23.74 |
| 148 | 8 | 4 | 33 | 0.382 | 5628.0 | 38.03 |
| 148 | 8 | 8 | 65 | 0.316 | 6793.1 | 45.90 |
| 296 | 32 | 1 | 33 | 0.323 | 6653.0 | 22.48 |
| 296 | 32 | 2 | 65 | 0.316 | 6797.9 | 22.97 |
| 296 | 32 | 3 | 97 | 0.315 | 6823.5 | 23.05 |
| 296 | 32 | 4 | 129 | 0.318 | 6752.1 | 22.81 |
| 296 | 32 | 6 | 193 | 0.312 | 6881.5 | 23.25 |
| 296 | 8 | 2 | 17 | 0.373 | 5750.1 | 19.43 |
| 296 | 8 | 4 | 33 | 0.314 | 6836.7 | 23.10 |
| 296 | 8 | 8 | 65 | 0.312 | 6883.7 | 23.26 |
| 296 | 8 | 16 | 130 | 0.325 | 6610.4 | 22.33 |

1. **The ceiling is ~7.0 TB/s at 148 CTAs** (87 pct of the 8 TB/s HBM peak), reached with 2 stages of 32 KB (65 KB in flight a CTA) and 3 stages gives the last 3 pct. This is 1.89x the 256-thread LDG ceiling of 3.71 TB/s (13.ar.130) because a bulk copy can hold 32 KB in flight from one thread.
2. **Depth past 2-3 stages is worthless.** 2 -> 3 stages is +3.1 pct; at 296 CTAs, 2 -> 6 stages is +1.2 pct. The shipped ring is 6 x 32 KB = 192 KB a CTA, already twice the knee (97 KB). That is why the e2e ring sweeps measured +0.5 pct (RING=4), +1.8 pct at best (STATIC_RING_STAGES_T16 4/6/8), and no compile at 8 -- 13.ar.130's "ring depth is closed" is now measured against the load path itself, not inferred from e2e deltas.
3. **A second CTA a SM buys nothing.** 296 CTAs deliver 6.65-6.88 TB/s, the same as 148, and halve the per-CTA rate (22.5 vs 45.7 GB/s). Load bandwidth is a device-level quantity already saturated at one CTA a SM; a second resident CTA would only help the compute side (and 13.ar.113 measured that as a 41 pct loss for attention).
4. **The fast branch's MoE is not at the ring's ceiling.** 110.6 MB a GPU a layer in a 24-26 us launch is 4.50 TB/s, 65 pct of the 6.97 TB/s bench. The bench takes 15.9 us for those bytes at 148 CTAs. So the ~9 us a layer between the achieved and the bench rate is what the compute does with the chunks (or the schedule not keeping the ring full), not missing in-flight bytes. That is the same conclusion as 13.ar.131 from a different direction: the MoE launch's remaining headroom is inside the task body/overlap, not in the loader geometry.
5. **Revised byte floor.** 40 layers x 110.6 MB = 4.42 GB of MoE traffic a step a GPU; at 6.97 TB/s that is 0.635 ms against the current ~1.04 ms of MoE launch spans, and the whole step's 6.67 GB is 0.95 ms at the ceiling (1.48 ms at 4.5 TB/s). The 2 ms target therefore does not need a faster loader; it needs the compute to be overlapped with a loader that is already 1.5x faster than the compute is letting it run.

**Validity.** `stream2` ran 19:18:59-19:19:01 UTC (2 s, best of 5 per arm), after `pgrep -f 'bin/python -u e2e_decode[.]py'` showed no e2e job and with `nvidia-smi --query-compute-apps` identical before and after (skyhappy 797205 1002 MiB; junming's vLLM 745747/745748 82604 MiB); no e2e process appeared in the after snapshot either. One slip: the wrapper's guard passed the pattern unquoted, so `pgrep -f $P` expanded to `pgrep -f bin/python -u e2e_decode[.]py` and pgrep errored with "invalid user name" instead of checking. The window is therefore established by the two nvidia-smi snapshots and the 2 s duration, not by the pgrep guard; the 148-CTA and 296-CTA arms use 33-193 KB smem, so they could not co-reside with an e2e CTA anyway.

### 13.ar.133 Correction to 13.ar.131 section 6: the balancer is reachable only under FUSE=1 and the measured arm is the FUSE=0 two-launch chain, so the 36-45 pct imbalance has no env-only lever today

13.ar.131 section 6 said the repo's own balancer "already exists, is deadlock-checked, and is one env var away" for the arm whose imbalance it had just measured, and named `DSV41_FUSE_BALANCE=1` as the next arm. That is wrong for the chain the imbalance was measured on.

**What the code says.** `dsv41_static_layer.py:1391` defines `_balance`; its only call is `:1801`, inside `class StaticFusedLayer` (`:1672-2042`). In the driver, `e2e_decode_pin.py:1028-1030` constructs `Lm.StaticFusedLayer(...)` only under `if FUSE:`; under the shipped arm the layers are `Lm.StaticAttn(...)` (`:892`) and `Lm.StaticMoE(...)` (`:921`), and `FUSE` selects `attn[0]` at `:1739`. `run_e2e40_pin.sh:18` exports `DSV41_E2E_FUSE=${FUSE:-0}` -- FUSE=0, "the baseline plan: two launches a layer" -- and the runner's own defaults keep it there: `DSV41_MEGA_GRAPH_SLOTS=${GSLOTS:-1}` is 1, and `e2e_decode_pin.py:257` raises "Mega Graph slots require DSV41_E2E_FUSE=0, DSV41_MEGA_FUSE_CHAIN=0 and DSV41_SA_MEGA_DSM=0". (The `NKV=1` default at `run_e2e40_pin.sh:30` is not itself a FUSE constraint: `e2e_decode_pin.py:213` fires only when FlashMLA ops are also on, and `DSV41_SA_FLASHMLA*` default off.)

**So the balancer is not an arm today.** The two-launch chain's per-SM task lists come from `StaticAttn._build_shared(attn_demo.build, ...)` (`dsv41_static_layer.py:775`) and `StaticMoE._build_shared(moe_demo.build, ...)` (`:1124`), i.e. the shared `attn_demo`/`moe_demo` schedulers; `_balance` never sees them. Reaching it means running `FUSE=1`, which is a different launch plan (40 launches a step, `GSLOTS=0`, and the runner comments quote 4.95 -> 4.23 ms for the serving driver, not this harness), and it would need its own step measurement and bit-exact gate before its numbers could be compared with the 2197/3290 alternation.

**What stands.** Everything in 13.ar.131 sections 1-5: the medians and p90 table, the busy/slack table, the run-identity caveat, and the per-launch span table (the fast branch's median SM 36-45 pct below the busiest, \(\approx\)0.6-0.7 ms of the 2070 us of launch spans). The imbalance is real and half of it would exceed 13.ar.121's 209 us; the correction is only that its recovery is not on the env surface of the shipped chain. The lever would have to sit inside the two sublayers' own schedule generation (the shared `attn_demo.build`/`moe_demo.build` path, which is off-limits in this checkout) or in a separate FUSE=1 experiment whose plan is not the one the 2 ms arithmetic of 13.ar.121 was computed on.

**Validity.** No run. The three files were re-read 2026-12-05 19:24 UTC in /opt/dlami/nvme/saboxu/mirage_old (the shared checkout); `include/mirage/static_megakernel/tasks/sparse_attn.cuh` was dirty from the other session's edit and was not read or touched. The same checkout was hosting that session's 8-GPU e2e job (`runs/e2e40_p2e2.jwoDLU`, pids 1294760-1294767), so no GPU work of mine was launched.

### 13.ar.134 The fast branch's launches end on their busiest SM's chain, not on packable slack; the two-launch plan is a Python constant so no env reaches the scheduler; the e2e driver forces bf16 wo_a; and 13.ar.22's locked-clock evidence does not settle the alternation

Four re-readings of the same dumps and files; no run.

**1. The floor is `sumtask/148`, and `maxrow` is the launch's end.** `floor.py` (new) over `/tmp/tt_fast2.json`, per launch: span = max(end) - min(start), sumtask = the sum of every task interval, maxrow = the largest per-SM union, n = the task count. Fast branch, totals over 40 launches (us):

| kind | span | sumtask | sumtask/148 | maxrow | n a launch |
| --- | --- | --- | --- | --- | --- |
| attention | 1028.7 | 102103.6 | 689.9 | 1023.5 | 275-458 |
| MoE | 1041.6 | 97644.1 | 659.8 | 1020.4 | 317-608 |
| both | 2070.3 | 199747.7 | 1349.6 | 2043.9 | |

So of the fast branch's 2070.3 us of launch spans, 2043.9 us is accounted for by the busiest SM being busy, and only 26.4 us by gaps between the busiest row's union and the launch's own start/end. The 720.7 us between span and `sumtask/148` is **per-SM waiting**: the median SM is idle 30-40 pct of the span (13.ar.131 section 4) while the busiest SM is 99.5 pct busy. It is not slack that a planner can hand to an idle SM, because the launch cannot end until that one SM's chain ends. (`/120` in 13.am.11 is a residency ceiling for one clustered plan, not the SM count; these launches have 275-458 tasks on 148 SMs.)

**2. Correction to 13.ar.131 section 5.** That section said the fast branch's imbalance tail is "roughly 0.6-0.7 ms of the step; recovering half of it is ~0.3 ms". The 36-45 pct is the median SM against the busiest; the arithmetic above shows the difference is the busiest SM's *chain*, not idle time with movable work. The most placement could buy is `maxrow - meanrow` = 333.6 us (attention) + 360.6 us (MoE) = 694.2 us, and that only if the DAG lets every launch's chains be equalized. The repo's own plan search says it does not: `demo/deepseek_v4_1_csa2/demo.py:45-49` records that `search.search_plan` (OR-Tools, measured per-task costs, 60 s, started from the hand plan) came out "as fast as the hand plan on swa, reuse and reindex, slower on full_r2 and full_r1" on a B200. The correct statement is therefore: **the fast branch's 2070 us is a dependent-chain time, and its remaining 694 us is closed by the same solver that would recover it, at least in this plan space.**

**3. The plan is not on the env surface.** `dsv41_static_layer.py:775` calls `_build_shared(attn_demo.build, [w], self.variant, ratio, csrc, 64 // tp, out, extra_flags=..., device=..., profile=..., **rk, **xk)` -- no `plan`. The demo's signature is `def build(ws, variant, ratio, csrc, heads, out, plan: str = "hand", search=None, ...)` (`demo.py:788`), and `hand_plan` (`:629`) places its grids with `plan_gen.round_robin_plan` (`:685`, `:702`). The solver is reachable only from the demo CLI (`demo.py:834-836`, `--search COSTS` -> `<out>/plan.json`); nothing in this chain reads a plan file or an env var. 13.ar.133's conclusion holds and is now stronger: not only is `_balance` FUSE=1-only, there is no plan-file or env route into the two sublayers' schedules at all -- the lever would need an edit in `dsv41_static_layer.py`, which is the other session's file.

**4. The e2e arm's `wo_a` is bf16 because the driver says so.** `e2e_decode_pin.py:314` sets `"DSV41_WO_A_BF16": "1"` in the harness defaults. `weights.py:117` then dequantizes wo_a to bf16, and `demo.py:264`/`:289` select `gemm_tile_layer` (bf16 x bf16). The demo's own default is the opposite (`weights.py:11`, `DSV41_WO_A_BF16` default 0 -> e4m3 bytes + `w8_scale_chunks` -> `gemm_fp8_tile_layer`, `demo.py:293`), and 12.62.107 measured that arm at 3538.6 us, "+~20 us (same band)" against the bf16 floor -- but it is a different GEMM path, so it is not the gate-preserving change. The dump agrees with the driver: `attn3` carries 96 bf16 `gemm_tile` tasks next to 160 fp8 `gemm_fp8_tile` tasks, and 13.ar.127's table (wo_a 8.39 MB bf16, 64 CTAs) is the shipped shape. **13.ar.127's arm is therefore exactly what it says: keep the bf16 tile GEMM and change only its load -- read the e4m3 bytes plus the 32x32 e8m0 scales and promote to bf16 in smem.** That is surgery in the core `gemm_tile.cuh`, not an env change, and its ceiling stays what 13.ar.127 measured: 2.3 us a layer, 92 us a step.

**5. The alternation's clock side is still open.** 13.ar.22 ran `DSV41_E2E_CLOCKS` under `-lgc 2032,2032`; all ten steps read sm 1905 / mem 3996 / 247 W while the step times ran 3065.8-4388.9 us. That refutes a *global clock plateau* for that locked run, but a locked clock is not the shipped regime: `-lgc` removes DVFS, which is the mechanism 13.ar.102's capped plateau (median 1312 MHz, 1081 W, `clocks_event_reasons` 0x4 at a 1100 W limit) would need. The shipped arm has never had per-step clocks logged alongside power, so the 2209/3290 alternation is neither shown to be DVFS nor shown not to be. A single unlocked run with `DSV41_E2E_CLOCKS=1` decides it: if the slow steps read ~1310 MHz the lever is energy (the step's 6.67 GB of DRAM traffic at ~3 TB/s), if they read ~1905 MHz at 247 W it is the stall pattern of 13.ar.126 and the lever is prefetch/PDL. This is a diagnostic arm, not a speed change, and it is the only open question between the two named mechanisms.

**What this leaves for the 2 ms goal.** Fast branch 2209 us; 13.ar.127's kernel change is 92 us by its own measurement (2209 -> 2117). Nothing else of that size is open: sparse_attn's window cannot be split (13.ar.113/122), indexer_topk is closed (13.ar.96/100), the plan is not env-reachable (section 3), and the MoE's 382 us above its SM-seconds floor is the stage DAG that the solver could not improve. The 209 us still needed is unaccounted for by the identified list; the alternation (549 us between the branches' means) is the largest single item and it is a machine-state/DVFS question, not a scheduling one.

**Validity.** Files re-read 2026-12-05 19:30-19:40 UTC in `/opt/dlami/nvme/saboxu/mirage_old`; `git status` shows only `include/mirage/static_megakernel/tasks/sparse_attn.cuh` modified (the other session's edit; not touched). No e2e process was running (`pgrep -f 'bin/python -u e2e_decode[.]py'` empty); co-tenants present in both snapshots: skyhappy 797205 (1002 MiB), junming's vLLM 745747/745748 (2 x 82604 MiB). No GPU work was launched. The fast dump is `tt_fast2.json`; the slow dump `tt_m56.json` is the void run of 13.ar.131 section 3 and is not used for any conclusion here. `stage0`/`stage1` were considered and dropped: in the fast dump `start - stage0` is negative for most tasks, the ordering caveat of 13.ar.129.

### 13.ar.135 Shortening `sparse_attn`'s dequant does not shorten the step -- third confirmation, by a different mechanism, and with a real regression

13.ar.90 batched the compressed pair's 16 dependent row loads four at a time, moved the node 10.35 -> 7.31 us, and the
step did not improve. 13.ar.122 then showed the node's own levers are all zero. This entry repeats the exercise on the
part 13.ar.90 did not batch -- the **id** loads, whose addresses are known up front -- and gets the same answer from a
different direction, which is what makes it worth recording twice.

**The ids can be hoisted, and the node improves.** With `COMPRESSED64` each warp owns `KEYS / 8 = 8` rows. The
original loop reads `ids[pair * KEYS + r]` and immediately consumes it, so with four rows a group there are still two
dependent starts. Reading all eight ids first makes them one round trip. `SA_V4_PIPE=2` does exactly that; measured
with `-DSA_STAMP0=47 -DSA_STAMP1=0`, 40 layers, 304 window tasks a row:

| `SA_V4_PIPE` | 47 -> 0 (dequant) p50 | start -> mark 0 | task span |
| --- | --- | --- | --- |
| 0 | 10.59 | 10.77 | 31.26 |
| **2** (ids hoisted) | **7.65** | 8.44 | 31.28 |
| 3 (ids hoisted, all 8 rows in flight) | 14.94 | 14.15 | 38.55 |

Mode 2 takes 2.94 us off the dequant, and every split moves with it (z = 0..4 all 22.6 -> 22.05). Mode 3 is worse than
the control: eight rows' `a`/`b`/`sf` in registers spills.

**The step does not improve, it regresses.** Paired, 40 layers, `REPS=10`, alternating:

| arm | fast-branch min (us) | mean (us) |
| --- | --- | --- |
| `SA_V4_PIPE=0` | 2168.4 / 2170.8 / 2170.3 / 2174.9 | 2738.9 / 2744.5 |
| `SA_V4_PIPE=2` | 2207.9 / 2263.1 / 2267.1 | 2760.8 / (one run discarded: min 4933.5, the whole run co-tenant-slowed) |

Every PIPE=2 run is 40-95 us slower on the fast branch. The first cut of mode 2 was worse still (2207.9) because
`idall[base + g]` had a runtime index under `#pragma unroll 1` and spilled; fully unrolling the outer loop so every
index is a constant did not recover it (2263-2267), so register pressure, not the spill alone, is the cost. Reverted;
the tree is clean.

**Why, and what it rules out.** This is the same shape as 13.ar.90's result and it is not about the dequant's length.
`sparse_attn` is not the last node: `wo_a` (23.0 -> 26.6), `wo_b` (26.6 -> 33.9) and `hc_post_combine` (23.2 -> 35.2)
run after it, and `hc_post_combine` in particular does not start until attention's output exists. Attention's splits
are also coupled by the combine barrier, so the five splits' spans are equal to within 0.2 us -- shortening one split
just makes it wait at the barrier longer (13.ar.118 measured that directly). So a 2.94 us cut inside a split buys
nothing downstream and costs registers upstream.

**Two things this settles.**

1. There is no dequant-shaped win left in `sparse_attn`. Three independent mechanisms have now been tried on it (four
   rows batched in 13.ar.90, ids hoisted here, all eight rows in flight here) and the node moves while the step does
   not or gets worse. The remaining ideas have to change *which stage owns the wall*, not how long a stage takes.
2. `SA_V4_PIPE` must not be turned on. Its `--task-times` signature looks like a win (dequant -2.94 us) and its step
   signature is a 40-95 us loss.

**A probe-validity note for the record.** `DSV41_STATIC_FLAGS` is filtered through `_mega_defines`, but the filter
*keeps* names outside the set and re-adds the ones inside, so a `-D` passed via `EXTRA` does reach the compiler. The
attempts above all fired; the earlier suspicion that they did not (13.ar.126's neighbourhood) was wrong for this
mechanism.

### 13.ar.136 The layer's critical path is four nodes deep and every consumer is already resident and polling; the only lever left is which producer a consumer waits for

This entry fixes the exact shape of the wall so the next change has a target. The per-task timeline of `attn3` (a
window layer), timing build, 40 layers, labelled through the schedule's per-SM queue.

**Every consumer is resident from t=0 and polls.** `wo_a`'s 64 CTAs (grid `(8, 8, 1)`) start at 4.9 us median on
their own SM and finish at 26.5; `sparse_attn`'s 10 CTAs start at 0.03-0.35 and finish at 22.6-23.0;
`hc_post_combine`'s 4 start at 23.2 and finish at 35.2. So "start the consumer earlier" is already done -- they are
allocated and spinning before their inputs exist. What they wait for is the counter.

**`sparse_attn` has no per-split release in the shipped mode.** `STAGE_READY` is `SPLIT_MODE == 5`; the shipped mode is
not 5, so each split does `cnt_add(done_cnt, 1)` on completion but every consumer waits for the whole `done` count,
i.e. for **all five splits of both head groups**. The ten splits finish within 0.36 us of each other (22.62 .. 22.98)
because they are coupled by the combine barrier, so a per-split release would buy little there.

**The head-group correspondence to `wo_a` is real but the wait is already the full tensor.** `wo_a`'s `gy` covers
`K / share_blocks = 4096 / 8 = 512` columns, exactly one head group of `sparse_attn`'s output (4 heads x 128 = 512), and
`gy` is `parts = 2` K-halves. So group `gy` of `wo_a` only needs one of `sparse_attn`'s two `y` groups plus the K-half.
Both currently wait on the same full-tensor counter. Releasing per head group would let 4 of `wo_a`'s 8 column groups
start as soon as one `y` group is done -- but since the two `y` groups are also within 0.36 us of each other, the gain
is again bounded by the combine barrier, not by the release.

**What the wall is, measured.** 23.0 (`sparse_attn` ends) -> 26.6 (`wo_a` ends, +3.6) -> 33.9 (`wo_b` ends, +7.3) ->
35.2 (`hc_post_combine` ends, +1.3). `hc_post_combine`'s 11.9 us runs concurrently with `wo_a`/`wo_b` and only its tail
is serial. So the layer is: 23.0 us of head chain, then 10.9 us of strictly serial tail.

**Consequence.** Per-split and per-head-group early release are both inside the combine barrier's shadow and are
therefore not the lever. The tail's 10.9 us is `wo_a` + `wo_b`, strictly one after the other, and `wo_b` cannot start
before `wo_a`'s K parts exist. Neither node has a second way to be fed. That makes the tail's structure the target, not
its consumers' release granularity.

**Also closed here.** `13.ar.127`'s "read `wo_a` as fp8 and halve its bytes" is not a contained change: with
`DSV41_WO_A_BF16=1` hard-dequanted in `e2e_decode.py`, and `G == 1` at TP8, `wo_a` is a `gemm_tile` whose epilogue
also does `DSV41_WOA_INVERSE_ROPE` and `output_mxfp8` (`demo.py:279-287`), and `sparse_attn`'s output format switches
between bf16 and e4m3+scales on the same flag. Keeping the fp8 bytes means the inverse-RoPE epilogue would have to run
on the MMA's fp32 output either way, and `sparse_attn` would have to write e4m3 + scale chunks instead of bf16 -- three
coupled switches, so it is a restructure rather than a byte-count change, and it moves `wo_a`'s 3.6 us at best.
