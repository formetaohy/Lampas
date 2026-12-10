# GPU 写者证明体系设计报告

对应开发计划「宿主写追踪 baseline 消除」条目：

> 【性能】宿主写追踪 baseline 消除：经审计修正前提——shadow 与 real 直接 diff 不成立（real 含扫描回写，恰是要测的写）。真问题为 GPU 写者证明体系：静态证明内存无 GPU 写者时可直接 shadow-real 对比，不可证明时需设计写者区域读回重归因方案。先完成设计再落地。

本文是落地的设计依据：全部论断带源码证据（文件:行号），两个核心审计结论在 §2 与 §6 对原文前提做出再次修正。

---

## 0. 结论速览

1. **baseline 在 CPU-only 字节上与 real 逐字节等价**。审计原文「real 含扫描回写，恰是要测的写」描述了 real 的真实成分，但漏掉了对称事实：baseline 的更新 memcpy 与 real 的回写 memcpy 拷贝的是**同一批字节、同一份内容、同一个时机**（watch.rs:454-485：写回 real 在 462-468、更新 baseline 在 479-485，源是同一份 `bytes`）。因此在没有 GPU 写、且写回覆盖完整时，`diff(shadow, real) ≡ diff(shadow, baseline)`，**包括中间写检测在内的全部语义零差异**（§2）。baseline 消除在可证明内存上是纯收益、无保真回归。
2. **真正的障碍只有 GPU 写**，且其破坏方式是双重的：不但制造假 CPU 写（回放注入错字节），写回 memcpy 还会**用 shadow 的陈旧内容覆盖 GPU 刚写的数据**，直接污染**本次捕获的实时执行**与帧末快照。假阳性（误判无写者）是活动性损坏，远比假阴性昂贵，证明体系必须以**绝对保守**为唯一取向（§9.1）。
3. **「写者区域读回重归因」在数学上不成立**：GPU 读回的内容是 real 内容的逐字节复制品，四元组（real/读回/shadow/baseline）内容比较不携带任何超出 `real==shadow?` 谓词的额外信息；GPU 写与 CPU 写产生的字节在值层面不可区分。归因只能来自**来源追踪（provenance）**——即写者日志。§6 给出 t1/t2 交错的全排列证明。
4. 推荐架构：**区间级写者日志（writer journal）+ 页级扫描判决**。可证明页走两拷贝快路径（shadow-real diff、无 baseline、无基线 memcpy）；不可证明页**保留现状 baseline 慢路径**——慢路径对「GPU 写字节上的 CPU 写」保真，任何读回方案都做不到这一点。原计划的「读回重归因」降级为可选的 P3 研究项（时间隔离区协议），不进主线。
5. 落地前必须先修复四个**既有脏追踪缺口**（push descriptor 存储写、descriptor buffer 动态采集的时效性、framebuffer 附件粒度、host image copy 无脏注记），否则证明体系会把同一批缺口放大成活动性数据损坏（§4.4）。

---

## 1. 现状机制审计

### 1.1 三拷贝 watch 体系

`crates/lampas-capture/src/watch.rs` 中 `Watch` 结构（watch.rs:32-42）：

```
shadow:   platform::Block       应用视图，两个虚拟地址映射同一物理页：
                                app 视图（给应用的指针，PAGE_NOACCESS/PROT_NONE 保护）
                                ops 视图（层内部读写用，始终可写）
baseline: platform::LazyBlock   扫描基线，页粒度懒提交
states:   Vec<AtomicU8>         每页状态：PROTECTED(0)/OPEN(1)/SCANNING(2)/DIRTY(3)（watch.rs:14-17）
mappings: Mutex<Vec<Mapping>>   {offset, size, real} —— offset/size 是内存对象偏移，
                                real 是驱动 vkMapMemory 返回的真实指针（watch.rs:20-24）
```

关键机制：

- Windows 后端用 `CreateFileMappingW + 两次 MapViewOfFile` 制造 coherent 双视图（watch_windows.rs:46-84），`PAGE_NOACCESS` 保护（watch_windows.rs:98），向量化异常处理（watch_windows.rs:224-242）。POSIX 用 memfd/shm + 双 mmap + `PROT_NONE` + SIGSEGV 链（watch_posix.rs:66-112, 268-285）。
- 应用对 shadow 首次触碰触发 fault：`faulted()` 按页状态分派（watch.rs:169-205），PROTECTED 页经 `refresh_page` **从 real 拷贝整页进 shadow，再把 shadow 整页拷进 baseline**（watch.rs:59-85）后打开——baseline 是「fault 时刻的 real 内容」，不是「上次扫描时刻」的内容。这个细节对 §2 的论证很重要。
- 扫描 `scan()`→`scan_watch`（watch.rs:289-304, 380-525）：脏页先 seal 再认领为 SCANNING（watch.rs:398-412），对认领页做 u64 车道向量 diff shadow 与 baseline（watch.rs:424-435 + collect_diff watch.rs:351-378，连续差异合并成段），对每个差异段：memcpy 写回 real（经 `real_spans` 平移，watch.rs:456-469）、memcpy 更新 baseline（watch.rs:478-485）；写不进的字节进 `uncovered`（watch.rs:471-477，hostwrite.rs:136-141 对 uncovered 发警告）。
- 扫描结束：SCANNING 页 reprotect（shadow `MEM_RESET` 丢弃 + baseline `decommit` 释放，watch.rs:487-511）；扫描期间并发 fault 的 DIRTY 页重新 open 并入 dirty 队列下次重扫（watch.rs:499-509）。
- 写回与设备可见性之间还有一道闸：写回前等待引用该内存的在飞读回（`reads_referencing_memory`，watch.rs:444-451，定义 state.rs:4311-4320）——capture 自己的快照拷贝不会与写回竞争。
- 非 coherent 内存的 `vkFlushMappedMemoryRanges` 由扫描侧代发（watch.rs:512-520 + coherence.rs:158-171）。

### 1.2 扫描触发点（全部同步点）

| 触发点 | 证据 |
|---|---|
| vkQueueSubmit / vkQueueSubmit2（捕获中与非捕获中都扫） | queue.rs:480, 520；提交计划内 frame.rs:441, 463 |
| vkQueuePresentKHR | queue.rs:832，frame.rs:400 |
| vkQueueBindSparse | queue.rs:689 |
| vkFlushMappedMemoryRanges / vkInvalidateMappedMemoryRanges | object.rs:2625, 2643 |
| fence/semaphore/queue/device wait 系 | wait.rs:163, 194, 216, 229, 249 |
| vkUnmapMemory / vkFreeMemory / 内存对象销毁（finish_memory 终扫） | object.rs:2361-2372, 2564-2577, 2599-2610 |
| prepare_flush / 设备销毁收尾 | frame.rs:841-872, entry.rs:880 |

每次扫描 = 全部 watch 内存全部 OPEN 页的**整页 diff(shadow, baseline)** + 差异段写回 memcpy + baseline 更新 memcpy + reprotect 时的 MEM_RESET/decommit 系统调用。扫描频率等于应用的同步点频率——ring buffer 引擎每帧可能有数十次 submit/wait。

### 1.3 写归因与消费

- `commit_sweep`（hostwrite.rs:114-142）：扫出的字节段经 `attribute_segment` 按 `memory_owners` 归属表（state.rs:470-473, 1850-1863）切到资源坐标，未被任何非稀疏资源覆盖的部分以内存对象自身名义记录（hostwrite.rs:86-106）。稀疏资源不参与归属（hostwrite.rs:20-22）——其内存段天然落到内存级归因。
- 同时写入两张表：`host_write_ranges`（内存级永久区间表，hostwrite.rs:120-123，结构见 state.rs:1061-1094）与 dirty tracker 的内存级注记（hostwrite.rs:124 → dirty.rs:253-263）。
- `Record::HostWrite` 记录进帧流（hostwrite.rs:161-169）。
- lampas-frame 侧 walker 把 HostWrite 折成 `ResourceEdge::write_span` 写边（lampas-frame/src/frame.rs:1653-1670），verify 的写覆盖统计包含它（lampas-replay/src/verify.rs:243-258）。
- lampas-replay 侧按 sequence 把 HostWrite 切进提交间隙，staging 后经 `vkCmdCopyBuffer` 注入目标内存（replay.rs:4639-4676, 4700-4705；record_host_write_copies 在 replay.rs:795 起）。**误归因的字节会被逐字节注入回放，直接制造错内容**。

### 1.4 与增量快照体系的交叠

- 帧末快照 `Route::Host`：凡 `host_write_ranges` 命中的内存范围，直接 CPU 读 **real 指针**（readback.rs:2035-2044 的选路、2840 的 `real_at`、2871-2873 的拷贝）。这依赖扫描写回已把 CPU 写刷进 real——快照前必有扫描（frame.rs:841-872）。
- GPU 读回裁剪：dirty tracker 内存级注记 → `clip_memory`（dirty.rs:860-897），帧末 `consume_memory_ranges` 消费（readback.rs:1304-1322）；基线快照存于 `MemoryBaseline`（dirty.rs:700-743），`baseline_memory_view` 供拼接（readback.rs:1615-1623）。
- **两套基线并存**：watch 的 LazyBlock（CPU 写检测）与 dirty 的 MemoryBaseline（快照增量）各自独立持有内存副本，但生命周期、粒度、消费语义完全不同，不能互相替代（§8）。

---

## 2. 关键前提重审：real ≡ baseline 的逐字节等价

这是全文最重要的推导。审计原文正确指出了 real 含有扫描回写，但结论方向需要再次修正。

### 2.1 不变量

对字节 b（处于某个活动 mapping 覆盖内、且所在页已被 fault 打开），在每次扫描结束时刻定义：

```
INV(b):  real[b] == baseline[b] == 「b 上最近一次被扫描检测到的 CPU 写的值」
         （从未写过则为 fault 时刻 reseed 的初值）
```

**归纳证明**：

- **fault 时刻（归纳基础）**：`refresh_page` 先 `real → shadow`（watch.rs:63-76），再 `shadow → baseline`（watch.rs:77-84）。三者逐字节相等，INV 成立。
- **两次扫描之间**：CPU 写只落在 shadow（real/baseline 不被触碰——应用拿到的只有 shadow 指针，`record_memory_map` 把返回指针换成 shadow 地址，state.rs:2199-2234）。diff(shadow,X) 对任意参照 X 都恰为「本代 CPU 写」，INV 两端同步保持相等。
- **扫描时刻（归纳步骤）**：扫描检测 `D = {b : shadow[b] ≠ baseline[b]}`（collect_diff，watch.rs:351-378）。对 b∈D：
  - 写回 `real[b] := shadow[b]`（watch.rs:462-468，源为差异段字节 `bytes`）；
  - 基线 `baseline[b] := bytes`（watch.rs:479-485）——两段 memcpy 的源是**同一份 `bytes`**（watch.rs:434 从 shadow 拷出的差异段），**real 与 baseline 被同步刷成同一值**。
  对 b∉D：real/baseline 均不动，相等性保持。∎

**推论 1（零回归）**：在无 GPU 写、无 uncovered 写回失败的字节上，`diff(shadow, real) ≡ diff(shadow, baseline)` 在每次扫描的每个字节上逐字节成立。baseline 是 real 的**逐字节冗余副本**，消除它不改变任何一次扫描的任何一条 HostWrite 记录。

**推论 2（中间写疑问消解）**：设 CPU 在扫描间对 b 连写 v1、v2（v1≠v2）。baseline 方案同样只能看到 v2——**两方案的参照都在扫描时刻采样**，中间值 v1 本就不可见。而当两次写之间隔着一次扫描时，v1 已被检测并同步进 real 与 baseline，随后 real[b]=v1 ≠ v2=shadow[b]，v2 照样被检测。唯一坍缩情形是 v2 与 v1 逐字节同值——内容相同、不产生内容差异，无害。**不存在「real 含回写导致写丢失」的回归**：回写字节与被覆写字节逐字节同值时 diff 才不报，此时也无内容可丢失。审计原文把「real 含回写」当作 shadow-real diff 的反例，该反例不成立——回写恰恰是把 real 同步成 baseline 的机制。

**推论 3（GPU 写的真实破坏方式）**：GPU 写 G 落进 real 但**不进 shadow/baseline**（GPU 只认驱动映射）。INV 在 b 上断裂：real[b]=G ≠ baseline[b]。此后：
- baseline 方案：diff(shadow, baseline) 不受影响，G 对 CPU 写检测**不可见**（这正是三拷贝体系的设计意图）；下次 reprotect→fault 时 reseed 会把 G 吸收进 shadow+baseline，依然无假阳性。
- shadow-real 方案：real[b]=G ≠ shadow[b] → **假阳性 CPU 写**；更糟的是写回 memcpy 会把 shadow 的陈旧值盖回 real[b]，**实时销毁 GPU 刚写的数据**（watch.rs:462-468 的写回不设防）。帧末 Route::Host 直读 real（readback.rs:2871-2873）读到的也是被污染的内容。

所以证明体系的正确命题是：**byte b 在扫描区间内无 GPU 写 ⇒ INV 保持 ⇒ shadow-real diff 安全；反之必须走 baseline 慢路径**。

### 2.2 等价性的两个例外（必须在设计中处理）

1. **uncovered 写回**：b 无活动 mapping 覆盖时，real 不更新但 baseline 更新（watch.rs:471-485：覆盖不足时进 `sweep.uncovered`，但 baseline memcpy 照做），INV 断裂。此后 real 方案会在每次扫描重复报告同一段「写」；baseline 方案只报一次。影响面：应用 unmap 后仍持指针乱写（非法但存在）、或 memory 仅部分映射。处理见 §5.3。
2. **reseed 时机**：baseline 是「fault 时刻」采样而非「上次扫描」采样——但如上归纳所示，两方案在每次扫描点依然逐字节一致，reseed 语义差异不构成 diff 差异。它只影响「GPU 写被吸收」的边界，对 CPU-only 字节无影响。

---

## 3. GPU 写途径全枚举与其在 lampas 的观测现状

判定原则：对每条途径回答两个问题——(a) 该写的目标资源+区间在 emit 体系里能否精确归属；(b) 若不能，保守处理是什么。拦截闭环的基础：**coverage.rs:23-88 的 `unmodeled_commands!` 表 + coverage.rs:90-131 的通用 vkCmd 陷阱**，任何未建模 `vkCmd*` 在捕获中直接 `std::process::abort()`（coverage.rs:137-142）——**未建模即不可能发生**，这把枚举从「开放式」变成「封闭式」。残余风险见 §3.3。

### 3.1 逐条枚举

| # | 途径 | 写目标 | lampas 观测 | 归属精度 | 证据 |
|---|---|---|---|---|---|
| 1 | vkCmdCopyBuffer/2 | 目标 buffer，region 精确 | WriteNote::bytes 逐 region | **精确** | transfer.rs:46-53, 86-93 |
| 2 | vkCmdCopyImage / CopyImageToBuffer 等图像拷贝 | 图像 cell | WriteNote::image | 图像 cell 级（内存级=绑定跨度，稀疏经归属表） | transfer.rs:224 起 |
| 3 | vkCmdBlitImage / ResolveImage | 图像 | 同上 | 同上 | transfer.rs:361, 508 起 |
| 4 | vkCmdClearColorImage / DepthStencil | 图像 | WriteNote::image | 同上 | transfer.rs:766 起 |
| 5 | vkCmdFillBuffer | buffer，区间精确 | WriteNote::bytes | **精确** | transfer.rs:862 起 |
| 6 | vkCmdUpdateBuffer | buffer，区间精确 | WriteNote::bytes | **精确** | transfer.rs:890 起 |
| 7 | vkCmdClearAttachments | 当前附件图像 | `WriteNote::image(image, range)` 按 view range | 附件 view 粒度 | render.rs:497 |
| 8 | render pass 附件 store / loadOp-CLEAR / resolve | 附件图像 | 动态渲染：storeOp STORE/NONE 或 loadOp CLEAR 即注记附件 view range（render.rs:81-97）；经典 render pass：begin 时刻保守注记——有 view range 用 range、无则整图，framebuffer 路径整图（render.rs:407-454） | 粗（附件/整图级） | render.rs:81-97, 434-453 |
| 9 | storage image / storage buffer / storage texel 着色器写 | 任意着色器可达资源 | `state.shader_writes = true` 于**一切** draw/dispatch/trace（draw.rs:26, 48, 72, 102…），提交时 `merge_scan_writes` 对 recording 内绑定过的**全部** storage 类描述符目标注记整个资源跨度（dirty.rs:312-338，collect_storage_targets 在 dirty.rs:551-587） | **极粗**（有任意 shader 写 ⇒ 所有绑定 storage 目标全跨度） | draw.rs:26 起；dirty.rs:294-339 |
| 10 | mesh/task 输出 | 同普通 draw（附件+storage） | 同 #9（mesh draw 同样置 shader_writes） | 同 #9 | draw.rs |
| 11 | ray tracing 着色器写（trace rays） | 同 #9 | trace_rays 系列置 shader_writes | 同 #9 | draw.rs / command.rs trace 系列 |
| 12 | AS 构建输出（build） | AS backing buffer | `WriteNote::bytes(backing, backing_offset, u64::MAX)`——写满 backing 自偏移起全部 | 精确到 backing | rt.rs:270-278；WriteNote 枚举仅 Bytes/ImageCells 两态（state.rs:578-622） |
| 13 | AS 构建 scratch 写 | scratch buffer | `WriteNote::bytes(scratch, 0, u64::MAX)`——整 scratch 保守 | **精确到 scratch 对象**（粒度过整 buffer） | rt.rs:263-269 |
| 14 | vkCmdCopyAccelerationStructureKHR | dst backing | `WriteNote::bytes(backing, backing_offset, u64::MAX)` 同构建 | 精确到 backing | rt.rs:412-441 |
| 15 | vkCmdWriteAccelerationStructuresPropertiesKHR/NV | query pool（非内存对象） | 不涉及内存写 | n/a | rt.rs:574-593 |
| 16 | vkCmdCopyQueryPoolResults | dst buffer，字节数按查询类型/stride/flags 推算 | WriteNote::bytes 精确 | **精确** | sync.rs:416-433 |
| 17 | vkCmdWriteBufferMarkerAMD | buffer+offset，4 字节 | WriteNote::bytes 精确 | **精确** | transfer.rs:925-951 |
| 18 | vkCmdCopyMemoryIndirectKHR/NV | 地址表间接任意内存 | **未建模 → abort** | n/a | coverage.rs:38-41 |
| 19 | vkCmdDecompressMemory(NV/IndirectCount) | buffer | **未建模 → abort** | n/a | coverage.rs:49-50 |
| 20 | device generated commands（preprocess/execute） | preprocess 写间接命令 buffer | **未建模 → abort** | n/a | coverage.rs:63-68 |
| 21 | transform feedback 写 | XFB buffer | **未建模 → abort** | n/a | coverage.rs:25, 32, 61 |
| 22 | video decode/encode 输出 | 图像/位流 buffer | **未建模 → abort** | n/a | coverage.rs:26, 36, 48, 59, 62 |
| 23 | micromap/cluster/分区 AS（NV/EXT） | buffer | **未建模 → abort** | n/a | coverage.rs:33-35, 42-44, 87 |
| 24 | optical flow / tensor / graph / cuda launch / cooperative vector | 多种 | **未建模 → abort** | n/a | coverage.rs:37, 45-47, 51-55, 66 |
| 25 | vkCmdDrawIndirectByteCountEXT / WriteBufferMarker2AMD / UpdatePipelineIndirectBufferNV / SetCheckpointNV | buffer | **未建模 → abort** | n/a | coverage.rs:58, 85-86, 71 |
| 26 | 间接命令参数（draw/dispatch indirect） | **读**非写 | indirect2 体系，读回解析 | n/a（读） | indirect.rs:12-69 |
| 27 | vkCmdCopyAccelerationStructureToMemoryKHR / vkCmdCopyMemoryToAccelerationStructureKHR（host 或 cmd） | 任意设备地址内存 | **已建模但 blocker**：`blocker_now` 使捕获非法化（command.rs copy_acceleration_structure_to_memory 分支）；合法捕获中不存在 | n/a | command.rs；dispatch.rs:315-318, 330-333 |
| 28 | query pool 结果存储（Begin/End/WriteTimestamp） | query pool 内部存储 | 非内存对象 | n/a | — |
| 29 | descriptor buffer 内容 | host 端 CPU 写（vkGetDescriptorEXT 抄写进 host 内存） | **GPU 只读**描述符 buffer；CPU 写侧经 vkGetDescriptorEXT 由 capture 记录（object.rs:886-910） | n/a（非 GPU 写） | descriptor.rs:133-215 |
| 30 | VK_EXT_host_image_copy（copy_memory_to_image 等） | **驱动内部代写图像内存**，host 同步 | 记录 HostImageEvent 但**不产生任何内存级脏注记**（hostimage.rs 全文无 transfer_writes/dirty 注记） | **缺口 G4** | hostimage.rs:94-341 |
| 31 | present/交换链合成器写 | swapchain 图像（WSI 私有 backing） | swapchain 图像 backing 不可被应用 vkMapMemory，**永不进入 watch 集** | n/a | — |
| 32 | 外部内存 API（CUDA/D3D/RDMA 导入导出后由外部代理写） | 任意被导出内存 | **不可观测**：export 后外部实体可经外国句柄写同物理页 | **不可证明 ⇒ 毒化** | feature.rs:167 显示 RDMA 特性被识别 |
| 33 | BDA / physical storage buffer 指针写 | 任意 SHADER_DEVICE_ADDRESS buffer | buffer 创建即记录 usage（object.rs:134-144 + model object.rs:279-286）；地址表注册（state.rs:1888-1915）；但 shader 经裸指针写**无法归属** | **不可归属 ⇒ 毒化** | state.rs:1878-1885；plan.md:9 确认 |

### 3.2 观测缺口汇总（影响现有 dirty 追踪、更影响证明）

- **G1 push descriptor**：`emit_push_descriptor_set` 只做 `note_binding_resources`（归属快照目标用，descriptor.rs:298），**不把目标注册进 `state.descriptor_sets`**。`merge_scan_writes` 只从 `scan.descriptor_sets`/`scan.descriptor_buffers` 收集 storage 目标（dirty.rs:312-335）⇒ push descriptor 绑定的 storage buffer 被 shader 写时**完全没有脏注记**。现有增量快照已受损失（漏读回），证明体系若直接复用将产生假「无写者」证明。
- **G2 descriptor buffer 时效性**：descriptor buffer 内容可被 CPU 任意重写（vkGetDescriptorEXT 重抄进 host 内存、或应用直接 memcpy 进 backing——后者**正是 watch 追踪的 host 写**）。快照侧已在 scan_batch 按 write_generation 重解析（scan.rs:97-100, 118-131，缓存键含 generation，state.rs:151-176），但 `merge_scan_writes` 的 storage 目标收集走的 `resolve_descriptor_buffer_cached`（dirty.rs:330-334）同样是 submit 时刻的当前内容——这已是正确时机。**真正缺口在写入检测**：若应用绕开 vkGetDescriptorEXT 直接用普通 CPU store 改写 descriptor buffer backing（规范允许，backing 就是普通 host-visible 内存），`descriptor_write_generation` 不递增（它只统计 capture 观测到的 descriptor 写 API），缓存命中旧 generation ⇒ storage 目标按陈旧内容推导。修复方向：descriptor buffer backing 的 host-write 扫描命中（hostwrite.rs:120-124 的内存级注记已经覆盖 backing）应联动递增 generation 或使缓存失效。
- **G3 framebuffer 附件**：经典 render pass 在 begin 时刻保守注记（render.rs:426-453：framebuffer 解析出图像时按整图 `whole_image`，attachments 显式给出时按 view range）——它不考虑 storeOp/usage 就收编全部附件，粒度粗但方向保守（偏安全），仅影响证明的命中率，不危害正确性。
- **G4 host image copy**：#30，驱动代写绕过全部追踪。仅当目标为 **LINEAR tiling 且 backing 落在 host-visible 内存**时与 watch 内存重叠，但该情形真实存在（HOST_IMAGE_COPY 扩展的目的之一就是 host 内存路径）。
- **G5 BDA**：#33，指针级写无对象可归属。plan.md 第 7 条（plan.md:9）已确认 BDA host 写需另行设计——对 GPU 侧同理。

### 3.3 拦截闭环的残余风险

coverage 陷阱只覆盖 `vkCmd*`（coverage.rs:101 的前缀检查）。**设备级 API**（非命令）若引入新的 GPU 写途径则不在陷阱内。当前 Vulkan 核心+已落地扩展中不存在此类途径（host image copy 是 host 同步写，已单列 #30）；每次升级 Vulkan registry 或新增扩展建模时，本表必须复核。这是证明体系依赖的**外部位题**，写入维护规范。

---

## 4. GPU 写者证明的精确语义与数据流

### 4.1 语义定义

扫描点序列 `s_0 < s_1 < …`（§1.2 的全部触发点）。扫描 `s_k` 处理的是区间 `I_k = (s_{k-1}, s_k]` 内落到 shadow 的 CPU 写。

**定义（区间无写者证明）**：字节区间 R ⊆ 内存对象 M 在扫描 s_k 上是「已证明」的，当且仅当：

```
P1（无已观测写）  捕获开始至今，没有任何已归属的 GPU 写事件的目标区间与 R 相交；
P2（无不可归属能力）M 不携带任何「不可归属写」能力毒化（§4.3）；
P3（追踪完整性）  R 的推导链不经过 G1/G2/G4 缺口——缺口修复前，凡可能途经缺口的写一律按毒化处理。
```

P1 的时间域是「捕获开始至今」而非单个扫描区间——因为 GPU 写一旦落入 real 就**持续污染**该字节（§2.1 推论 3 的 INV 断裂不会自愈：real[b]=G 与 shadow 的差异是持久的，除非被覆写）。日志因此是**永久区间结构**，而非每扫描区间重置（理由与成本见 §4.5、§7）。注意 dirty tracker 的消费语义恰恰相反：帧末快照读回后 `consume_memory_ranges` 把已读回区间从脏注记中删除（readback.rs:1288-1322）——**dirty 追踪的状态不能当作证明用**，一个 GPU 写过的字节在帧末被消费后，dirty 里干净了，但 real 里的污染字节还在。这是必须开独立日志（而非复用 dirty 注记）的第一理由。

**粒度**：证明的最小语义单位是**字节区间**。资源级/对象级都是字节区间集合的保守近似（见 §7 的对比与选择）。

### 4.2 数据流：写者日志（writer journal）

```
                    ┌──────────────────────────────────────────────┐
  vkCmd* 记录时刻    │ RecordingState.transfer_writes: Vec<WriteNote>│  emit 各模块逐命令注记
                    │  (state.rs:624-638; WriteNote 定义 578-622)   │  （此刻在 recording 锁内，零全局锁）
                    └──────────────┬───────────────────────────────┘
                                   │ vkQueueSubmit 返回后
                                   ▼
                    ┌──────────────────────────────────────────────┐
  提交收尾时刻       │ merge_scan_writes / translate_scan_writes    │  frame.rs:712-715
                    │  (dirty.rs:294-339 / 533-549)                │
                    └──────────────┬───────────────────────────────┘
                                   │ 平移到内存坐标
                                   ▼
        ┌────────────────────────────────────────────────┐
        │  writer journal（新增，建议 dirty.rs 内扩展）    │
        │                                                │
        │  struct WriterJournal {                        │
        │    // P1：已归属 GPU 写，内存坐标，永久           │
        │    writes: BTreeMap<ObjectId/*memory*/,         │
        │            RangeSet/*(start,end) 合并区间*/>,   │
        │    // P2：不可归属能力毒化（整对象粒度）           │
        │    poisoned: BTreeSet<ObjectId/*memory*/>,      │
        │    poison_reason: …（诊断用首因）                │
        │  }                                             │
        └────────────────────────────────────────────────┘
                                   │
              scan 时刻            ▼
        页 p（覆盖内存区间 Rp）判决：
          poisoned.contains(M)          → UNPROVEN（慢路径）
          journal.writes[M] ∩ Rp ≠ ∅    → UNPROVEN（慢路径）
          否则                           → PROVEN（快路径）
```

**平移规则**（复用 `translate_write`/`translate_image_write` 的既有逻辑，dirty.rs:497-531, 458-495）：

- 非稀疏 buffer/image：`memory_offset = binding.offset + resource_offset`，跨度为绑定尺寸（dirty.rs:497-530 经 `binding_of`，state.rs:4293-4309；end=u64::MAX 的写收编到绑定尺寸）；
- 稀疏资源：`sparse::attribution_of`（sparse.rs:510-541）的 `write_ranges`/`whole_ranges`/`cell_ranges`（sparse.rs:370-440）按 texel/块归属表逐段平移；归属几何缺失时退化整内存保守（dirty.rs:502-507）；
- 图像 cell 注记：非稀疏图像在内存级退化为整绑定跨度（dirty.rs:466-468——内存坐标下 cell 粒度无意义，optimal tiling 的 texel-字节映射是驱动私有的）；
- shader_writes 粗注记：shader_writes=true 的 submit 中，所有经描述符集内容（`descriptor_bindings`）与 descriptor buffer 三元组解析出的 storage 目标，按**资源整跨度**平移（dirty.rs:336-338, 341-364 的 note_whole_resource → translate_write(0, u64::MAX)）。这是精度最差的一类——它的粗是结构性的（静态无法知道 shader 实际写了哪些字节），接受之。

**提交时刻的次序正确性**：扫描先于驱动提交执行（plan_submit 在 queue.rs:427 调用、内部 frame.rs:441/463 扫描，submit_impl 在其后才调驱动提交）；脏注记的合并发生在**驱动提交返回之后**（record_submit 内 frame.rs:712-715 的 merge_scan_writes/translate_scan_writes），方向更保守。日志注记沿用同一时机即可覆盖「扫描区间内落地」的全部写，其闭合论证分两层：

1. **宣告先于落地**：GPU 写要落地，其提交必须已经发生，而提交返回时注记即入日志——任何落地时刻都晚于对应注记时刻；无同步的乱序落地只影响「写何时可见」、不影响「写已被宣告」；
2. **注记与扫描互斥**：scan 路径与 record_submit 同处 submission_order 临界区（queue.rs:420 的 `_order` 持锁覆盖 419-460 的 plan/record 全程；wait/flush/present 触发点同样先取 `_order` 再 scan_watches，如 object.rs:2624-2626, 2642-2643、queue.rs:687-693, 838-840）——注记与判决串行，不存在「判决读到半更新日志」的撕裂。多队列提交并发也由同一把锁串行化。落地实现时仍以「journal 用 RwLock 独立保护、读多写少」为准（扫描判决可发生在 layer() 上下文、不一定每次都在 submission_order 内），不依赖隐式覆盖。

### 4.3 毒化规则（P2 的完整构成）

| 毒化源 | 触发 | 范围 | 解除 |
|---|---|---|---|
| BDA | buffer usage 含 SHADER_DEVICE_ADDRESS（object.rs:134-144 已记录于 Object::Buffer.usage，model object.rs:281）**且** capture 期间出现过任意 shader-write submit | 该 buffer 整个绑定跨度（永久） | 不解除（结构化保守） |
| 外部内存导出 | vkAllocateMemory pNext 链含 ExportMemoryAllocateInfo；或 vkGetMemoryWin32HandleKHR/FD 被调用 | **整个内存对象**（外部实体写粒度不可知） | 不解除 |
| host image copy | copy_memory_to_image / copy_image_to_image(host 变体) 目标是 LINEAR 且 backing 在 watch 内存 | 目标 backing 跨度 | 不解除 |
| shadow 失败 | watch::map 返回 None（state.rs:2206-2211 已有警告路径） | 整个内存对象——本来也无 watch，扫描本就跳过；无需毒化，但**证明体系不得声称**该内存可信 | n/a |
| 未拦截新途径 | §3.3 残余：升级 Vulkan registry 时发现新的内存写途径但尚未建模 | 保守起见捕获期全程按未建模 abort 兜底（vkCmd 类）；非 vkCmd 类靠人工复核 | 复核后建模或显式毒化 |

BDA 毒化规则的细化备选：只在 buffer 地址实际被查询（register_buffer_address_shared，state.rs:1888-1915）后才毒化。——**否决**：应用可在 capture 前查询地址并缓存进常量数据，capture 期间不出现查询但写照样发生。usage 位是创建即定的静态事实，必须按 usage 毒化。代价：所有 BDA-capable buffer（含只用它做 AS 输入的）在出现 shader 写后都被毒化。缓解：ray tracing 管线的 AS 输入多为 device-local 不可映射内存，不在 watch 集，毒化无成本；host-visible 的 BDA buffer（SBT、实例数据）确实会被误伤——这是「假阴性只贵不死」原则的可接受代价，且可在 P3 阶段用 indirect2 同款的**结构化解**（indirect.rs:162 的 buffer_span_at_address 反向归属）细化。

### 4.4 落地前必须先修复的缺口

证明体系把 dirty 追踪的假阴性从「快照漏读回」放大为「实时数据损坏」，故以下修复是 P0 前置：

1. **G1 修复**：`emit_push_descriptor_set` 的 storage 目标在命令记录时刻直接写入 recording 的 storage-target 集（RecordingState 新增字段），`merge_scan_writes` 合并该集。注意 push descriptor 的目标是**按值**的（无 set 状态），即时记录反而比描述符集更精确。
2. **G2 修复**：descriptor buffer backing 被 host-write 扫描命中时联动使 descriptor 解析缓存失效（backing 内存区间与 host_write_ranges 命中段求交；descriptor_writes 表的写入键 state.rs:1018-1021 + resolve 缓存 state.rs:137-176）。descriptor buffer backing 必然是 BDA 地址空间内（vkCmdBindDescriptorBuffersEXT 按设备地址绑定，descriptor.rs:133-162）——注意它还同时命中 BDA 毒化规则，这是一个「天然全毒化」的内存类别，其 slow path 成本无法消除（见 §9.3 受益者画像的修正项）。
3. **G4 修复**：hostimage.rs 的 copy_memory_to_image / copy_image_to_image（以及 transition 不影响内容不处理）在目标 backing 可平移时直接产生内存级脏注记+日志注记；平移失败时毒化内存。注意 host image copy 是 **host 同步**的——注记应在驱动调用返回后立即记入，而非等 submit；它绕过 recording 体系，直接调 dirty/journal 的全局注记入口。
4. **G3 细化**（可选，提精度）：framebuffer 附件从整图细化到附件 view range（`framebuffer_views_shared`+`view_range_shared` 已有全部数据，emit.rs:96-105）。

### 4.5 日志为什么必须是永久的

GPU 写的污染持续性证明：real[b]=G 后，若 journal 在扫描 s_{k+1} 后遗忘该写，则 s_{k+2} 起 b 重新被判 PROVEN，shadow-real diff 立刻把 real[b]=G≠shadow[b] 报成 CPU 写并写回——**假阳性只是迟到，不是消失**。唯一的退役时机是「该字节的内容已被帧末快照固定且不再参与扫描」，但 watch 扫描与帧快照生命周期正交（watch 随 mapping 存活，跨帧连续），不存在安全的逐字节退役点。结论：日志条目永久，成本靠**区间合并**控制（`merge_ranges`，sparse.rs:298——DirtyRanges::merged 已在复用它，dirty.rs:43-47）。最坏情形（GPU 细密写遍全内存）日志退化为整对象 Whole——此时判决本来就全 UNPROVEN，区间表可用 whole 标志塌缩为 O(1)（复用 DirtyRanges 的 whole/ranges 双态结构，dirty.rs:13-85）。

---

## 5. 可证明内存的快路径（两拷贝形态）

### 5.1 正确性论证

对 PROVEN 页 p（覆盖字节区间 Rp，全部在活动 mapping 内）：

- §2.1 的 INV 归纳在「无 GPU 写」前提下成立 ⇒ real ≡ baseline 逐字节相等；
- ⇒ `diff(shadow, real) ≡ diff(shadow, baseline)`（推论 1）；
- ⇒ 检测出的写集、写回字节、HostWrite 记录与现状**逐字节相同**（推论 2）；
- ⇒ baseline 块、fault reseed 的 baseline memcpy、扫描的 baseline memcpy、reprotect 的 decommit 全部可以删除而无任何语义变化。

**页级混合模式的一致性说明**：同一 Watch 内快/慢路径页并存时互不干扰——判决、diff 参照、写回、reprotect 全部按页独立（页状态机本来就是 per-page 的 AtomicU8，watch.rs:37, 227-229）；跨页差异段不会形成，因为 collect_diff 按页调用（watch.rs:417-435）。唯一跨页共享的是 `LazyBlock` 的提交粒度——慢路径页照常 commit（watch.rs:77），快路径页永不 commit，内存占用自然收敛到污染页集合。

快路径扫描伪码（对比现状逐行标注差异）：

```rust
// 现状（watch.rs:417-485）            // 快路径
for page in claimed_pages {           for page in claimed_pages {
    if verdict(page) != PROVEN {        // ← 新增：慢路径分支照旧
        走现状 baseline 路径; continue;
    }
    collect_diff(shadow, baseline)    collect_diff(shadow, real_view)
        → segments                          → segments   // 参照换成 real，经 real_spans 平移成切片
    for seg in segments {             for seg in segments {
        real[seg]  = bytes                real[seg]  = bytes         // 写回：保留，不可消除
        baseline[seg] = bytes             ——删除——                    // 省：每写一段省一次等长 memcpy
    }                                 }
}                                     }
// fault 时刻（watch.rs:59-85）:
refresh_page:                          refresh_page:
    real → shadow                        real → shadow                 // 保留
    shadow → baseline                    ——删除——                      // 省：fault 成本减半
// reprotect 时刻（watch.rs:510-511）:
shadow MEM_RESET + baseline decommit   shadow MEM_RESET                // 省：一半系统调用
```

### 5.2 成本结构对比

设一次扫描间 CPU 写总量 W 字节、脏页集合 P（|P| 页、页大小 S=4096，watch_windows.rs:15-17）、扫描频率 F（同步点/帧）：

| 项目 | 现状（每次扫描） | 快路径 | 备注 |
|---|---|---|---|
| diff 读流量 | \|P\|·S（shadow+baseline 各读一遍，2·\|P\|·S 读） | \|P\|·S 读 shadow + **real** 读 | 读量相同；但 real 在 host 内存类型为 WC 时读极慢，见 §5.4 |
| 写回 memcpy | W（必需，GPU 只靠 real 读） | W（不变） | **写回不可消除** |
| baseline 更新 memcpy | W | 0 | 省 100% |
| fault reseed memcpy | 2·S/页（real→shadow + shadow→baseline） | 1·S/页 | 省 50% |
| reprotect 系统调用 | MEM_RESET + decommit 各一 | MEM_RESET | 省 50% |
| baseline 常驻内存 | 懒提交，峰值≈同时 open 的页 | 0 | 内存减半 |

scan 的 diff 是 u64 车道向量化循环（collect_diff，watch.rs:360-367）——对写热页，W ≈ |P|·S，总 memcpy 流量从 2W+2|P|S 降到 W+|P|S，**写路径 memcpy 流量约省一半**；diff 本身的读流量不变，但 baseline 侧的读从 RAM 移到 real（对 cached 内存等价）。注：plan.md 第 5 条（plan.md:7）量的「基线刷新 memcpy 每帧约 350µs」指的是**快照体系**的 MemoryBaseline，与本 watch baseline 是两笔钱，本文优化的是后者；两者不可混淆（§8）。

### 5.3 uncovered 边角处理

§2.2 的例外：字节无活动 mapping 覆盖时 baseline 方案「报一次」，real 方案「每次扫描都报」。设计：**快路径仍按段记录 uncovered 区间到 per-Watch 的 sticky 集合**（`uncovered_written: RangeSet`），命中 sticky 集合的字节在后续扫描的 diff 结果中扣除。sticky 集合语义等价于「baseline 已更新而 real 未更新」的状态位，是 INV 断裂的最小修补。成本：每次 unmap-scan 边界才增长，量级极小。替代方案（对 uncovered 字节每次重报）被否决：会产生重复 HostWrite 记录，回放侧重复注入虽幂等（同值覆盖）但污染 sequence 序。

### 5.4 WC 内存读性能风险

HOST_VISIBLE 内存分两类：cached（HOST_CACHED 位）与 write-combined。离散 GPU 的 WC 内存（典型：large BAR 的 device-local host-visible 部分）CPU **读**走 uncached 路径，单字节读延迟可达 cached 的 10-100 倍。现状 baseline 方案的 diff 全程读 RAM（shadow/baseline 都是 anonymous 内存），real 只在写回时被**写**（WC 写是合并高效的）；快路径每次扫描要**读** real——对 WC 内存这是性能悬崖。

对策：**快路径按内存类型的 HOST_CACHED 位门控**。memory type 已在 `MemoryDomain::active` 的同一查询路径上可取（coherence.rs:143-156 的 memory_types 表，惰性填充于 coherence.rs:58-84）；在 `vkAllocateMemory` 拦截（object.rs:2276-2320，已记录 `memory_type_index` 进 MemoryObject，state.rs:462-468）时把 cached 位一并缓存进 memory_objects 扩展字段。非 cached ⇒ 该内存对象整体降级慢路径（保留 baseline）。这是**静态、零运行时成本**的判决。注意此处 conservativeness 方向正确：cached 判定失败只损失性能，不损失正确性。

### 5.5 关键负结论：不存在「免扫描」

任务书提到「甚至彻底免扫描」。论证其不可能：HostWrite 记录需要携带**写发生位置在提交序列中的序**（replay.rs:4639-4676 按 sequence 把写切进提交间隙注入），而序只能在同步点扫描时锚定。免扫描 ⇒ 写全挤在帧末 ⇒ 回放把整帧的写一次性注入帧首或帧尾 ⇒ 任何「写-读-写」交错语义丢失。况且写回 real 本身就是扫描的职责（GPU 在 submit 后立刻要读）。扫描点的存在是语义刚需，可消除的只有成本，不是扫描本身。

---

## 6. 不可证明内存的路径与「读回重归因」的数学分析

### 6.1 默认路径：保留 baseline 慢路径（主线决策）

对 UNPROVEN 页，现状 baseline 方案**本来就正确**——包括「GPU 先写 G、CPU 后写 C 在同一字节」的硬情形：diff(shadow,baseline) 检测 C，写回用 C 覆盖 real 里的 G，这正是应用同步语义所要求的最终内容。慢路径的唯一成本是 memcpy 开销，而混合内存（GPU 写+CPU 写同对象）在真实引擎中是少数（上传堆与 GPU 写回堆通常分离）。**P1/P2 阶段对 UNPROVEN 页不做任何新机制**。

### 6.2 任务书设想方案的分析：写者区域读回重归因

设想：对 GPU 写者区域 R，扫描时用 GPU 拷贝把 R 读回到 staging，与 real 内容对比，「不相交的部分才是 CPU 写」。

#### 6.2.1 第一击：读回内容 ≡ real 内容

读回是对同一物理存储的拷贝。在扫描临界区内（scan 锁 + gate 保证无并发提交，queue.rs:284 的 gate_readbacks 已排空在飞读回），读回快照 E = real 的逐字节复制（至多差一个 GPU 在飞写的窄窗口，而同步应用在该窗口本就无未决写）。**E 对 real 没有任何信息增量**——「E 与 real 对比」的结果恒为相等，「不相交的部分」恒为空。这个方案按字面理解是 vacuous 的。

#### 6.2.2 第二击：四元组交错全排列

把设想修到最强形式：E 作为 real 在写回前的冻结副本参与四元组分析。字节 b 上事件：GPU 写 G 于 t1，CPU 写 C 于 t2，扫描于 t3（读回 E 于 t3⁻ 即扫描临界区入口，diff/写回于 t3）。只考虑 t1,t2 < t3（未来写与本扫描无关）且应用同步（GPU 写前有提交序、CPU 写落在其扫描间隙内）。逐交错分析 b 在 t3 时刻的四元组：

| 交错 | real[b] | E[b] | shadow[b] | baseline[b] | 真相 | 可归因？ |
|---|---|---|---|---|---|---|
| 仅 G（t1<t3，无 C） | G | G | old | old | GPU 写 | real≠shadow，real==E——**E 无判别力** |
| 仅 C（t2<t3，无 G） | old | old | C | old | CPU 写 | diff 报 C ✓（两种方案同） |
| t1<t2（先 G 后 C） | G | G | C | old | 应报 C、写回 C | real=G≠shadow=C，real==E——**与「仅 G」四元组逐比特相同** |
| t2<t1（先 C 后 G） | G | G | C | old | C 已被 G 覆盖，最终内容 G；C 是历史中间写 | 同上四元组——**三种语义、同一观测** |

「先 G 后 C」「先 C 后 G」「仅 G」三种本质不同的历史在 t3 时刻产生**逐比特相同**的 (real, E, shadow, baseline) 四元组。任何只依赖这四元组内容的判别函数都不存在——这是信息论层面的不可能，不是工程难度。根源：**GPU 写与 CPU 写产生的字节在值层面不可区分**，而 E 作为 real 的复制品不提供时间维度。

唯一残余判别力在 baseline：baseline 方案的「old」参照使 diff 天然免疫 G（G 不进 baseline）。即**基线本身就是唯一正确的判别器**——这正是三拷贝体系的存在理由，绕了一圈回到原点。

#### 6.2.3 读回成本 vs 收益

即使忽略正确性，读回方案的成本账目也不成立：每次扫描对写者区域 R 做 GPU 拷贝 = 注入命令 buffer + 提交 + 在飞读回排空（gate_readbacks，queue.rs:284）+ staging 回读，量级为微秒级 GPU 时间 + 同步延迟，**每扫描点每区域一次**；而它要替换的 baseline memcpy 是纯 CPU 纳秒级操作。收益方向为负。结合 6.2.2 的不可能性，**「读回重归因」方案被否决，不进主线**。

### 6.3 可行的次优：时间隔离区（quarantine）协议（P3 研究项）

若坚持在污染字节上去掉 baseline，唯一正确的判别维度是**时间**：利用日志的提交时刻信息做「怀疑期」隔离：

```
字节状态机（per-page-range）：
  CLEAN ──GPU写注记落入──> SUSPECT（隔离区）
  SUSPECT 期间：diff(shadow,real) 的差异全部丢弃（不报、不写回 real）
  SUSPECT ──连续 K 次扫描差异稳定且日志无新增──> CONFIRMED-CPU：
        差异按 CPU 写补报、补写回，回到 CLEAN（保留日志条目）
```

正确性直觉：GPU 写是一次性事件，其造成的 real-shadow 差异在污染后**不再变化**；CPU 在隔离期后的新写会改变 shadow 使差异**演化**。用 K≥2 个扫描周期的稳定性换取时序判别力。已知缺陷（逐条诚实列出）：

1. **写回延迟**：CPU 写在 GPU 污染字节上要等 K 个扫描点才生效到 real。若应用在此期间依赖 GPU 读到该写（合法的「写→fence→读」同步只跨 1 个扫描点！），设备读到陈旧数据——**实时执行发散**。K 无论取多少都存在同步臂长恰好为 1 的合法应用。该缺陷是结构性的：判别需要的时间与同步保证的时间同源冲突。
2. 「差异稳定」充要条件不成立：CPU 连续写同值、GPU 周期性重写同区域都会破坏判别。
3. 实现复杂度：逐区间状态机×扫描代际计数，远超 baseline memcpy 省下的成本价值。

结论：quarantine 协议仅作为混合内存场景（如 persistent-mapped 的 GPU 写回堆兼 CPU 消费）出现实证压力时的 P3 研究项，需配合探针实证缺陷 1 的实际命中率。**主线推荐：混合内存走 baseline 慢路径，不发明新机制。**

### 6.4 设计决策记录

| 备选 | 决定 | 理由 |
|---|---|---|
| 不可证明内存全量保留 baseline 慢路径 | **采纳（主线）** | 零正确性风险；混合内存是少数；memcpy 成本可控 |
| 读回重归因 | 否决 | §6.2 信息论不可能 + 成本为负 |
| quarantine 协议 | P3 研究项 | §6.3 缺陷 1 是结构性发散风险 |
| 混合内存整体劝退（警告用户拆分） | 辅助手段 | 捕获分析器可对「同对象既被 GPU 写又被 host 写」发提示，引导引擎分离分配——零成本高收益 |

---

## 7. 证明粒度选择

| 粒度 | 追踪成本 | 精度 | 判决成本 | 评价 |
|---|---|---|---|---|
| 内存对象级 | O(1)/对象 | 一个 GPU 写字节污染整个对象（ring buffer 与 SSBO 混居的大堆被一刀切） | O(1) | 过粗：引擎常把上传堆与 storage 混在同一 vkAllocateMemory（如 vma 子分配器），对象级会把主流受益者全部打成 UNPROVEN，**优化失效** |
| 页级状态位 | 每页 1-2 bit 外加日志查询 | 页内一字节污染全页（4KB 放大） | 扫描时 O(1)/页 | 精度受页大小限制；日志仍需区间级才能算页归属，**不是独立方案** |
| **区间级日志 + 扫描时页判决** | 日志插入 O(log n + 合并)，内存占用=合并后区间数 | 字节级精确（受限于归属精度本身） | 每页一次区间相交查询 O(log n) | **推荐**：信息以最精确形式保存，判决粒度（页）只是查询时的投影，未来可无损细化到段级 |

推荐结构即 §4.2 所示。关键论据：粗粒度失败的场景恰是主要受益者（大堆子分配引擎，§9.3）；区间合并成本由 DirtyRanges 同构算法控制，且写入路径本就在 submission_order 临界区内（queue.rs:688-689 的模式），无并发设计负担。日志与扫描的比例：注记次数 = submit 次数，查询次数 = 扫描脏页数——两者同阶，O(log n) 平衡良好。

### 7.1 精度上限说明

区间级精度不等于字节级真实：shader 写（#9）的归属本身就是「资源整跨度」的保守放大，BDA 毒化是整跨度。日志的精确性天花板由 §3 表格的「归属精度」列决定。这不是日志结构的浪费——精确注记（copy/fill/update/AS/query/marker）享受全精度，粗注记按粗跨度合并；结构对不同精度来源一视同仁。

---

## 8. 与增量快照体系的交互

| 机制 | 关系 | 说明 |
|---|---|---|
| dirty tracker 资源级注记（resources/images） | **共用数据源，不可合并生命周期** | 快照裁剪的注记在帧末读回后被 consume（readback.rs:1261-1322）；证明日志必须永久（§4.5）。两者同源（transfer_writes）但生命周期正交 ⇒ **同源分流**：translate/merge 时刻同时喂两份，各自维护 |
| dirty tracker 内存级注记（note_memory_write） | 注意混淆陷阱 | 现有内存级注记混合了 CPU 写（hostwrite.rs:124）与 GPU 写，给快照裁剪用；证明日志只能收 GPU 写。**不要复用同一 map**，在 DirtyTracker 内开并列字段而非复用 |
| MemoryBaseline（快照增量基线） | 并存，不替代 | plan.md 第 5 条的 350µs/帧 memcpy 属于它；watch baseline 消除后两套基线变一套，命名上建议届时把「baseline」一词独占给快照体系，watch 侧概念消失 |
| host_write_ranges（state.rs:1061-1094） | 无冲突 | 它是 CPU 写的永久正向表，与 GPU 写日志语义互斥、数据无交 |
| Route::Host 直读 real（readback.rs:2840-2873） | **依赖加深** | 快路径下写回语义不变，Route::Host 行为不变；但正确性论证的权重上升：帧末快照是 real 内容的唯一定格，污染字节在快照里被固定 |
| sparse 归属表 | 直接复用 | translate 用的 `sparse::attribution_of` 归属体系（sparse.rs:510-541；write_ranges/cell_ranges sparse.rs:370-440）同时服务两个体系 |
| break_proof/forget_resource | 沿用 | 重绑定 break_proof（state.rs:1834-1835）与对象销毁 forget_resource（state.rs:1615）对日志同样调用。内存对象销毁时现有体系已同步拆除归属与 host_write_ranges（state.rs:1632-1643），日志条目同点退役（内存销毁 ⇒ watch 也消亡，watch.rs:95-112 的 Drop；unmap 路径 watch.rs:315-349 的 finish） |

统一性回答任务书之问：「GPU 写者证明=dirty 追踪的逆命题？」——**数据上同源，语义上不是逆命题**。dirty 追踪回答「哪些字节可能被改过、需要重读」（消费型、悲观看漏）；写者证明回答「哪些字节不可能被 GPU 碰过」（永久型、保守看错）。两者共用一个产生器（WriteNote 平移），各持一个生命周期，是**一个数据源的两个物化视图**。

---

## 9. 风险与失败模式

### 9.1 两个方向的不对称（设计的元原则）

- **误判无写者（假阴性证明）**：GPU 写被当 CPU 写 → 三重损坏：(1) HostWrite 注入回放错字节（replay.rs:4700-4705）；(2) 写回 memcpy 用 shadow 陈旧值覆盖 real 里的 GPU 数据，**本次捕获的实时执行当场发散**；(3) 帧末 Route::Host 快照读到被污染内容。**灾难级，且静默**——不触发任何错误路径。
- **误判有写者（假阳性证明）**：退回 baseline 慢路径，成本=现状。零风险。
- 推论：一切不确定一律 UNPROVEN；毒化规则宁宽勿窄；G1-G4 缺口修复是 P0 门槛。

### 9.2 具体失败模式清单

| 模式 | 触发 | 后果 | 缓解 |
|---|---|---|---|
| 扫描中 GPU 异步落地写 | 扫描 diff real 的纳秒窗口内 GPU 写落地（扫描在提交前，但前一提交的在飞写可落地） | 理论上同字节读撕裂；**仅限于该字节已被日志污染的情形——可证明页按定义无在飞 GPU 写**，窗口实际关闭 | 与现状 baseline reseed 的 real 读同级风险（watch.rs:63-76 同样读 real）；接受 |
| WC 内存读悬崖 | cached 判定错误 | 性能回退而非错误 | §5.4 静态门控，错判方向只会是「cached 内存被判 non-cached」（驱动 memory type  reporting 保守），方向安全 |
| 日志合并退化 | GPU 细密写全盘 | 日志塌缩 Whole，快路径命中率归零 | 成本=现状，无回归 |
| 新 Vulkan 扩展绕过枚举 | 非 vkCmd 设备级写 API | 证明失效（静默） | 维护规范：registry 升级必须重审 §3.1；coverage.rs 只对 vkCmd 兜底（coverage.rs:101） |
| 捕获前已映射内存 | 应用先 map 后开捕获 | 写本就不被追踪（plan.md:12 第 10 条已确认架构性残余） | 与本设计无关，不恶化 |
| 多 mapping 重叠写回 | 同一内存多段重叠映射 | 写回多次执行同字节——幂等，与现状一致 | 无需处理 |

### 9.3 主要受益者画像

1. **大量 host-visible ring buffer 的引擎**（主流渲染器上传堆模式）：uniform/staging 内存纯 CPU 写、GPU 只读 ⇒ journal 恒空 ⇒ 全快路径。scan memcpy 流量减半、fault 成本减半、watch 内存占用减半。此类内存通常也大（数百 MB ring），收益与规模成正比。
2. **persistently-mapped 的 storage 写回堆**（GPU 写、CPU 读消费）：混合内存，慢路径保留——收益为零但成本不变；quarantine 若未来落地才覆盖。
3. **descriptor buffer 内存**：GPU 只读（#29）语义上适合快路径——但注意 BDA 毒化规则的连带效应：descriptor buffer 必须按设备地址绑定（vkCmdBindDescriptorBuffersEXT，descriptor.rs:133-162），其 backing buffer 必然携带 SHADER_DEVICE_ADDRESS usage ⇒ 被 BDA 规则毒化。这类内存能否进入快路径取决于 BDA 毒化的细化（P3 的结构化分析：descriptor buffer usage 位 `VK_BUFFER_USAGE_DESCRIPTOR_BUFFER` 与 storage 写使用的指针语义可区分——纯 descriptor buffer 若不同时被任何 storage 描述符指向，shader 无从经它写）。**P1 保守全毒化、P3 细化解禁**，此处诚实标注为「潜在收益最大但最难拿到」的一类。
4. 间接受益：watch 内存减半降低 64 位虚拟地址空间压力（每 watch 对象当前 3× 分配尺寸：shadow 双视图共享物理页 + baseline 懒提交 + real 本身）。
5. **未映射区域诊断的退化（诚实记账）**：shadow 覆盖整个分配（`Block::create(allocation)`，watch.rs:225-229），但 real 只覆盖活动 mapping。应用若写分配内**从未映射**的字节（非法但可诊断的行为），baseline 方案能检出并以 uncovered 警告（watch.rs:471-477 → hostwrite.rs:136-141）；快路径无 real 参照可比，**静默漏检**。该诊断本来就只针对非法应用，接受退化；若需要保留，可对「映射空洞页」单独走 baseline 慢路径——空洞页极稀少，成本可忽略，此作为实现可选项记入 P1。

---

## 10. 实施路线图

### P0：缺口修复与证明数据基础（约 1.5-2 周）

目标：让「GPU 写到内存」的信息链完整可信。**不动 watch 扫描逻辑**——此阶段结束时应零行为变化。

1. G1 修复：RecordingState 增加 push-descriptor storage 目标集，merge_scan_writes 合并。改动：state.rs（RecordingState/RecordingScan 字段）、emit/descriptor.rs:278-300、scan.rs、dirty.rs。
2. G2 缓解：submit 时刻 descriptor buffer 重解析。改动：scan.rs（scan_batch 内对 descriptor_buffers 按 write_generation 重解析）、dirty.rs。
3. G4 修复：hostimage.rs copy 路径产生内存级脏注记+日志注记。改动：hostimage.rs、dirty.rs。
4. 毒化基础设施：BDA usage 位已在 Object::Buffer.usage（model object.rs:281）；外部内存导出拦截（object.rs allocate_memory 链解析 + GetMemoryWin32Handle/FD 拦截点）；memory cached 位进 memory_objects（object.rs allocate_memory + coherence.rs 类型表）。
5. writer journal：dirty.rs 内 DirtyTracker 并列扩展（建议新增 writerproof.rs 模块持有，逻辑上同源），translate/merge 分流点 frame.rs:713-714 旁路。
6. 验证手段：**纯观测模式**——日志先只统计不判决，capture 结束后输出「各 watch 内存对象的 PROVEN 字节比例」报告，用真实捕获（probe-run 探针 + 商业级样例）标定命中率预期。此产出本身是命中率评估证据。

### P1：快路径落地（约 2-3 周）

1. watch.rs 页判决接入：`scan()` 与 fault 路径按 journal+毒化+cached 门控分派快/慢路径；baseline LazyBlock 改为按需（存在任一 UNPROVEN 内存才创建）——注意 baseline 是 per-Watch 的，混合粒度是页，结构上保留 LazyBlock 但快路径页不 commit。
2. uncovered sticky 集合（§5.3）。
3. HostWrite 等价性验证：构造探针（纯上传堆应用， ring buffer 模式），对照开/关快路径两份捕获的 HostWrite 记录流**逐字节 diff**——必须完全相同（§2 推论 1 是强断言，可机器验证）。再用 lampas-replay verify 双跑比对。
4. 混合内存探针：GPU 写回堆场景验证慢路径无回归。
5. ci.yml 全量检查。

### P2：精度提升与收益计量（约 1-2 周）

1. G3 细化：framebuffer 附件按 view range 注记。
2. shader 写归属精度：descriptor 目标按 binding range 而非资源整跨度（DescriptorContent::Buffer 已有 offset/size，model 层数据齐备——merge 时由「整资源」细化到「binding 跨度」）。
3. 计量：copy_metering/overhead 体系（state.rs:4445-4504）扩展快路径命中统计，输出捕获内联报告。
4. WC/cached 分类在真实硬件（本机 NVIDIA+AMD 双卡）实证读性能差异，校准门控。

### P3（可选研究项，视 P2 数据决定）

1. quarantine 协议原型 + 缺陷 1 的探针实证。
2. BDA 毒化细化：AS 输入类 BDA buffer 的白名单化（结构化分析 AS 构建图）。
3. 混合内存劝退提示（捕获分析器警告）。

**总工作量估计**：P0+P1+P2 约 5.5-7 周（单人），与 plan.md 第 1 条多设备回放的 5-7 周同量级但可并行。风险集中区在 P1 的 watch.rs 改造——该文件并发敏感（scan 锁、fault 重入、DIRTY 页态机），改造必须保持页状态机逐页独立。

---

## 11. 改动文件清单

| 文件 | 改动 | 阶段 |
|---|---|---|
| crates/lampas-capture/src/writerproof.rs（**新增**） | writer journal 结构、毒化表、判决查询、探针统计 | P0 |
| crates/lampas-capture/src/dirty.rs | merge/translate 分流喂日志；G1/G2 merge 源修复 | P0 |
| crates/lampas-capture/src/state.rs | RecordingState push 目标集；MemoryObject cached 位；journal 表注册进 Tables | P0 |
| crates/lampas-capture/src/scan.rs | descriptor buffer  submit 时刻重解析 | P0 |
| crates/lampas-capture/src/emit/descriptor.rs | push descriptor storage 目标记录（L278-300） | P0 |
| crates/lampas-capture/src/hostimage.rs | copy 路径内存级注记+毒化（L94-341） | P0 |
| crates/lampas-capture/src/object.rs | allocate_memory export 链解析、GetMemory*Handle 毒化、cached 位记录 | P0 |
| crates/lampas-capture/src/watch.rs | 页判决分派、快路径扫描分支、uncovered sticky、baseline 按需 | P1 |
| crates/lampas-capture/src/watch_windows.rs / watch_posix.rs | LazyBlock 按需化微调 | P1 |
| crates/lampas-capture/src/frame.rs | 分流点接线（merge/translate 调用点 frame.rs:712-715 旁） | P0/P1 |
| crates/lampas-capture/src/render.rs 或 emit/render.rs | framebuffer 附件 range 细化 | P2 |
| crates/lampas-capture/src/coherence.rs | memory type cached 查询复用 | P0 |
| 回放/帧侧 crates | **零改动**——HostWrite 记录格式不变是本设计的硬约束 | — |

---

## 12. 附录：关键算法伪码

### 12.1 日志注记（提交时刻，submission_order 临界区内）

```
fn journal_note_submit(scans):
    for scan in scans:
        for note in scan.transfer_writes:
            for (memory, start, end) in translate(note):   # 复用 dirty.rs:497-531 / 458-495 平移
                journal[memory].insert(start, end)          # RangeSet 插入+相邻合并（merge_ranges, sparse.rs:298）
        if scan.shader_writes:
            for target in storage_targets_of(scan):          # 含 G1 修复后的 push 目标
                for (memory, start, end) in translate_span(target):
                    journal[memory].insert(start, end)
    # BDA 毒化在更早的时点已经作用（bind 时刻 + shader-write submit 存在性），此处仅需：
    if any_shader_write:
        for memory in bda_capable_host_visible_memories():   # usage 位静态判定
            journal.poison(memory, BDA)                      # 幂等；永久
```

### 12.2 页判决（扫描时刻，per-Watch）

```
fn verdict(watch, page) -> Verdict:
    Rp = page_byte_range(watch, page)                        # allocation 坐标
    if journal.poisoned(watch.memory): return UNPROVEN
    if !cached(watch.memory):   return UNPROVEN              # §5.4 WC 门控
    if journal.writes(watch.memory).intersects(Rp): return UNPROVEN
    return PROVEN
```

### 12.3 快路径扫描段（替代 watch.rs:417-485 的 diff/写回段）

```
for page in scanning_pages:
    if verdict(watch, page) == PROVEN:
        for (first, last, real_ptr) in watch.real_spans(page_range):   # 复用 real_spans, watch.rs:45-57
            diff segments of shadow[page] vs real_ptr[…]:
                emit (start, bytes) ; writeback real ;                 # 无 baseline 更新
                uncovered → sticky.insert                              # §5.3
        subtract sticky from emitted segments                          # 防重复报告
        flush coherence windows as before                              # watch.rs:512-520 不变
    else:
        …现状 baseline 路径逐字保留…
```

### 12.4 等价性探针（P1 验证）

```
capture A = probe_run(app, fastpath=on)
capture B = probe_run(app, fastpath=off)
assert hostwrite_stream(A) == hostwrite_stream(B)   # 逐记录逐字节
assert verify(replay(A)) == verify(replay(B))
```

---

## 附：本文关键论断的证据索引

| 论断 | 证据 |
|---|---|
| baseline 与 real 同步更新同一批字节 | watch.rs:454-485（写回 real 462-468 与更新 baseline 479-485 同源 `bytes`） |
| baseline reseed 自 fault 时刻 real | watch.rs:59-85（refresh_page 两段拷贝） |
| diff 参照为 baseline、u64 车道 | watch.rs:424-435, 351-378 |
| uncovered 写回不对称 | watch.rs:471-477；hostwrite.rs:136-141 |
| 扫描先于驱动提交执行 | queue.rs:409-444（submit_impl 内 plan_submit→驱动调用序）；frame.rs:441, 463 |
| 脏注记合并晚于驱动提交 | frame.rs:712-715 |
| 写回前等在飞读回 | watch.rs:444-451；state.rs:4311-4320 |
| shader_writes 粗粒度置位 | draw.rs:26, 48, 72, 102；merge 逻辑 dirty.rs:294-339 |
| push descriptor 不进 scan.descriptor_sets | descriptor.rs:278-299（仅 note_binding_resources）；dirty.rs:312-335 的数据源 |
| host image copy 无脏注记 | hostimage.rs:94-341 全文 |
| 未建模命令 abort 闭环 | coverage.rs:23-88, 90-142 |
| BDA usage 静态可得 | model object.rs:281；object.rs:134-144 |
| 快照直读 real（依赖写回） | readback.rs:2840, 2871-2873；选路 readback.rs:2035-2044 |
| dirty 消费生命周期 | readback.rs:1261-1322 |
| HostWrite 回放注入路径 | replay.rs:4639-4676, 4700-4705 |
| 稀疏归属平移 | dirty.rs:458-531；sparse.rs:370-440, 510-541 |
| 附件写注记粒度 | render.rs:81-97（动态渲染）、407-454（经典 render pass） |
| 内存映射换 shadow 指针 | state.rs:2199-2234（record_memory_map） |
| 写回是 GPU 可见性的唯一通道 | readback.rs:2840 的 real_at 选路 + watch.rs:462-468 |
| 帧旋转累积 host_written 进快照目标 | frame.rs:883, 915 |

---

## 13. 落地记录（P0+P1+P2 已完成，2026-12-10）

实现与原设计的关键偏差与新增发现，按诚实记账原则逐条记录。

### 13.1 实现中发现的三个原设计未覆盖的正确性陷阱

1. **unproven 未播种页的信息论不可能**（超出 §6.2 的第四陷阱）：页在 refresh 时刻被判决 PROVEN 而跳过播种后，若因后续提交变为 UNPROVEN，慢路径需要 baseline 而它不存在。扫描期补播种在数学上不可能正确：任何种子内容都在「baseline 早于/晚于 CPU 写」两种语义间不可判定（要么丢 CPU 写，要么写回撕裂覆盖它）。**解法不是运行时补救而是时序根除**：GPU 写注记先于驱动提交执行（plan_submit 注记 + 提交驱动调用的既有顺序），因此注记时刻该页必无任何未决 GPU 写落地，此时若页已打开且未播种，从 real 播种一个无撕裂的合法 baseline（watch.rs `seed_open_pages`）。全程日志注记与扫描在 submission_order 临界区内互斥，种子时刻与扫描时刻严格串行。
2. **扫描与提交合并的序列化漏洞**：原设计假设提交合并（merge_scan_writes）与扫描天然互斥，但 unmap/free 触发的 finish 扫描与 prepare_flush 触发的边界扫描曾经游离于 submission_order 之外。落地实现把 `finish_memory` 与全部 scan 触发点收敛进 submission_order 临界区（hostwrite.rs、wait.rs、object.rs、queue.rs 各路径）。
3. **捕获门控吞掉捕获前提交的日志**：原设计的 journal 合并跟随 dirty 追踪的 capturing() 门控，但 dirty 是消费型、日志是永久型——捕获第一帧之前的提交在捕获激活期间同样可能落地 GPU 写。落地实现把日志喂入（note_scan_writes）移出捕获门控，与 dirty 合并解耦（dirty.rs 的 MemoryWriteSink 分裂为 dirty_only/journal_only 双通道）。

### 13.2 与原设计有意的实现偏差

| 设计项 | 落地实现 | 理由 |
|---|---|---|
| uncovered sticky 集合（§5.3） | **快路径要求页被活映射全覆盖**，部分覆盖页永久走慢路径 | 全覆盖是主流情形（ring/upload 全映射）；空洞页极少且已在慢路径正确处理，sticky 集合的复杂度被证明不必要 |
| baseline LazyBlock 按需化 | 保留 LazyBlock，改为**逐页播种语义**：PROVEN 且全覆盖页不播种（无 commit 无拷贝），UNPROVEN/部分覆盖页在 refresh 或注记时刻播种自 real | 播种内容从「shadow 复刻」改为「real 直采」——数学等价（refresh 时 shadow≡real），但支持注记时刻播种这一新正确性原语 |
| G3 附件注记（P2） | render pass 附件按子通道静态使用分析注记：颜色输出/深度模板/resolve 引用或 loadOp-CLEAR 的附件才记写，输入附件/未使用附件不再误记 | 超出设计预期精度（emit/render.rs `written_attachment_indices`） |
| host image copy（G4） | 整段 copy 操作（含驱动调用）收敛进 submission_order 临界区 + 预注记 | 预注记与驱动调用的原子性由 _order 提供，免除了「注记-落地」竞态窗口的论证负担 |
| 外部内存导出毒化 | 导出拦截器预毒化（先于 vkGetMemory*Handle 驱动调用）且同样在 _order 内 | 外部写者拿到句柄的时刻不确定，只有预毒化闭合 |

### 13.3 实证验证结果（RTX 5070，2026-12-10）

探针设计：双 host-cached 内存对象，对象 A 纯 CPU 写（ring staging），对象 B 混合写（GPU copy 目标 + 同页 CPU 写，COPY_BYTES 与 CPU 注记刻意同页异段以最大化写回覆盖压力），3 槽在飞环、逐帧栅栏。

| 验证项 | 方法 | 结果 |
|---|---|---|
| 实存无损坏（写回不覆盖 GPU 数据） | 探针在帧栅栏后逐字节校验混合内存的 GPU 拷贝区与同页 CPU 注记区 | 无层对照 3/3 槽通过；带层捕获下同样通过 |
| HostWrite 流等价（§2 推论 1） | 快路径开/关两份捕获 `lampas diff --content` | **identical：事件/资源/内容零分歧** |
| 回放字节一致 | `lampas replay` 端到端校验（replay 侧逐字节 compare 捕获末态 vs 重放末态） | 快路径 4/4 一致；慢路径 4/4 一致 |
| 真实应用回归 | vkcube（uniform ring + 线性图像上传 + 深度附件）捕获回放 | compare identical，警告 0 |
| 快路径激活证据 | LAMPAS_WRITER_STATS 报告 | 探针：14 次扫描 7 快页(50%) 28672 fast bytes；混合内存慢页并列共存 |
| WC 内存画像 | vkcube uniform 内存为 type-2（uncached） | 0% 快路径命中——确认 §5.4 门控按设计生效；真实引擎在 dGPU 上的上传堆多为 uncached 内存，快路径的主要适用画像是 cached upload/readback 内存与持久映射 staging |

判决性结论：快路径在 PROVEN 内存上行为逐字节等价于慢路径，混合内存慢路径零回归，实时执行无损坏。

### 13.4 探针期间发现的非本设计问题（诚实记账）

帧末内容定格与应用在飞拷贝存在固有时序竞态：若应用在捕获末帧边界后仍有后续帧的 GPU 写在飞，内存末态快照的读取时刻相对这些在飞写不确定（测试性的「松散时序」探针在两种模式下各有约 20% 概率抓到帧 7 而非帧 9 世代内容）。这是捕获末帧边界语义的既有性质，与写者证明无关，但其存在意味着：**捕获的内存末态只有在应用同步语义完备时才是确定快照**——与 Vulkan 内存一致性规则同构，不修。验证用探针必须以「捕获末帧=应用末帧」的严格时序构造。
