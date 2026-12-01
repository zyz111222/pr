# PR Visual Walkthroughs (`zyz111222/pr`)

基于纯静态、零外部依赖（Zero-CDN）交互式 HTML + Inline SVG 构建的 Pull Request 全景拆解与性能优化归档库。

A zero-CDN static HTML & inline-SVG archive of technical Pull Request visual walkthroughs, sequence/dataflow diagrams, hardware ablations, and annotated code diffs.

- **GitHub Pages Portal**: https://zyz111222.github.io/pr/

## PR Index / 拆解报告索引

| PR | Target Repo | Commit | Highlights / 核心指标 | Visual Report (GitHub Pages) | Upstream PR |
| --- | --- | --- | --- | --- | --- |
| **#23346** | `vllm-project/vllm-ascend` | `0a0348f38` | Ascend A5 纯 Eager 小批量（跨 DP `≤ 512` tokens）动态关闭多流重叠 + DeepSeek-V4.1 Indexer 尊重 `multistream_dsv4_dsa_overlap=False`：`8×A5 (950DT)` 稳态 QPS `+4.47%` / 整体 QPS `+5.10%` / TTFT `-3.3%` / Replay `L20–L39` `-18.1%` / Device Idle `-28.2%`、`6/6` Greedy Bit-Exact、`0 GiB` 额外显存（7 源码 `+102/-27` + 4 UT `+390/-0` + 1 Release Note `+17/-0`） | [在线阅读 PR #23346 全景拆解](https://zyz111222.github.io/pr/pr-23346/) | [vllm-ascend#23346](https://github.com/vllm-project/vllm-ascend/pull/23346) |
| **#22872** | `vllm-project/vllm-ascend` | `14481bdb6` | DeepSeek-V4 (W4A8MXFP / PCP=4) Prefill 优化：`950PR E2E` `20K -9.24% (+10.18%)` / `131K -8.50% (+9.29%)`、`0.000e+00` Bit-Exact（`DynamicMXQuantScaleAlg.CEIL`）、原生 dtype AG + 通用本地预路由 TopK（5 源码 `+180/-69` + 5 UT `+375/-3`）、287 UTs + 266 Regression Passed（100% Diff Coverage `79/79`） | [在线阅读 PR #22872 全景拆解](https://zyz111222.github.io/pr/pr-22872/) | [vllm-ascend#22872](https://github.com/vllm-project/vllm-ascend/pull/22872) |

### PR #23346 Summary

1. **BugFix — 修复 DeepSeek-V4.1 Indexer 忽略 `multistream_dsv4_dsa_overlap=False` (`dsa_v41.py`, Commit `5c218fa9a`)**：在 `_prepare_indexer_inputs()` 与 `_quantize_indexer_query()` 补齐多流开关守卫（保留 `fused_prologue_qw` 快速路径优先级），关闭重叠时留在当前主流行进 query/weights 投影、RoPE 与量化，返回 `prepared.quantize_done = None`，消除无条件切流与跨流事件。
2. **Perf — Atlas A5 纯 Eager 小批量动态关闭多流重叠 (`hardware_profile.py` / `ascend_forward_context.py` / `aclgraph_utils.py` / `shared_experts.py` / `fused_moe.py` / `moe_mlp.py` / `dsa_v41.py`, Commit `e7a8c8fcd`)**：通过极简通用方案 S1（7 个生产文件总计 `+102/-27`，零改动 `platform.py` / `_310p/` / `model_runner.py`），由 `HardwareProfile.eager_multistream_overlap_max_disabled_tokens`（A5=512，A2/A3/310P=0）驱动，经 `should_use_multistream_overlap()` 8 级 DP-safe 短路守卫（优先读取 `max_tokens_across_dp` 避免 DP 集体通信死锁）与三处嵌套 `aclgraph_capture_scope()` 保护图捕获/预热，在 Atlas A5 8 卡纯 Prefill Eager (`enable_fused_mc2=0`) 上取得稳态 QPS `+4.47%`（`6.2481 → 6.5276 req/s`）、Replay 尾段 `L20–L39` `-18.1%`（`181.7 → 148.8 ms`）、Device Idle 气泡 `-28.2%`（`110.1 → 79.1 ms`）与 `6/6` Greedy Bit-Exact；并明确标注客观边界（`enable_fused_mc2=3` 下共享专家已融合进 MegaMoE，共享专家侧门控不产生叠加收益，但 DSA 与非融合 MoE 路径仍遵循门控）。
3. **测试与发布说明 (`test_eager_multistream_overlap.py` / `test_deepseek_v41_preprocess.py` / 2 份 AST 沙箱 UT / `23346.yaml`, Commit `0a0348f38`)**：完整覆盖 8 级门控边界、DP 一致性、ACLGraph 作用域嵌套、异常回退及静态门禁检查。

### PR #22872 Summary

1. **提前发起 O-Proj 权重异步 AllGather (`dsa_cp.py`, `+4/-4`)**：在 `_gather_and_restore_hidden_states()` 后立即发射 `all_gather_weights()`，与全局缓存更新和本地注意力重叠，将 O-Proj 权重等待阻塞从 `130/301 (58.37 ms)` 降至 `0/301`。
2. **消除 `o_proj_input` 冗余分配与零拷贝直通 (`dsa_v1.py`, `+11/-2`)**：无 Padding 连续路径零拷贝直通；有 Padding 时原地重绑定 `o_proj_input = padded_o_proj_input`（无需显式 `del`，进入 `_forward_o_proj` 前立即释放约 320 MiB 源缓冲）；空 Rank `oproj_tp_enable()` 惰性清零。131K 消除 `95.49 ms` 原始算子耗时（`29.27 ms ZerosLike + 66.22 ms TensorMove`），联合优化点 1 净省约 `85.9 ms`（`~1.85%`）。
3. **MoE PCP 通信前 MXFP8 (`CEIL`) 预量化 + 通用本地预路由 TopK (`prepare_finalize.py` `+50/-27`, `routed_experts.py` `+105/-33`, `fused_topk_router.py` `+10/-3`)**：基于 `origin/main` (`3a58e9ab4`，兼容 `#22230` / `#23884` / `#21680`) 在 `PrepareAndFinalizeWithAllGather` 中抽取共享的 `_pad_and_quantize_pcp_hidden_states()` 并将 `QuantType.W4A8MXFP` 并入 `DynamicMXQuantScaleAlg.CEIL` 分支（激活传输量削减 `48.4%`、`0.000e+00` Bit-Exact，并补齐 `lora_context` 回退守卫）；同时将 `router is None` 校验提前至 `forward_impl` 入口，通过仅含 4 项核心通用守卫（`dp_size == 1`、`max_tokens_across_pcp > 0`、精确 router 类型、`router.eplb_state is None`）的 `_can_pre_route_pcp(router)` 与 `_pre_route_pcp()` 在通信前本地完成 TopK 路由（`fused_topk_router.py` 将 `prepare_input_ids: bool = True` 透传至 `_compute_native_routing()`，预路由时传 `prepare_input_ids=False`，统一支持 `AscendFusedTopKRouter` 与 `AscendGroupedTopKRouter`），并经由 `prepare_pcp_pre_routed()` 按原生 dtype 直接 `all_gather` `hidden_states`、`topk_weights`、`topk_ids` 与可选 `pertoken_scale`（零位强转、零打包拷贝、不复用 `router_logits` 通道）；聚合后先执行 `capture_fn`，再以 `hidden_states=None, router_logits=None, pre_routed=...` 调用 `_select_experts()` 内联复用 `mix_placement` / `enable_force_eplb` / `enable_force_load_balance` 后处理逻辑（950PR/950DT 基准基于 3-AG 打包原型实测，本地 TopK 额外净省 `20K 5.87 ms` / `131K 16.84–35.63 ms`，最终原生 4-AG 重构进一步消除位强转与打包开销）。
