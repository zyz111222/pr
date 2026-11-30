# PR Visual Walkthroughs (`zyz111222/pr`)

基于纯静态、零外部依赖（Zero-CDN）交互式 HTML + Inline SVG 构建的 Pull Request 全景拆解与性能优化归档库。

A zero-CDN static HTML & inline-SVG archive of technical Pull Request visual walkthroughs, sequence/dataflow diagrams, hardware ablations, and annotated code diffs.

- **GitHub Pages Portal**: https://zyz111222.github.io/pr/

## PR Index / 拆解报告索引

| PR | Target Repo | Commit | Highlights / 核心指标 | Visual Report (GitHub Pages) | Upstream PR |
| --- | --- | --- | --- | --- | --- |
| **#22872** | `vllm-project/vllm-ascend` | `f05cbd5cc` | DeepSeek-V4 (W4A8MXFP / PCP=4) Prefill 优化：`950PR E2E` `20K -9.24% (+10.18%)` / `131K -8.50% (+9.29%)`、`0.000e+00` Bit-Exact（`DynamicMXQuantScaleAlg.CEIL`）、3 路原生 AG + 通用本地预路由 TopK（5 源码 `+147/-26` + 5 精简 UT `+309/-3`）、289 UTs + 266 Regression Passed（100% Diff Coverage `110/110`） | [在线阅读 PR #22872 全景拆解](https://zyz111222.github.io/pr/pr-22872/) | [vllm-ascend#22872](https://github.com/vllm-project/vllm-ascend/pull/22872) |

### PR #22872 Summary

1. **提前发起 O-Proj 权重异步 AllGather (`dsa_cp.py`, `+4/-4`)**：在 `_gather_and_restore_hidden_states()` 后立即发射 `all_gather_weights()`，与全局缓存更新和本地注意力重叠，将 O-Proj 权重等待阻塞从 `130/301 (58.37 ms)` 降至 `0/301`。
2. **消除 `o_proj_input` 冗余分配与零拷贝直通 (`dsa_v1.py`, `+11/-2`)**：无 Padding 连续路径零拷贝直通；有 Padding 时原地重绑定 `o_proj_input = padded_o_proj_input`（无需显式 `del`，进入 `_forward_o_proj` 前立即释放约 320 MiB 源缓冲）；空 Rank `oproj_tp_enable()` 惰性清零。131K 消除 `95.49 ms` 原始算子耗时（`29.27 ms ZerosLike + 66.22 ms TensorMove`），联合优化点 1 净省约 `85.9 ms`（`~1.85%`）。
3. **MoE PCP 通信前 MXFP8 (`CEIL`) 预量化 + 通用本地预路由 TopK (`prepare_finalize.py` `+4/-2`, `routed_experts.py` `+118/-15`, `fused_topk_router.py` `+10/-3`)**：基于 `origin/main` (`3a58e9ab4`，兼容 `#22230` / `#23884` / `#21680`) 扩展至 `QuantType.W4A8MXFP`（复用 3 路原生 `pcp_group.all_gather` 与 `DynamicMXQuantScaleAlg.CEIL`，激活传输量削减 `48.4%`、`0.000e+00` Bit-Exact，并补齐 `lora_context` 回退守卫）；同时通过仅含核心通用守卫（含 `tp_group.world_size == 1`）的 `_can_pre_route_pcp()` / `_pre_route_pcp()` / `_unpack_pre_routed_pcp()` 在通信前本地完成 TopK 路由（`fused_topk_router.py` 将 `local_input_ids` 透传至 `_compute_native_routing()`，统一支持 `AscendFusedTopKRouter` 与 `AscendGroupedTopKRouter`；聚合后先执行 `capture_fn`，再通过 `_select_experts(..., *, pre_routed=...)` 保留独立后处理逻辑并执行 `mix_placement` / `enable_force_eplb` / `enable_force_load_balance`），950DT 消融额外净省 `20K 5.87 ms` / `131K 16.84–35.63 ms`。
