# PR Visual Walkthroughs (`zyz111222/pr`)

基于纯静态、零外部依赖（Zero-CDN）交互式 HTML + Inline SVG 构建的 Pull Request 全景拆解与性能优化归档库。

A zero-CDN static HTML & inline-SVG archive of technical Pull Request visual walkthroughs, sequence/dataflow diagrams, hardware ablations, and annotated code diffs.

- **GitHub Pages Portal**: https://zyz111222.github.io/pr/

## PR Index / 拆解报告索引

| PR | Target Repo | Commit | Highlights / 核心指标 | Visual Report (GitHub Pages) | Upstream PR |
| --- | --- | --- | --- | --- | --- |
| **#22872** | `vllm-project/vllm-ascend` | `b8dd7e151` | DeepSeek-V4 (W4A8MXFP / PCP=4) Prefill 优化：`950PR E2E` `20K -9.24% (+10.18%)` / `131K -8.50% (+9.29%)`（950DT 消融保留 `>92%` 收益）、`0.000e+00` Bit-Exact（`DynamicMXQuantScaleAlg.CEIL`）、极简 `+18/-8`（4 源码 + 4 UT，`+239/-11`）、263 UTs Passed（100% Diff Coverage） | [在线阅读 PR #22872 全景拆解](https://zyz111222.github.io/pr/pr-22872/) | [vllm-ascend#22872](https://github.com/vllm-project/vllm-ascend/pull/22872) |

### PR #22872 Summary

1. **提前发起 O-Proj 权重异步 AllGather (`dsa_cp.py`, `+4/-4`)**：在 `_gather_and_restore_hidden_states()` 后立即发射 `all_gather_weights()`，与全局缓存更新和本地注意力重叠，将 O-Proj 权重等待阻塞从 `130/301 (58.37 ms)` 降至 `0/301`。
2. **消除 `o_proj_input` 冗余分配与零拷贝直通 (`dsa_v1.py`, `+11/-2`)**：无 Padding 连续路径零拷贝直通；有 Padding 时原地重绑定 `o_proj_input = padded_o_proj_input`（无需显式 `del`，进入 `_forward_o_proj` 前立即释放约 320 MiB 源缓冲）；空 Rank `oproj_tp_enable()` 惰性清零。131K 消除 `95.49 ms` 原始算子耗时（`29.27 ms ZerosLike + 66.22 ms TensorMove`），联合优化点 1 净省约 `85.9 ms`（`~1.85%`）。
3. **MoE PCP 通信前 MXFP8 (`CEIL`) 预量化 + 3 路原生 AllGather (`prepare_finalize.py` `+1/-1` + `routed_experts.py` `+2/-1`)**：以极简 `+3/-2` 扩展 `#22230`（`ae3168938`）至 `QuantType.W4A8MXFP` 并补充 `lora_context is not None` 回退守卫，激活传输量削减 `48.4%`（`2.0 B → 1.03125 B/elem`），锁定 `DynamicMXQuantScaleAlg.CEIL` 实现严格位级一致（`0.000e+00`），并基于 950DT 四方案消融主动舍弃高耦合本地 TopK。
