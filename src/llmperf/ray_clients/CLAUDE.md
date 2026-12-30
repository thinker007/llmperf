[根目录](../../../CLAUDE.md) > [src](../../) > [llmperf](../) > **ray_clients**

## 模块职责

`ray_clients/` 收纳 Ray 压测路线的 5 个厂商客户端。每个客户端都是一个 `@ray.remote` 装饰的 `LLMClient` 子类，被 `RequestsLauncher`/`ActorPool` 派发执行。它们是"一个插座配多种插头"设计里的**插头**：主调度逻辑（`token_benchmark_ray.py` + `requests_launcher.py`）与厂商 API 差异在此隔离，新增厂商只需新增一个客户端 + 在 `common.py::construct_clients()` 加一个分支。

## 统一接口契约

所有客户端**必须**实现（见 `../ray_llm_client.py`）：

```python
def llm_request(self, request_config: RequestConfig) -> Tuple[Dict[str, Any], str, RequestConfig]:
    ...  # 返回 (metrics, generated_text, request_config) 三元组
```

- `metrics` 的键统一走 `common_metrics` 常量（`TTFT` / `INTER_TOKEN_LAT` / `E2E_LAT` / `REQ_OUTPUT_THROUGHPUT` / `NUM_*` / `ERROR_CODE` / `ERROR_MSG`）。
- 分词口径统一用固定的 Llama 分词器（`hf-internal-testing/llama-tokenizer`），保证跨模型 token 计数可比。
- 易错的协议解析（SSE 分帧）应抽成不依赖 Ray/网络的纯函数，便于普通 pytest 断言——`llmperf/anthropic_protocol.py` 的 `parse_data_line` / `extract_delta_text` 是**范例**（Anthropic 客户端与 `benchmark` 共用，不依赖 Ray）。

## 文件清单

| 文件 | 厂商 / 用途 | 采集方式 | 备注 |
|---|---|---|---|
| `openai_chat_completions_client.py` | OpenAI 兼容 `/chat/completions`（默认、最常用） | SSE 流式，内联解析 | 支持 `reasoning_content`；SSE 解析内联未抽纯函数（未被单测覆盖） |
| `anthropic_messages_client.py` | Anthropic 原生 `/v1/messages` | SSE 流式，纯函数分帧 | 由"借道 LiteLLM"改为原生客户端以获得更纯净延迟测量；有单测 |
| `litellm_client.py` | LiteLLM 支持的 100+ 家（万能兜底） | `litellm.completion` 流式 | — |
| `sagemaker_client.py` | AWS SageMaker Endpoint | `invoke_endpoint_with_response_stream` + `LineIterator` | 需 `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`/`AWS_REGION_NAME` |
| `vertexai_client.py` | GCP VertexAI Endpoint | 非流式 `:predict`，TTFT 记 -1、ITL 取总耗时对输出 token 的均值 | 需 `GCLOUD_PROJECT_ID`/`GCLOUD_REGION`/`VERTEXAI_ENDPOINT_ID`/`GCLOUD_ACCESS_TOKEN` |

## 已知口径差异与遗留问题（改动前必读）

- **指标装配统一走 `metrics_assembly.assemble_metrics()`**：客户端只负责采集原始量（逐 token 间隔列表、TTFT、总耗时、token 数、错误信息），不要手写 metrics 字典。客户端回传的 `INTER_TOKEN_LAT` 只是占位值（间隔之和，标量），最终值由 `metrics_assembly.finalize_request_metrics()` 计算（`token_benchmark_ray.py` 与 `llm_correctness.py` 共用）：流式客户端为 `(E2E - TTFT) / (可见 Token 数 - 1)`（可见 Token 数不大于 1 时为 0）；VertexAI（TTFT < 0）仍为和值除以输出 token 数。
- **`empty_response`（issue #3）**：没有错误码且没有可见文本的响应（如 HTTP 200 空流）由 `assemble_metrics()` 记为 `empty_response`，计入错误率，不进延迟分位数（与 benchmark 一致）。已有错误码不被覆盖。因此客户端的 `except` 分支必须给出非 `None` 的错误码，拿不到时记 `-1`，否则失败请求会被误记成 `empty_response`。
- **截断流**：没收到结束标记且无其他错误时记 `truncated_stream`（优先于 `empty_response`）。OpenAI 客户端看 `data: [DONE]`，Anthropic 看 `message_stop`，通过 `assemble_metrics(truncated=...)` 传入。LiteLLM 客户端看不到结束标记，改用 `litellm_compat.stream_was_truncated()`（litellm 会给截断流补 `finish_reason="stop"`，要看包装器的 `received_finish_reason`）；只对 `openai`、`anthropic`、`azure`、`groq`、`deepseek`、`openrouter` provider 生效，结束原因到了而结束标记没到时检测不出。SageMaker/VertexAI 不检测。
- **服务端用量（issue #7）**：计数规则在 `llmperf/token_accounting.py`（不依赖 Ray）。OpenAI、Anthropic、LiteLLM 客户端读取服务端用量，SageMaker/VertexAI 用本地估算。OpenAI 客户端默认带 `stream_options.include_usage`（`--additional-sampling-params '{"stream_options": null}'` 可去掉该字段），把 `usage` 与 `reasoning_delivered` 传给 `assemble_metrics()`。每个请求记 `output_token_source`（`server` / `local_estimate`）和 `number_visible_tokens`；`empty_response` 的错误信息附服务端输出 Token 数。
- **Anthropic 用量（issue #9）**：只读 `message_delta` 的 `usage`（累计值，推理数在 `output_tokens_details.thinking_tokens`）；`message_start` 的 `output_tokens` 只是占位，流在 `message_delta` 前断掉时退回本地估算。下发了 thinking 文本时，它通常只是摘要，可见 Token 数改用下发文本的本地估算（输出数和吞吐量仍用服务端用量）。
- **LiteLLM 用量（issue #9）**：读流包装器保存的 `response.chunks`（跳过首块），**不读**末尾发出的 `usage` 块，因为服务端没给用量时 litellm 会在那里填自己的估算。`get_supported_openai_params` 声明支持 `stream_options` 的模型默认加该字段；其余模型若服务端不主动返回用量，就记为 `local_estimate`。网关拒绝该字段时传 `"stream_options": null`。OpenAI 与 Anthropic 之外的厂商只用假后端验证过。已知限制（litellm 1.61.13 实测）：Anthropic 的 thinking 文本和推理数都不透传，ITL 走本地估算；`"stream_options": null` 时 litellm 对 OpenAI 端点仍会自己加 `include_usage`。
- **失败记录（issue #4）**：`litellm_client.py` 失败时记异常信息和异常的 `status_code`（没有则记 -1）；`sagemaker_client.py` 的 `ttft` 始终是相对请求开始的耗时，没读到任何行就失败时为 0。
- 5 个客户端的返回类型注解仍写作 `-> Dict[str, Any]`，与契约 `-> Tuple[...]` 不符（运行期返回值正确，仅注解误导）。

## 新增一个客户端的标准流程

1. 在本目录新建 `xxx_client.py`，实现 `@ray.remote class XxxClient(LLMClient)` 与 `llm_request`（返回三元组）。
2. 在 `../common.py::construct_clients()` 加分支，并把 `xxx` 加入 `SUPPORTED_APIS`。
3. 把易错的分帧/解析抽成纯函数，在 `tests/` 加纯函数单测（参考 anthropic）。

## 变更记录 (Changelog)

- 2026-12-28（issue #9，Anthropic/LiteLLM 客户端采用服务端用量）：新增 `token_accounting.parse_anthropic_usage()`。
- 2026-12-28（issue #7，OpenAI 客户端采用服务端用量）：新增 `llmperf/token_accounting.py`；`assemble_metrics()` 增加可选参数 `usage` / `reasoning_delivered`（不读服务端用量的客户端无需改动）。
- 2026-12-28（失败记录可诊断，issue #4）：LiteLLM 失败时 `error_msg`/`error_code` 带异常信息和状态码；SageMaker 读流中途失败时 TTFT 不再是绝对时钟值。
- 2026-12-27（Ray 客户端指标装配收口）：5 个客户端末尾重复的 metrics 装配块抽成 `ray_clients/metrics_assembly.py::assemble_metrics()`（纯函数，参数全部 keyword-only 且必填，漏传直接 `TypeError`；吞吐量在函数内统一计算）。顺带修复：sagemaker/vertexai 原先把 `INTER_TOKEN_LAT` 存成列表，`finalize_request_metrics()` 做 `/=` 时抛 `TypeError`，现统一为和值。新增 `tests/test_ray_client_metrics.py`（4 函数 / 25 例，假网络+假时钟驱动 5 个客户端），全仓 118 函数 / 153 例全绿；openai/anthropic/litellm 输出经重构前后快照对比逐字段一致。sagemaker/vertexai 仅用假后端验证过，未连真实端点。
- 2026-11-21（Ray 路线原生 Anthropic 按密钥自动路由）：`token_benchmark_ray.py --llm-api` 默认值改为 `None`，由 `common.resolve_llm_api()` 决定——显式值优先，否则按已配置的密钥判定：只配 `ANTHROPIC_API_KEY` 走原生 `/v1/messages` 客户端，其余（只配 `OPENAI_API_KEY`、两者都配、都没配）仍走 `openai`。`anthropic_messages_client.resolve_endpoint()` 抽成纯函数：`ANTHROPIC_*` 优先，缺失时回退 `OPENAI_API_BASE/KEY`（去尾部 `/v1`，防 `/v1/v1/messages`）。新增 7 个测试函数，全仓 111 函数 / 125 例全绿；实测 `--model anthropic-ccmax/claude-sonnet-5-5` 三条路径（显式 `anthropic`、仅 `ANTHROPIC_*` 自动、仅 `OPENAI_*` 自动 → `openai`）经同一网关均 0 错误。
- 2026-07-19（高危修复）：**H1** `openai_chat_completions_client.py` 补上 content 分支内 `most_recent_received_token_time = time.monotonic()` 更新，修复逐字延迟(ITL)退化为累计值的测量错误（此前该变量初始化后从未更新）。**H4/H5** `vertexai_client.py`：`response_code` 预置为 `None`（避免 `requests.post` 抛错时 except 分支 `UnboundLocalError` 掩盖真异常）；`GCLOUD_ACCESS_TOKEN` 的 `.strip()` 延后到非空校验之后（避免未设置时 `None.strip()` 抛 `AttributeError` 使友好 `ValueError` 不可达）；去掉重复的 `print(response_code)`。
- 此前：`anthropic` 由借道 LiteLLM 改为原生 `/v1/messages` 客户端，去中间层以获得更纯净的延迟测量。
