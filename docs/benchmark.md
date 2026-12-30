# Async SDK Benchmark (`llmperf.benchmark`)

轻量 asyncio 压测入口，直接压 `litellm.acompletion()`，无需 Ray。

## 用法

```bash
python -m llmperf.benchmark \
  --model gpt-4o \
  --mean-input-tokens 550 --stddev-input-tokens 150 \
  --mean-output-tokens 150 --stddev-output-tokens 80 \
  --num-concurrent-requests 10 \
  --max-num-completed-requests 100 \
  --timeout 600 \
  --results-dir ./results \
  --metadata "env=prod,version=1.0"
```

不传 `--results-dir` 时只把 summary 打印到 stdout；传了则额外落盘
`<model>_<in>_<out>_summary.json` 和 `..._individual_responses.json` 两个文件。

## 开环速率模式（`--request-rate`，2026-07-20 新增）

默认（不传 `--request-rate`）是**闭环**压测：固定 N 个并发槽，上一个请求返回才发下一个，回答"固定并发下延迟多少"。加上 `--request-rate` 后切换为**开环**压测：请求按泊松过程（指数分布间隔）在计划时刻到达并发出，不等前序请求返回，回答"流量以 X QPS 到达时服务会不会排队恶化"——这是 vLLM `benchmark_serving` 等主流工具同款的测量口径。

```bash
python -m llmperf.benchmark \
  --model gpt-4o \
  --request-rate 5 \
  --num-concurrent-requests 50 \
  --max-num-completed-requests 200 \
  --timeout 600
```

- `--request-rate` 必须 > 0（每秒到达请求数）。
- 开环下 `--num-concurrent-requests` 语义变为**最大在途请求数上限**：服务恶化时新到达会先排队等名额，防止客户端无限堆积。
- 计划到达时刻已超过 `--timeout` 的请求不会生成；拿到名额时预算已尽的请求不发射、不产生记录（与闭环"到点停发"口径一致）。
- summary 新增三个键：`scheduling_delay_s`（统计块：实际发出时刻 − 计划到达时刻，反映客户端因在途上限排队的程度；对**所有已发射请求**统计，含失败的）、`achieved_requests_per_s`（实际达成速率，与 `--request-rate` 目标差距大说明在途上限或客户端在限流）、`request_rate`（目标值回显）。individual 记录相应多一个 `scheduling_delay_s` 字段。闭环运行的输出结构完全不变。
- **语义提示**：开环下错误率天然可能高于闭环——请求不等前序返回，服务过载时会真实暴露排队与超时，这正是该模式的测量目的。

## HTTP 直连模式（`--api-base`，2026-07-22 新增）

默认压测经由 `litellm.acompletion()` 发请求。加上 `--api-base` 后**绕开 litellm SDK**，改用 `requests` 直接 POST 目标地址的 OpenAI 兼容 `/chat/completions` 流式端点，手工解析 SSE——用于测自建/网关端点的"裸延迟"（不含 SDK 层开销），或 litellm 尚未识别的 model 名称前缀。仓库 Ray 路线上 `--llm-api anthropic` 从借道 litellm 改为原生客户端就是同一个理由：去掉中间商，把延迟测准。

```bash
python -m llmperf.benchmark \
  --model my-served-model \
  --api-base http://localhost:8000/v1 \
  --api-key-env MY_API_KEY \
  --num-concurrent-requests 20 \
  --max-num-completed-requests 100
```

- `--api-base`：目标端点的 base URL，本模块会拼上 `/chat/completions`。不传 = 现状不变，继续走 litellm。
- `--api-key-env`：从该环境变量读 Bearer token（默认 `OPENAI_API_KEY`）。变量未设置时**不会报错退出**——只在 stderr 打一条告警后继续、不带 `Authorization` 头，因为本模式的典型场景（本地自建/内网端点）常常压根没有鉴权，比 Ray 路线的 openai 客户端更宽松。
- **协议假设**：仅支持标准 OpenAI 兼容流式 `/chat/completions`（vLLM/TGI/LM Studio/绝大多数网关的默认行为）。原生 Anthropic `/v1/messages` 用下一节的 `--llm-api anthropic`。
- **并发实现**：`requests` 是同步库，本模式通过一个**专属线程池**（大小 = `--num-concurrent-requests`）桥接进 asyncio 调度，不占用/受限于 asyncio 全局默认 executor（容量固定 `min(32, cpu+4)`）。因此并发数越大，实际会开等量的操作系统线程，请按需设置。
- summary 新增 `backend` 键（`"http"` 或 `"litellm"`，始终写入）；不写入网关地址（直连模式的 `error_msg` 里主机名记为 `<api_base>`）；需要区分网关时用 `--metadata gateway=名字`。
- 闭环、开环（`--request-rate`）两种调度模式都可以叠加 `--api-base` 使用，管线其余部分（指标聚合、CLI 参数、落盘）零改动。

## 直连原生 `/v1/messages`（`--llm-api anthropic`）

显式指定才直连，不传时行为与上文一致（litellm，或 `--api-base` 直连 OpenAI 兼容端点）。

```bash
export ANTHROPIC_API_KEY=sk-ant-xxx
python -m llmperf.benchmark \
  --model claude-sonnet-5-6 \
  --llm-api anthropic \
  --num-concurrent-requests 10 \
  --max-num-completed-requests 100
```

- **地址**：`--api-base` → `ANTHROPIC_API_BASE` → `https://api.anthropic.com`。末尾的 `/v1` 会去掉，再拼 `/v1/messages`。
- **密钥**：默认读 `ANTHROPIC_API_KEY`（发送为 `x-api-key`），`--api-key-env` 可覆盖；未设置时只告警、不带该头。与 Ray 路线不同，**不**回退到 `OPENAI_*`。`ANTHROPIC_VERSION` 可覆盖默认的 `2023-06-01`。
- **请求体**：只有 user 消息；`max_tokens` 为按输出分布采样的值；`--additional-sampling-params` 照常合并。
- **计数**：用量只取 `message_delta`（累计值），`message_start` 的开场计数不采用；`thinking_delta` 下发了文本即计入 TTFT。下发的 thinking 通常只是摘要，而服务端输出数按原始推理计，所以此时可见 Token 数取下发文本的本地估算；输出 Token 数和吞吐量仍用服务端用量。
- **错误**：非 200 记状态码和响应体；流内 `error` 事件记错误类型（如 `overloaded_error`）和消息。
- **结果**：summary 的 `llm_api` 记实际使用的协议：`anthropic`、`openai`（`--api-base` 直连）或 `litellm`（走 SDK，协议由 litellm 按 model 决定）；`backend` 为 `http`，结果里不记网关地址。
- 闭环、开环、warmup 均可用；协议解析与 Ray 路线共用 `llmperf/anthropic_protocol.py`，不引入 Ray。

## Token 计数与 ITL（服务端用量）

litellm 与 OpenAI 兼容直连都默认请求服务端用量（`stream_options.include_usage`；`/v1/messages` 直连自带用量、不发该字段），规则与 Ray 路线共用（`llmperf/token_accounting.py`）：

- **输出 Token 数**以服务端用量为准（含推理内容），吞吐量用它；缺失时退回本地估算。individual 记录的 `output_token_source` 为 `server` 或 `local_estimate`。
- **ITL** = `(E2E - TTFT) / (可见 Token 数 - 1)`，不大于 1 时为 0。可见 Token 数记在 `number_visible_tokens`：推理内容未下发时，取服务端输出数减推理 Token 数；服务端没给推理明细时改用本地估算。原生 `/v1/messages` 下发了 thinking 文本时同样用本地估算（见上文）。
- **关闭**：网关不接受该字段时传 `--additional-sampling-params '{"stream_options": null}'`。litellm 方式下，发往官方 OpenAI 地址时 litellm 1.61.13 仍会自行补上该字段；网关地址请用 `OPENAI_API_BASE`（或 `--api-base` 走直连），此时不发送。
- litellm 在服务端没给用量时会自己估一个末帧，本工具不采用它，只认原始分块里的用量；首个分块里的用量视为开场占位，同样不采用。
- **开场占位用量（HTTP 直连与 Ray 的 OpenAI 客户端）**：首个分块带 `choices` 且没有 `finish_reason` 时，它的 `usage` 不采用。

## 与原 Ray 版（`token_benchmark_ray.py`）的差异

- **并发引擎**：asyncio worker-pool 替代 Ray + threading，零重依赖。
- **分词器**：本地估算用 `litellm.token_counter`（按 model）替代固定 Llama 分词器。
- **ITL 公式与计数规则**：与 Ray 版流式客户端一致（VertexAI 除外），但本地估算的分词器不同，走估算的数值**不可直接对比**。
- **`--timeout` 语义**：整体测试时长上限，到点停止派发新请求，不 cancel 在途请求；已发出的请求等其自然完成后计入统计。单个请求透传给底层 HTTP 的超时是**当前剩余预算**（`--timeout` 减去已耗时），而非每个请求都重新拿满一个 `--timeout`——这样临近整体预算末尾发出的慢请求不会再独占一整个超时窗口。

## 健壮性行为（2026-07-15 硬化）

- **空响应计为失败**：请求成功返回但没有任何可见文本时，记 `error_code = "empty_response"`、计入错误率、不进延迟分位数；有服务端用量时错误信息附服务端输出 Token 数。
- **截断流计为失败**：流结束时没等到结束标记、也没有其他错误，记 `error_code = "truncated_stream"`，不进延迟分位数（没有可见文本也记它，不记 `empty_response`）。HTTP 直连的结束标记是 `data: [DONE]`（OpenAI 兼容）或 `message_stop`（Anthropic）。**不发结束标记的网关会让每个请求都失败。**
- **已知限制（litellm 方式的截断检测）**：litellm 不透出结束标记，这里改看服务端有没有给过结束原因（litellm 会给截断流补一个假的 `stop`，不能看它）。只对 litellm 报告为 `openai`（含 `together_ai`、`mistral` 等）、`anthropic`、`azure`、`groq`、`deepseek`、`openrouter` 的模型检测；结束原因到了、结束标记没到时检测不出；从不发结束原因的 OpenAI 兼容网关会被记为截断。
- **流内错误计为失败**：HTTP 直连下，流里出现 `{"error": {...}}` 帧（即使前面已有内容、流也正常结束）记该错误的 `code` 与 `message`；`code` 为 null 时记 `-1`，与 Ray 版 OpenAI 客户端一致。
- **单请求错误隔离**：任何单个请求内部抛出的异常都会被就地转成一条带 `error_code`/`error_msg` 的失败记录，不会中断并发池里的其他请求。错误码取自异常的 `status_code`（保留合法的 `0`，仅在缺失时才记 `"unknown"`）。
- **`--metadata` 校验与优先级**：格式必须是 `key=value`（逗号分隔多项）；某项缺 `=` 会直接报错退出（退出码 2）。用户 metadata 键若与内建汇总字段（`model` / `num_concurrent_requests` / `timestamp` / `litellm_version`）撞名，会被忽略并在 stderr 打印告警——内建字段永远优先。
- **数值参数下限**：`--num-concurrent-requests` 与 `--max-num-completed-requests` 必须 ≥ 1，`--timeout` 必须 > 0；否则报错退出（退出码 2），不再静默跑出一份空报告。
- **`--additional-sampling-params` 必须是 JSON 对象**：非法 JSON 或合法但非对象（如 `'[1,2]'`、`'5'`）都会报错退出（退出码 2），而不是把非法值透传到底层导致压测中途崩溃。
