[根目录](../../../CLAUDE.md) > [src](../../) > [llmperf](../) > **benchmark**

## 模块职责

**本模块已完工，2026-07-15 完成一轮"生产可用性硬化"迭代（A1-A4 运行期正确性 + B1-B4 健壮性边界），2026-07-20 新增开环请求速率模式（`--request-rate`，泊松到达 + 在途上限），2026-07-22 新增 HTTP 直连模式（`--api-base`，绕开 litellm SDK 直连 OpenAI 兼容端点）。** `python -m llmperf.benchmark` 是可用的 CLI 入口。

> 开环模式设计规格见 `docs/superpowers/specs/2026-07-20-benchmark-open-loop-design.md`、实施计划见 `.../plans/2026-07-20-benchmark-open-loop.md`；HTTP 直连模式设计规格见 `.../specs/2026-07-22-benchmark-http-direct-mode-design.md`、实施计划见 `.../plans/2026-07-22-benchmark-http-direct-mode.md`。不传 `--request-rate`/`--api-base` 时行为与输出结构完全不变。

> 硬化迭代的设计规格见 `docs/superpowers/specs/2026-07-15-benchmark-production-hardening-design.md`、实施计划见 `docs/superpowers/plans/2026-07-15-benchmark-production-hardening.md`。本轮引入两处**有意的语义变更**：(A3) 空流从"成功"改判为 `empty_response` 错误；(B2) 单请求 HTTP 超时从"固定 `config.timeout`"改为"剩余预算 `config.timeout − 已用时`"。

在不引入 Ray/threading/pandas/transformers 的前提下，用 `asyncio` worker-pool 直接压测 `litellm.acompletion()`，保留 `token_benchmark_ray.py` 的度量灵魂（TTFT/ITL/E2E/吞吐/错误率），与旧的 Ray 压测路线**并存、零侵入**（不 import、不修改旧代码）。核心动机是"压测 LLM 是 I/O 密集型任务，Ray 的多进程并行毫无必要，asyncio 能更省更快地完成同一调度职责"。

设计与实施计划的完整文档：
- `docs/superpowers/specs/2026-06-28-litellm-benchmark-integration-design.md`（设计规格，Draft v5，含并发模型、指标换算公式、CLI 参数表、风险清单）
- `docs/superpowers/plans/2026-06-28-litellm-benchmark-integration-plan.md`（5 个 Task 的 TDD 实施计划，checkbox 已回填为完成状态）
- `docs/benchmark.md`（面向用户的使用文档，含与 Ray 版的口径差异说明）

## 当前实现状态

| 文件 | 状态 |
|---|---|
| `src/llmperf/benchmark/__init__.py` | **已完成** — 导出 `run_benchmark`/`summarize`/`BenchmarkConfig` |
| `src/llmperf/benchmark/sonnet.txt` | **已完成** — 从 `../sonnet.txt` 复制的采样语料 |
| `src/llmperf/benchmark/prompts.py` | **已完成**（Task 1） |
| `src/llmperf/benchmark/metrics.py` | **已完成**（Task 2） |
| `src/llmperf/benchmark/runner.py` | **已完成**（Task 3） |
| `src/llmperf/benchmark/__main__.py` | **已完成**（Task 4） |
| `src/llmperf/benchmark/record.py` | **已完成** — `build_record()`：litellm 与 HTTP 直连共用的单请求记录装配 |
| `src/llmperf/benchmark/http_client.py` | **已完成**（HTTP 直连模式，2026-07-22） |
| `tests/test_benchmark_prompts.py` | **已完成** — 4 用例 |
| `tests/test_benchmark_metrics.py` | **已完成** — 14 用例（+A3 空流） |
| `tests/test_benchmark_runner.py` | **已完成** — 17 用例（+A1/A2/A4/B2 硬化 + 非 dict 采样参数不逃逸） |
| `tests/test_benchmark_cli.py` | **已完成** — 8 用例（+B1/B3/B4 硬化 + 采样参数非对象退出） |
| `docs/benchmark.md` | **已完成**（Task 5） |

## 入口与启动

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

不传 `--results-dir` 时只把 summary 打到 stdout；传了则额外落盘 `<model>_<in>_<out>_summary.json` 与 `..._individual_responses.json`。也可以直接 `from llmperf.benchmark import run_benchmark, summarize, BenchmarkConfig` 作为库使用。

## 对外接口

### `prompts.py`
```python
def sample_random_positive_int(mean: int, stddev: int) -> int
def sample_output_len(mean_output_tokens: int, stddev_output_tokens: int) -> int
def sample_prompt(model: str, mean_input_tokens: int, stddev_input_tokens: int, expect_output_tokens: int) -> Tuple[str, int]
```
- 逻辑移植自 `../utils.py::randomly_sample_sonnet_lines_prompt`（同样是"高斯采样目标 token 数 → 从打乱的 sonnet 行里拼接 → 超出部分截断最后一行"的算法），但把固定的 `LlamaTokenizerFast` 分词器换成了 `litellm.token_counter(model=model, text=text)`——按目标模型精确计费 token，而不是用统一分词器保证跨模型文本等长。
- **口径差异（有意为之，非 bug）**：`sample_prompt()` 返回的 token 数是对**最终拼接完成的文本**重新用 `token_counter` 算一遍的结果，而不是采样时的目标值。
- **`stddev_input_tokens == 0` 的收敛保护**：`random.gauss(mean, 0)` 是确定性的，如果这个确定性采样值小于 prompt 基底前缀本身的 token 数，原版 `utils.py` 那种"不断重采样直到超过阈值"的 while 循环会**死循环**（这是从原始 llmperf 代码原样移植过来的既有 bug，本次实现测试时才被 `test_sample_prompt_converges_with_small_mean` 触发暴露）。代码对 `stddev == 0` 做了 `max(num_prompt_tokens, get_len(prompt))` 钳制而非进入 while 循环；`stddev > 0` 时行为与原版一致。改动这段逻辑时务必保留这个分支，否则会复现挂死。

### `metrics.py`
```python
def derive_request_metrics(raw: Dict[str, Any]) -> Dict[str, Any]
def summarize(results: List[Dict[str, Any]], wall_clock_s: float) -> Dict[str, Any]
# 内部工具（下划线前缀，仍可直接测）：
def _safe_div(numerator: float, denominator: float) -> Optional[float]
def _safe_stdev(data: List[float]) -> Optional[float]
def _safe_quantiles(data: List[float]) -> Dict[str, Optional[float]]
```
- `derive_request_metrics(raw)`：纯函数，补齐三个派生字段：`INTER_TOKEN_LAT`（口径与旧 Ray 路线不同，见下）、`REQ_OUTPUT_THROUGHPUT = n_out/e2e`（`e2e<=0` 时为 0）、`NUM_TOTAL_TOKENS = n_in+n_out`。
- `summarize(results, wall_clock_s)`：过滤出成功请求，算 6 个 key 的 `mean`/`min`/`max`/`stddev`/`p25~p99`，再算整体 `error_rate`/`error_code_frequency`/吞吐/每分钟完成数，全部做了除零保护。
- `_safe_quantiles`/`_safe_stdev`/`_safe_div` 把 `statistics` 在样本数 `<2` 时抛异常的边界统一收敛掉（DRY）。
- 所有 key 名从 `../common_metrics.py` import，不重新定义字符串字面量。

### `runner.py`
```python
@dataclass class BenchmarkConfig  # model, mean/stddev_input_tokens, mean/stddev_output_tokens,
                                    # num_concurrent_requests=10, max_num_completed_requests=10,
                                    # timeout=90, additional_sampling_params={}
async def run_benchmark(config: BenchmarkConfig) -> Tuple[List[Dict[str, Any]], float]
async def _single_request(config, prompt_text, num_input_tokens, sampled_max_tokens,
                          request_timeout: Optional[float] = None) -> Dict[str, Any]
# 纯函数，可直接单测（A1 防御式提取）：
def _get(delta: Any, key: str) -> Optional[str]          # dict 用 .get，pydantic 对象用 getattr
def extract_content(delta: Any) -> Optional[str]         # reasoning_content or content，任一缺失/异型都不炸
# 开环模式（2026-07-20）：
def _arrival_offsets(rate: float, count: int, horizon: float) -> List[float]  # 泊松到达时刻表（纯函数）
async def _dispatch_at(config, text, n_in, max_tokens, offset, start, sem, results, executor=None) -> None
# HTTP 直连模式（2026-07-22）：
def _build_body(config, prompt_text, sampled_max_tokens) -> Dict[str, Any]  # 两条后端共用请求体（纯函数）
```

### `record.py`
```python
def build_record(*, num_input_tokens, ttft=0.0, e2e=0.0, generated_text="", local_tokens=0,
                 usage=None, reasoning_delivered=False, error_code=None, error_msg="") -> Dict[str, Any]
```
- 计数与错误判定规则来自 `../token_accounting.py`，与 Ray 路线同一份。

### `http_client.py`（HTTP 直连模式，2026-07-22 新增）
```python
def parse_sse_line(raw_line: bytes) -> Optional[Dict[str, Any]]     # 'data: {...}' -> dict；[DONE]/空行/非data行 -> None
def extract_delta_text(data: Dict[str, Any]) -> Optional[str]       # choices[0].delta 取文本，choices=[] 安全返回 None（H3 同款）
def single_request_sync(model, api_base, api_key_env, num_input_tokens, request_timeout, body) -> Dict[str, Any]
```
- `single_request_sync` 是唯一含 I/O 的入口：`requests.post(..., stream=True)` + 逐行 SSE 解析，**全程自洽 try/except，绝不外抛**（与 `_single_request` 的 A2 契约一致）。刻意保持完全同步——它总是在线程池里执行（见下），函数体内不做任何 asyncio 操作。
- `token_counter`（复用 litellm）对 litellm 不识别的 model 名仍有 `cl100k_base` 兜底编码器，HTTP 路径的 token 计数口径与 litellm 路径一致，无需第二套分词逻辑。
- **开环速率模式（2026-07-20）**：`BenchmarkConfig.request_rate` 非 `None`（须 > 0，否则 `run_benchmark` 抛 `ValueError`）时走开环分支——`_arrival_offsets` 生成泊松到达时刻表（首到达 0 时刻、间隔 `random.expovariate(rate)`、越过 `timeout` horizon 截断），每个到达一个 `_dispatch_at` task：睡到计划时刻 → `Semaphore(num_concurrent_requests)` 抢在途名额 → 拿到名额后重查全局预算（已尽则不发射、不产生记录）→ 发射并在结果里记 `SCHED_DELAY`（实际发出 − 计划到达，**对含失败的全部已发射请求记录**，客户端排队与成败无关）。闭环分支代码原样保留，闭环结果不带 `SCHED_DELAY` 键。
- **HTTP 直连模式（2026-07-22）**：`BenchmarkConfig.api_base` 非 `None` 时，`_single_request` 分发给 `http_client.single_request_sync`（同步函数），经 `loop.run_in_executor(executor, ...)` 桥接进 asyncio；`executor` 是 `run_benchmark` 按需创建的**专属** `ThreadPoolExecutor(max_workers=num_concurrent_requests)`（`finally` 块里 `shutdown(wait=False)`），不依赖/受限于 asyncio 全局默认 executor（容量固定 `min(32, cpu+4)`）。闭环 `worker()` 与开环 `_dispatch_at` 都把这个 executor 透传给 `_single_request`（`executor=None` 时行为等价于原来——落到默认 executor，但只有 `api_base` 设置时才会真正跑到这条分支）。两条后端共用的请求体构造抽成 `_build_body`（纯函数，供 litellm/HTTP 两条路径各自在自己的 try 块里调用，保持 A2"非 dict 采样参数不逃逸"契约在两条路径上都成立）。
- **并发模型（闭环默认）：worker-pool，钉死不用 `gather` 批处理**。`run_benchmark` 预生成恰好 `max_num_completed_requests` 条 prompt 放进有界 `asyncio.Queue`，`num_concurrent_requests` 个常驻协程各自死循环 `queue.get_nowait()` 取任务，任一请求完成立刻取下一个。这直接避免了旧 Ray 路线历史上真实踩过的 `#59` bug（commit `f1d6bed`）——"凑够一批再一起等"的语义下，在途请求数会从 N 塌陷到 1 再回弹，拖慢吞吐。`tests/test_benchmark_runner.py::test_run_benchmark_concurrency_stays_at_n` 专门验证"队列有货时持续保持 == N"（不只是"峰值 ≤ N"这种弱断言）。
- **`--timeout` 与单请求超时（B2 硬化）**：`--timeout` 到点后 worker 停止取新任务，但不 cancel 在途请求，等其自然完成后计入统计。给 `acompletion` 透传的 HTTP 层 `timeout` **不再是固定的 `config.timeout`**，而是 worker 每次取任务前算出的**剩余预算** `max(0.0, config.timeout − elapsed)`（`elapsed` 由单次 `time.monotonic()` 采样得出）。这样单个慢请求最多拖到整体预算耗尽，而不是在预算末尾还能再独占一整个 `config.timeout`。`_single_request` 的 `request_timeout` 参数为 `None` 时回退到 `config.timeout`（保持库直调时的旧行为）。守护测试：`test_worker_derives_shrinking_budget`（monotonic 前进 → 断言 `0 < 透传 timeout < config.timeout`，能抓住"退回固定 config.timeout"的回归）。
- **`_single_request` 绝不让异常逃逸（A2 硬化）**：流式采集骨架照搬 `ray_clients/litellm_client.py:61-103`（只把同步 `for` 换成 `async for`），整个请求生命周期包在 `try/except Exception as e` 内，`num_output_tokens`/`token_counter` 计费也移进 `try`——任何环节抛错都被就地转成一条带 `error_code`/`error_msg` 的 result dict 返回，**不会**冒泡到 worker 协程把整个池带崩。
- **错误码从异常真实提取，且保留 `status_code == 0`（A4 硬化）**：`sc = getattr(e, "status_code", None); error_code = "unknown" if sc is None else str(sc)`。原代码写的是 `sc or "unknown"`，会把合法的 `status_code == 0` 误吞成 `"unknown"`——已修正为只在 `None` 时才落 `"unknown"`。
- **空流判为失败（A3 硬化，语义变更）**：请求成功返回但 `generated_text == ""`（模型没吐任何 token）时，`error_code` 置为 `"empty_response"`。此前这类请求被计为成功、污染分位数统计。`metrics.summarize` 因此会把它计入 `number_errors` / `error_code_frequency`。
- **截断流判为失败（语义变更）**：流没收到结束标记且无其他错误时记 `"truncated_stream"`（优先于 `empty_response`）。直连看 `_Protocol.is_end`；litellm 路径看 `litellm_compat.stream_was_truncated()`，限制见 `docs/benchmark.md`。
- **`reasoning_content` 与 `content` 都计入（A1 硬化）**：推理模型的思维链与正文都进 `generated_text` 和 TTFT 判定——对应仓库历史上 `80a6566` 修的"流式下没提取 reasoning_content 导致 TTFT 算错"那个坑。本轮把这段抽成纯函数 `extract_content(delta)`（内部 `_get` 兼容 delta 是 dict 还是 pydantic 对象两种形态），既做对又可脱离网络直接单测四种 delta 形态。

### `/v1/messages` 直连（issue #10）
- `--llm-api anthropic` / `BenchmarkConfig.llm_api="anthropic"`；`__post_init__` 补齐 `api_base` 与 `api_key_env`，因此复用 HTTP 直连的线程池与分发路径。
- `http_client._PROTOCOLS` 描述两种协议的差异（URL、请求头、分帧、事件读取）；解析函数在 `llmperf/anthropic_protocol.py`。本模块不得引入 Ray（`test_benchmark_anthropic.py` 有子进程断言）。
- summary 的 `llm_api`：`anthropic` / `openai` / `litellm`。

### `__main__.py` / `__init__.py`
```python
def parse_metadata(raw: str) -> Dict[str, str]      # "a=1,b=x=y" → {"a":"1","b":"x=y"}；split("=",1)，重复 key 后覆盖
def clean_filename(model: str, mean_input: int, mean_output: int) -> str  # 照搬 token_benchmark_ray.py 的两步正则清洗
def _build_parser() -> argparse.ArgumentParser      # 建 parser（B4 后抽出，便于拿到 parser 引用调 parser.error）
def main(argv: Optional[List[str]] = None) -> None
```
- CLI 参数与旧 Ray 版对齐（降低迁移成本）。`--additional-sampling-params` 用 `type=parse_json_dict`：非法 JSON（`json.loads` 抛 `ValueError`）与合法但非对象（list/int/str/bool，抛 `ArgumentTypeError`）都由 argparse 友好报错并以退出码 2 退出——后者是评审 finding #1 的收口，防止非 dict 值流到 `runner.body.update()` 抛 `TypeError` 崩掉整个压测池。运行时 `_single_request` 内另有一层兜底（`body.update` 已移进 `try`），保护绕过 CLI、直接构造 `BenchmarkConfig` 的库调用方。
- **`--metadata` 缺 `=` 时友好报错（B1 硬化）**：`parse_metadata` 现直接作为 `type=` 回调挂到 argparse 上（`type=parse_metadata, default={}`）；某项不含 `=` 时抛 `argparse.ArgumentTypeError("metadata item '...' must be key=value")`，由 argparse 打印 usage 并以退出码 2 退出，而不是过去那样静默产生怪异结果。
- **内建汇总字段优先于 `--metadata`（B3 硬化）**：拼装 `summary` 时，`model`/`num_concurrent_requests`/`timestamp`/`litellm_version` 等内建键**永不被 `--metadata` 覆盖**；用户 metadata 若与内建键撞名，跳过写入并向 `sys.stderr` 打印 `warning: metadata key '...' conflicts with a built-in field and was ignored`，非冲突键正常写入。
- **数值参数下限校验（B4 硬化）**：`parse_args` 后三道 `parser.error(...)` 卫语句——`--num-concurrent-requests < 1`、`--max-num-completed-requests < 1`、`--timeout <= 0` 任一命中即以退出码 2 退出。此前 0 或负值会导致空队列/无 worker，跑出一份全 `None` 统计的空报告而不报错。
- `__init__.py` 导出 `run_benchmark`/`summarize`/`BenchmarkConfig`，可作为库直接 `from llmperf.benchmark import ...` 使用而不经过 CLI。

## 关键依赖与配置

**零新增依赖**：只用 `litellm`（已是仓库现有依赖，提供 `acompletion`/`token_counter`）+ Python 标准库（`asyncio`/`statistics`/`math`/`pathlib`/`random`）。明确**不**在本模块内 import：`ray`、`threading`、`transformers`、`pandas`、`boto3`。

Python 版本约束（继承自仓库根 `pyproject.toml`）：`>=3.8, <3.11`，因此类型注解**必须**使用 `typing.List/Dict/Tuple/Optional`，**禁止**使用 3.10+ 语法（`list[str]`、`X | None`）——全部四个文件均已遵守。

## 数据模型

```
sample_prompt(...) -> (prompt_text: str, num_input_tokens: int)

单请求 raw dict（_single_request 产出，derive_request_metrics 的入参）：
  {ttft_s, end_to_end_latency_s, number_input_tokens, number_output_tokens,
   error_code, error_msg}
derive_request_metrics 输出：raw 浅拷贝 + {inter_token_latency_s, request_output_throughput_token_per_s, number_total_tokens}
summarize 输出：
  6 个 quantile key 各自 {quantiles:{p25..p99}, mean, min, max, stddev}
  + num_requests_started / number_errors / error_rate / error_code_frequency(Dict[str,int])
  + mean_output_throughput_token_per_s / num_completed_requests / num_completed_requests_per_min
  + 仅开环（results 携带 scheduling_delay_s 时）：scheduling_delay_s 统计块 + achieved_requests_per_s

BenchmarkConfig: model, mean_input_tokens=550, stddev_input_tokens=150,
                 mean_output_tokens=150, stddev_output_tokens=80,
                 num_concurrent_requests=10, max_num_completed_requests=10,
                 timeout=90, additional_sampling_params={}, request_rate=None,
                 api_base=None, api_key_env=None, llm_api=None
run_benchmark(config) -> (results: List[Dict], wall_clock_s: float)
```

**与旧 Ray 路线的关键指标口径差异（已生效，非纸面设计）**：

- **Inter-Token Latency**：`(E2E_LAT - TTFT) / (NUM_VISIBLE_TOKENS - 1)`（不大于 1 时为 0），与 Ray 路线共用 `llmperf.token_accounting.inter_token_latency`。走本地估算时两条路线分词器不同，数值不可直接比较。
- **服务端用量（issue #8）**：两种后端默认带 `stream_options.include_usage`（`_build_body` 内 `with_include_usage`，`"stream_options": null` 关闭）。记录由 `record.py::build_record()` 统一装配，含 `number_visible_tokens` 与 `output_token_source`。litellm 路径只从 `response.chunks` 读用量（`token_accounting.usage_from_litellm_chunks()`，跳过首块占位）：下发的分块被删掉了 `usage`，末尾重组帧在服务端没给时是 litellm 的估算。
- **并发模型**：旧版"派发一批 N 个再一起等"（历史上因此产生过 #59 并发数塌陷 bug）；本模块钉死用 worker-pool，在途请求数稳定等于 N。

**错误分类（2026-07-15 硬化后）**：单请求 `error_code` 取值口径——异常路径取 `str(e.status_code)`（含合法的 `"0"`，仅 `None` 时落 `"unknown"`，A4）；成功返回但零 token 的空流落 `"empty_response"`（A3，语义变更：此前计为成功）。这两类都会被 `summarize` 计入 `number_errors` / `error_code_frequency`。

没收到结束标记的流另记 `"truncated_stream"`，同样计入错误。

HTTP 直连的 OpenAI 流内 `{"error": ...}` 帧记为失败：`error_code` 取帧里的 `code`（null 记 `"-1"`），不论此前是否已收到内容。

## 测试与质量

| 测试文件 | 用例数 | 覆盖点 |
|---|---|---|
| `tests/test_benchmark_prompts.py` | 5 | 高斯重采样必为正数、`sample_output_len` 恒正、`sample_prompt` 口径自洽、小均值场景下的收敛性（含 `stddev=0` 边界，曾在实现时触发死循环 bug）、**`mean<=0` 快速失败抛 `ValueError`（M2，参数化 ×3）** |
| `tests/test_benchmark_metrics.py` | 16 | 换算正确性、`_safe_div`/`_safe_stdev`/`_safe_quantiles` 全部除零与 n<2 边界、`summarize` 成功/失败分流、全失败场景、`wall_clock_s==0`、`error_code` 类型归一为 `str`、**空流计为 `empty_response` 错误（A3）**、**开环 `scheduling_delay_s` 统计块与 `achieved_requests_per_s`（含错误请求计入）+ 闭环无新键（开环 M1-M2）** |
| `tests/test_benchmark_runner.py` | 31 | TTFT/文本采集、**`extract_content` 四种 delta 形态（A1）**、`reasoning_content` 计入、错误从异常真实提取、**异常绝不逃逸（A2）**、**`status_code==0` 保留（A4）**、有界队列软上限、**worker-pool 并发稳定性**（峰值==N 且持续保持==N，不塌陷）、**单请求超时=剩余预算且随耗时收缩（B2）**、**库直调非 dict 采样参数转失败记录不逃逸（评审 finding #1）**、**开环 R1-R7**（泊松时刻表/horizon 与 count 截断、发射链路记调度延迟、信号量封顶在途、预算尽不发射、剩余预算保持、闭环无 `SCHED_DELAY` 键、非正速率抛 `ValueError`）、**HTTP 直连 T3/T8/T9/T10**（`_build_body` 两路径同形、`api_base` 设置时不触碰 `acompletion` 且转发给 `http_client`、闭环+开环各一次端到端假 HTTP 后端、专属线程池峰值并发==N 不被全局 executor 封顶） |
| `tests/test_benchmark_cli.py` | 12 | `--metadata` 解析（`split("=",1)`、重复 key 覆盖）、**缺 `=` 抛 `ArgumentTypeError`（B1）**、文件名清洗、非法 JSON 报错退出、**内建键不被 metadata 覆盖并告警（B3）**、**非正数值参数以退出码 2 拒绝（B4+M2+开环 C1，参数化 ×9）**、**`--additional-sampling-params` 合法 JSON 但非对象以退出码 2 拒绝（参数化 ×4，评审 finding #1）**、**`--request-rate` 接线与回显 + 默认闭环零侵入（开环 C2-C3）**、**`--api-base`/`--api-key-env` 接线与 `backend`/`api_base` 回显 + 默认 litellm 零侵入（HTTP 直连 T11）** |
| `tests/test_benchmark_http_client.py` | 10 | SSE 分帧（`parse_sse_line`）、delta 提取（`extract_delta_text`，含空 `choices` 安全返回 None，H3 同款）、`single_request_sync` 全路径（happy path / 非 200 状态码+响应体 / 网络异常不逃逸 / 空流判 `empty_response` / 缺失 `api_key_env` 环境变量时告警且不带鉴权头继续） |

全部 74 个测试函数（pytest 展开 87 例）无需网络（`prompts`/`metrics` 是纯函数；`runner`/`cli` 用 `monkeypatch` 注入假的 `acompletion`/`token_counter`）。运行：
```bash
python -m pytest tests/test_benchmark_prompts.py tests/test_benchmark_metrics.py tests/test_benchmark_runner.py tests/test_benchmark_cli.py -v
```
异步测试用 `asyncio.run()` 在普通同步 `def test_...()` 函数内驱动，**不引入 `pytest-asyncio`**（仓库未装，零新增依赖）。

## 常见问题 (FAQ)

- **Q: 为什么并发模型明确禁止用 `asyncio.gather` 一次性批处理 N 个请求？**
  A: 旧 Ray 路线历史上真实踩过这个坑（git log `#59`）——"凑够一批再等全部完成"的语义下，只要批里有一个慢请求，在途请求数就会从 N 塌陷到 1、拖慢总吞吐。worker-pool 模型让 N 个常驻协程各自从共享队列取任务，任一完成立刻取下一个，在途数稳定等于 N。
- **Q: `metrics.py` 里 ITL 的公式和 `ray_clients/` 目录里客户端算出来的 ITL 是同一个东西吗？**
  A: 不是，字段名相同（都叫 `inter_token_latency_s`）但计算口径不同，两者数值**不可以**跨路线直接比较。
- **Q: `sonnet.txt` 在 `benchmark/` 目录下有一份副本，而不是复用 `../sonnet.txt`，会不会漂移？**
  A: 设计上刻意让本模块自包含，保证"零侵入、可独立演进"。代价是两份语料需要手动保持同步，没有自动化校验。
- **Q: `sample_prompt` 那个 `stddev==0` 的钳制是必要的吗，能不能删掉简化代码？**
  A: 不能删。删掉后 `mean` 小于 prompt 基底前缀 token 数、且 `stddev==0` 时会死循环（`random.gauss(mean, 0)` 确定性地返回同一个值，永远达不到阈值）。这是从原始 `utils.py` 移植时发现的既有 bug，测试 `test_sample_prompt_converges_with_small_mean` 专门守护这个边界。

## 相关文件清单

- `src/llmperf/benchmark/__init__.py`
- `src/llmperf/benchmark/prompts.py`
- `src/llmperf/benchmark/metrics.py`
- `src/llmperf/benchmark/runner.py`
- `src/llmperf/benchmark/__main__.py`
- `src/llmperf/benchmark/http_client.py`
- `src/llmperf/benchmark/sonnet.txt`
- `tests/test_benchmark_prompts.py`
- `tests/test_benchmark_metrics.py`
- `tests/test_benchmark_runner.py`
- `tests/test_benchmark_cli.py`
- `tests/test_benchmark_http_client.py`
- `docs/benchmark.md`（用户文档）
- `docs/superpowers/specs/2026-06-28-litellm-benchmark-integration-design.md`（设计规格）
- `docs/superpowers/plans/2026-06-28-litellm-benchmark-integration-plan.md`（实施计划，已全部完成）

## 变更记录 (Changelog)

- 2026-12-28（issue #10，直连原生 `/v1/messages`）：新增 `--llm-api anthropic`；协议解析抽到 `llmperf/anthropic_protocol.py`；summary 记录 `llm_api`。
- 2026-12-28（issue #8）：两种后端采用服务端用量，ITL 改按可见 Token 数，`empty_response` 附服务端输出 Token 数；新增 `record.py`。

- 2026-07-22（HTTP 直连模式）：新增 `--api-base`/`BenchmarkConfig.api_base`——绕开 litellm SDK，`http_client.py` 用 `requests` 直连 OpenAI 兼容 `/chat/completions` 流式端点、手工解析 SSE（含 H3 同款空 `choices` 守卫）。`requests`（同步）经专属 `ThreadPoolExecutor`（尺寸=`num_concurrent_requests`）桥接进 asyncio，不依赖/受限于全局默认 executor 的 32 容量上限。`runner.py` 抽出共享的 `_build_body` 供两条后端复用，`_single_request` 改为薄分发层，闭环/开环调度代码零改动（只多透传一个 `executor` 参数）。summary 新增 `backend`（始终写入）与 `api_base`（设置时写入）两键。不传 `--api-base` 时 litellm 路径行为与输出结构零变化。测试 57 → 74 个函数（pytest 87 例）。
- 2026-07-20（开环请求速率模式）：新增 `--request-rate` / `BenchmarkConfig.request_rate`——泊松到达（`_arrival_offsets` 纯函数时刻表 + `_dispatch_at` 发射协程）+ `Semaphore` 在途上限 + 每请求 `scheduling_delay_s` + summary 条件追加 `scheduling_delay_s` 统计块与 `achieved_requests_per_s`。闭环（默认）行为与输出结构零变化。同轮收口上一迭代遗留的 M2 半成品（`sample_random_positive_int` 的 `mean<=0` 快速失败 + CLI 层 mean/stddev 校验）。测试 43 → 57 个函数（pytest 70 例）。
- 2026-07-15（生产可用性硬化 A+B）：完成 8 项硬化 + 文档同步（SDD 子代理驱动）。**A 簇 运行期正确性**：A1 抽出防御式 `extract_content`（兼容 dict/pydantic delta）；A2 `_single_request` 全生命周期包 try，异常绝不逃逸出 worker 池；A3 空流改判为 `empty_response` 错误（语义变更）；A4 保留合法 `status_code==0` 不再误吞为 `"unknown"`。**B 簇 健壮性边界**：B1 `--metadata` 缺 `=` 走 argparse 友好报错（退出码 2）；B2 单请求 HTTP 超时改为剩余预算 `config.timeout − elapsed`（语义变更，含强断言守护测试）；B3 内建汇总键优先于 `--metadata`、撞名跳过并 stderr 告警；B4 `--num-concurrent-requests`/`--max-num-completed-requests`/`--timeout` 非正值以退出码 2 拒绝。测试 26 → 43 个函数（pytest 48 例）。仅两处语义变更（A3、B2）跨路线对比时需注意。
- 2026-07-15（最终全分支评审收口）：评审 verdict READY TO MERGE，唯一 Important finding #1——A2 的"异常绝不逃逸"还漏了 `body.update(additional_sampling_params)` 在 try 之外这一条 setup 路径（非对象采样参数会抛 `TypeError` 逃逸）。按"两者都做"修复：解析期 `parse_json_dict` 校验必须为 JSON 对象（退出码 2）+ 运行时把 `body.update` 移进 `try` 兜底库直调方。新增 2 个测试函数（cli 8、runner 17）。提交 `8bda166`。
- 2026-07-05：Task 3（`runner.py`）、Task 4（`__main__.py`/`__init__.py`）、Task 5（`docs/benchmark.md`）全部完成，26 个测试全绿，模块正式完工。记录 `prompts.py` 的 `stddev==0` 死循环 bug 修复。
- 2026-07-05（第二次扫描）：核实 `metrics.py` 与 `tests/test_benchmark_metrics.py` 已完成。
- 2026-07-05（首次扫描）：首次生成本模块文档，标注当时为半成品状态（仅 Task 1 完成）。
