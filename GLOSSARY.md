# llmperf

量化 LLM API 性能与正确性的压测工具所用的术语。

## Language

**输出 Token 数**：
一次请求中模型实际生成的 token 数量，包含推理内容。以服务端用量为准，缺失时用本地估算代替。
_Avoid_: 帧数、chunk 数

**可见 Token 数**：
输出 Token 数中实际出现在响应流里的部分。
_Avoid_: 有效 token

**逐字延迟（ITL）**：
首字到达之后，相邻两个可见 Token 之间的平均间隔。
_Avoid_: 逐 token 生成耗时

**服务端用量**：
API 服务端在响应中报告的 token 数量。
_Avoid_: 真实 token、计费 token

**本地估算**：
压测端用分词器对收到的文本重新计数得到的 token 数量。
_Avoid_: 实际 token

**截断流**：
没有收到结束标记、也没有其他错误就结束了的响应流，按失败请求计。
_Avoid_: 空响应（指完整结束但没有可见文本）
