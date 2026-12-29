# PDFMathTranslate-next (YK)

YK 翻译链路的**任务调度与模型调用引擎**。接收 YK Server 或 CLI 提交的翻译任务与参数配置，统一对接各类大模型及翻译服务，管理协议适配、速率限制、缓存、多服务商切换与子进程生命周期，并驱动 [BabelDOC (YK)](https://github.com/yankang104/BabelDOC) 完成 PDF 解析与排版。

**2.10.2+yk.21**　[引擎发布包](https://github.com/yankang104/PDFMathTranslate-next/releases/tag/v2.10.2-yk.21) · [下载 Zotero PDF2zh (YK)](https://github.com/yankang104/zotero-pdf2zh/releases/latest) · [安装与升级](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/zh/guide/installation.md) · [常见服务排查](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/zh/guide/faq/translation-service.md) · [反馈问题](https://github.com/yankang104/zotero-pdf2zh/issues)

![YK 插件的模型配置页，使用示例数据渲染。请替换为自己的接口地址和模型名。](docs/images/yk-model.png)

*YK 插件的模型配置页示例，实际使用时请填入自己的接口地址、模型名与密钥。*

---

## 本仓负责哪些能力

### 1. 多服务商与三种原生 API 协议适配
- 支持 20+ 主流模型与翻译服务（OpenAI、OpenAI 兼容接口、DeepSeek、阿里云百炼、SiliconFlow、Gemini、智谱、ModelScope、Azure OpenAI、Ollama、XInference、DeepL、Groq、Grok、Qwen-MT 等）。
- 在 [OpenAITranslator](pdf2zh_next/translator/translator_impl/openai.py) 中统一支持三种原生协议：
  - **OpenAI Chat Completions**
  - **OpenAI Responses**（`/responses`，支持 `reasoning.effort` 与 `text.format`）
  - **Anthropic Messages**（`/messages`，支持自适应思考与 `output_config.effort`）
- 统一 4 次请求重试预算，自动识别截断或拒答状态（`length`、`incomplete`、`refusal`、`max_tokens`），剥离思考过程标签，并拒绝空回复进入译文。
- 支持 DeepSeek 思考模式（`deepseek_thinking_mode`）与推理强度（`deepseek_reasoning_effort`）控制。

### 2. 限流、429 处理与缓存隔离
- 在 [qps_rate_limiter.py](pdf2zh_next/translator/rate_limiter/qps_rate_limiter.py) 中同时支持 **QPS** 与按服务配置的**滚动 60 秒 RPM** 限流。
- 收到 HTTP 429 时区分普通速率限制与余额/配额耗尽（`ProviderLimit`）：普通限流按 `retry-after-ms` / `Retry-After` 触发共享冷却，明确欠费或超长限流窗口立即止损停止请求。
- SQLite 翻译缓存按模型、提示词、参数、**协议类型与端点指纹（SHA-256）**分桶存储（不把 URL 凭据写入缓存库），自动拒绝空白缓存条目。

### 3. 单文档多服务商自动切换（Failover）
- [failover.py](pdf2zh_next/translator/failover.py) 为单篇 PDF 维护有序候选服务池：主服务失败后按顺序切换备用服务，按 HTTP 401/403/429/502/503、配额耗尽、超时、网络异常和无效响应分类，并统计各服务请求数、失败数与 Token 消耗。
- 中断后恢复或切换前，对批量译文执行保守完整性前置校验：核对条目 ID 类型、`<f id="...">` 公式标记的归属/原值/嵌套作用域与出现次数，并拦截将只读数学上下文误抄到译文的结果。

### 4. 子进程隔离、预热待命与账号池运行期
- [high_level.py](pdf2zh_next/high_level.py) 通过独立子进程与通信管道运行翻译任务，实时回传进度事件与 Token 用量，并支持取消信号穿透到正在执行的翻译与切换流程。
- [prepared_worker.py](pdf2zh_next/prepared_worker.py) 支持在空闲时预热引擎依赖，配合 YK Server 待命进程缩短首篇启动耗时。
- [pool_runtime.py](pdf2zh_next/pool_runtime.py) 为 YK Server 本地账号池提供任务目录校验、正文批次头标记（`X-PDF2zh-Batch: 1`）、读取超时传递（`X-PDF2zh-Read-Timeout`）与多任务本地版面推理并发锁。

---

## 配套版本与在 Zotero 中使用

| 组件 | 配套版本 | 负责的工作 |
| --- | --- | --- |
| [PDFMathTranslate-next](https://github.com/yankang104/PDFMathTranslate-next/releases/tag/v2.10.2-yk.21) | `2.10.2+yk.21` | 任务配置、模型协议适配、限流、切换与缓存 |
| [BabelDOC](https://github.com/yankang104/BabelDOC/releases/tag/v0.8.2-yk.19) | `0.8.2+yk.19` | PDF 解析、公式/排版保护、字体子集与 PDF 生成 |

普通桌面用户无需单独安装本仓库，直接下载同一份 [Zotero PDF2zh (YK) 正式发布](https://github.com/yankang104/zotero-pdf2zh/releases/latest)中的 `zotero-pdf-2-zh.xpi` 与 `server.zip` 即可。YK Server 4.2.28 首次启动会按清单自动下载校验对应的 Python 环境、引擎、字体和版面模型。在线翻译会把待译文本发送到所选服务商。

---

## 开发、模块入口与测试

### 关键代码入口
- 任务入口与子进程封装：[pdf2zh_next/high_level.py](pdf2zh_next/high_level.py)
- 配置模型与服务定义：[pdf2zh_next/config/model.py](pdf2zh_next/config/model.py)、[pdf2zh_next/config/translate_engine_model.py](pdf2zh_next/config/translate_engine_model.py)
- 协议适配器与限流：[pdf2zh_next/translator/translator_impl/openai.py](pdf2zh_next/translator/translator_impl/openai.py)、[pdf2zh_next/translator/rate_limiter/qps_rate_limiter.py](pdf2zh_next/translator/rate_limiter/qps_rate_limiter.py)
- 多服务切换与缓存：[pdf2zh_next/translator/failover.py](pdf2zh_next/translator/failover.py)、[pdf2zh_next/translator/cache.py](pdf2zh_next/translator/cache.py)
- 待命与账号池运行期：[pdf2zh_next/prepared_worker.py](pdf2zh_next/prepared_worker.py)、[pdf2zh_next/pool_runtime.py](pdf2zh_next/pool_runtime.py)

### 安装配套依赖（Windows x64 / CPython 3.12）
在解压后的 `server` 目录中运行（非 Windows x64 平台需预先准备 Rust、Cargo 与系统编译工具以源码构建配套 BabelDOC）：

```powershell
$packages = @(python utils/engine_sources.py)
if ($LASTEXITCODE -ne 0) { throw "Cannot resolve the YK engine versions" }
python -m pip install -r requirements.txt @packages
python -c "import babeldoc, pdf2zh_next; print(babeldoc.__version__, pdf2zh_next.__version__)"
```

### 运行单元测试
在已安装配套依赖的 Python 3.12 环境中，于本仓库根目录执行：

```powershell
python -m pytest -q tests
python -m pytest -q test/test_cache.py
```

测试覆盖三协议请求构造与响应检查、Failover 切换与恢复标记校验、QPS/RPM 限流、DeepSeek 思考参数、账号池运行期、预热待命进程、配置与缓存行为。三仓联合开发与发布流程见 [YK 开发指南](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/fork-development.md)。

---

## 维护与来源

由 [yankang104](https://github.com/yankang104) 维护，基于 [PDFMathTranslate-next/PDFMathTranslate-next](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next)。感谢原作者和[上游贡献者](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next/graphs/contributors)。本项目沿用 [GNU AGPLv3](LICENSE)。
