# PDFMathTranslate-next (YK)

> **贡献者请先看[统一修复清单](HANDOFF.md)。** 三个仓库统一使用 `handoff/translation-20261226`。本分支仅用于修复与复测，下文的候选版本尚未发布。

接收 YK Server 提交的翻译任务，调用用户选择的模型服务。BabelDOC 在发送前保护识别出的公式、数值单位和引用。模型可读取行内数学标记中的原值及相关公式。中断后恢复翻译时，程序核对每个标记的所属条目、原值和出现次数。批量译文按段落编号配对。缺失或校验失败的段落单独补译一次，已通过的段落保留。配套的 BabelDOC 结合学科语境提示模型选择术语，尽量按完整句子翻译跨页或跨栏内容，再按原版面分配译文。正文请求遇到特定的 HTTP 400 错误时，引擎会[自动重发或逐段补译](https://github.com/yankang104/zotero-pdf2zh/blob/v4.2.19/docs/zh/guide/faq/translation-service.md)。配置自定义服务时，请按服务商说明选择协议并填写模型名和 API 地址。

[下载 Zotero PDF2zh (YK)](https://github.com/yankang104/zotero-pdf2zh/releases/latest) · [安装与升级](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/zh/guide/installation.md) · [引擎发布包](https://github.com/yankang104/PDFMathTranslate-next/releases/tag/v2.10.2-yk.18) · [反馈问题](https://github.com/yankang104/zotero-pdf2zh/issues)

![YK 插件的模型配置页，使用示例数据渲染。请替换为自己的接口地址和模型名。](docs/images/yk-model.png)

*YK 插件的模型配置页，使用示例数据渲染。请替换为自己的接口地址和模型名。*

## 在 Zotero 中使用

Windows x64 用户只需下载同一份 [YK 正式发布](https://github.com/yankang104/zotero-pdf2zh/releases/latest)中的两个文件。

1. 在 Zotero 的「工具 → 插件」中，点齿轮，选择「从文件安装插件」，打开 `zotero-pdf-2-zh.xpi`。
2. 完整解压 `server.zip`，双击 `server/Start-Server-Windows.cmd`，等待「翻译环境已就绪」。翻译期间保持窗口开启。
3. 在 Zotero 中右键原文 PDF，选择双语对照或单语翻译。译文会保存到同一条目下。

YK Server 4.2.24 首次启动会按依赖清单自动下载 Python、下列引擎及依赖、字体和版面模型，以后复用。在线翻译会将待译内容发给所选服务商。

| 组件 | 配套版本 | 负责的工作 |
| --- | --- | --- |
| [PDFMathTranslate-next](https://github.com/yankang104/PDFMathTranslate-next/releases/tag/v2.10.2-yk.18) | `2.10.2+yk.18` | 任务配置、模型接口和翻译请求 |
| [BabelDOC](https://github.com/yankang104/BabelDOC/releases/tag/v0.8.2-yk.16) | `0.8.2+yk.16` | PDF 解析、字体、排版和输出 |

## 开发与验证

在 Windows x64 的独立 CPython 3.12 环境中，从解压后的 `server` 目录运行以下命令。其他平台需要 Rust、Cargo 和系统编译工具来构建配套 BabelDOC。

```powershell
$packages = @(python utils/engine_sources.py)
if ($LASTEXITCODE -ne 0) { throw "Cannot resolve the YK engine versions" }
python -m pip install -r requirements.txt @packages
python -c "import babeldoc, pdf2zh_next; print(babeldoc.__version__, pdf2zh_next.__version__)"
```

[任务入口](pdf2zh_next/high_level.py) · [配置模型](pdf2zh_next/config/model.py) · [接口适配](pdf2zh_next/translator/translator_impl/openai.py) · [YK 插件与服务端开发说明](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/fork-development.md)

## 维护与来源

由 [yankang104](https://github.com/yankang104) 维护，基于 [PDFMathTranslate-next/PDFMathTranslate-next](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next)。感谢原作者和[上游贡献者](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next/graphs/contributors)。项目沿用 [GNU AGPLv3](LICENSE)。
