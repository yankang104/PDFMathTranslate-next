# PDFMathTranslate-next (YK)

接收 YK Server 提交的翻译任务，调用用户选择的模型服务，再由 BabelDOC 排版并生成 PDF。此版检查长文本译文是否完整，改进服务切换时的任务取消和 Xinference 空响应处理。配置自定义服务时，请按服务商说明选择协议并填写模型名和 API 地址。

[下载 Zotero PDF2zh (YK)](https://github.com/yankang104/zotero-pdf2zh/releases/latest) · [安装与升级](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/zh/guide/installation.md) · [引擎发布包](https://github.com/yankang104/PDFMathTranslate-next/releases/tag/v2.10.2-yk.4) · [反馈问题](https://github.com/yankang104/zotero-pdf2zh/issues)

![YK 插件的模型配置页，使用示例数据渲染。请替换为自己的接口地址和模型名。](docs/images/yk-model.png)

*YK 插件的模型配置页，使用示例数据渲染。请替换为自己的接口地址和模型名。*

## 在 Zotero 中使用

从同一份 YK 正式发布下载 `zotero-pdf-2-zh.xpi` 和 `server.zip`。Windows x64 用户安装 uv 和 Python 3.12，完整解压服务包并启动 `server/Start-Server-Windows.cmd`。在 Zotero 中从文件安装 XPI，打开 PDF2zh 设置，填写终端显示的地址并检查连接。默认地址为 `http://127.0.0.1:8891`，端口被旧版占用时新版会另选端口。首次启动需要联网准备依赖，首次翻译还会下载模型和字体。

YK Server 4.2.6 已配套以下两个引擎，使用插件时无需单独安装。旧环境请保留在原目录，避免混用不同版本。在线翻译会将待译文本发给所选服务商。

| 组件 | 配套版本 | 负责的工作 |
| --- | --- | --- |
| [PDFMathTranslate-next](https://github.com/yankang104/PDFMathTranslate-next/releases/tag/v2.10.2-yk.4) | `2.10.2+yk.4` | 模型接口、翻译请求和完整性检查 |
| [BabelDOC](https://github.com/yankang104/BabelDOC/releases/tag/v0.8.2-yk.2) | `0.8.2+yk.2` | PDF 解析、字体、排版和输出 |

## 开发与验证

在 Windows x64 的独立 CPython 3.12 环境中，从解压后的 `server` 目录运行以下命令。其他平台需要 Rust、Cargo 和系统编译工具来构建配套 BabelDOC。

```powershell
python -m pip install --find-links wheels "BabelDOC==0.8.2+yk.2" "pdf2zh-next==2.10.2+yk.4" "PyMuPDF==1.28.2"
python -c "import babeldoc, pdf2zh_next; print(babeldoc.__version__, pdf2zh_next.__version__)"
```

[任务入口](pdf2zh_next/high_level.py) · [配置模型](pdf2zh_next/config/model.py) · [接口适配](pdf2zh_next/translator/translator_impl/openai.py) · [YK 插件与服务端开发说明](https://github.com/yankang104/zotero-pdf2zh/blob/main/docs/fork-development.md)

## 维护与来源

由 [yankang104](https://github.com/yankang104) 维护，基于 [PDFMathTranslate-next/PDFMathTranslate-next](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next)。感谢原作者和[上游贡献者](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next/graphs/contributors)。项目沿用 [GNU AGPLv3](LICENSE)。
