# magnitude-forfavor

基于 [Magnitude CLI 0.3.36](https://github.com/magnitudedev/magnitude/releases/tag/%40magnitudedev%2Fcli%400.3.36) 的 Qwen3.8 Flash Next 双 RTX 4090 推理实验。这里保留两个独立的源码版本。点击分支可查看对应的启动、配置、预热、验收和停服说明。

| 版本 | 选择依据 | 五路同时输出 | 整批正文 | 正常交付 |
| --- | --- | ---: | ---: | ---: |
| [R40](https://github.com/CatchCatOoO/magnitude-forfavor/tree/R40) | 日常长文优先，四轮均完整 | 211.32 tok/s | 152.82 tok/s | 20/20 |
| [R45](https://github.com/CatchCatOoO/magnitude-forfavor/tree/R45) | 吞吐优先，使用专家驻留索引 | 220.91 tok/s | 157.27 tok/s | 17/20 |

以上为 Windows DeepSeek Harness 连接 Linux 推理服务的合成文档实测。四轮热测按累计可见正文 token 和时间加权。整批从首个客户端启动到最后一路完成，包含思考等待，思考 token 不计入速度。R45 有 3 路在 4,096 token 输出上限处截断。两版均通过 32/32 个账本核对。每路配置容量 131,072，文档实测每路输入约 125 token，未做五路满窗验收。

## 取源码

```bash
git clone --branch R40 https://github.com/CatchCatOoO/magnitude-forfavor.git
cd magnitude-forfavor
# 查看另一版本时，请先保存本地改动
git switch R45
```

[查看 R40 到 R45 的文件差异](https://github.com/CatchCatOoO/magnitude-forfavor/compare/R40...R45)

`main` 为导航页。两个版本保留上游的 `inference/` 工作区、许可证和工具链文件。CLI、ICN 运行库、模型分片和共享 MTP 需要另行准备。仓库不提供在线服务、访问凭据或用户会话。
