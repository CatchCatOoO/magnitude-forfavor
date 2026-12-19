# magnitude-forfavor · R45

**优先提高生成吞吐。** 四轮热测加权 220.91 tok/s。最快的热轮 3 达到 242.09 tok/s，其中第 2、3、5 路触发输出上限，末句未完。五路都交付完整的最快一轮为热轮 2，合计 231.14 tok/s。

[两个版本的选择](https://github.com/CatchCatOoO/magnitude-forfavor/tree/main) · [源码差异](https://github.com/CatchCatOoO/magnitude-forfavor/compare/R40...R45) · [实测参数](reproduce/profile.json) · [逐秒明细](results/seconds.csv) · [逐路明细](results/lanes.csv)

## 一、在已有实验部署上启动

适用于已安装本分支的 Linux 机器。以下路径相对部署用户的家目录。先查看 GPU 状态，两版共用同一对卡，**一次只启动一个版本**。请使用原部署用户，保留现有 GPU 租约、SSD 只读镜像、内存限制和隔离脚本。

```bash
cd "$HOME/magnitude-qwen38-0.3.36/batch-r45" || exit 1
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
cat gpu-plan.json
./start.sh
```

原机计划选物理 GPU 2、3。若指定卡已被占用，请等待，不要抢占。启动脚本会检查内存、选择设备、等待共享草稿绑定、执行一次预热。原实验的定时停机来自额外的测试控制程序，手工启动后需要手工停止。

**核对启动结果**

```bash
cat selected.json
cat run/model-id
./tools/wait-mtp --check
curl --fail --silent --show-error http://127.0.0.1:18245/inference/v1/models
tail -n 15 logs/warmup.log
grep -E 'model ready|active_devices=2|mesh-stage-dual|lanes=5' home/logs/inference.log | tail -n 12
```

确认模型为 `local:` 开头的实际 ID，上下文为 131072，草稿显示 `Bound / Present`、服务选择 `Mtp`，有两张活动卡。只有并发压测时才会有 `lanes=5`。接口就绪后专家仍可能继续载入主机缓存，冷机第一次用户请求可能很慢。

**停止当前分支**

```bash
cd "$HOME/magnitude-qwen38-0.3.36/batch-r45" || exit 1
./stop.sh
ss -H -ltn 'sport = :18245'
```

## 二、复现实测配置

| 项目 | R45 的取值 |
| --- | --- |
| 实验基础 | Magnitude CLI 0.3.36，Linux x86_64，Rust 1.91.1，release |
| 目标权重 | Qwen3.8 Flash Next GSQ RCO IQ3_S，两份 GGUF 分片 |
| 共享草稿 | `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` |
| 硬件 | 两张 RTX 4090 24 GB，原机物理卡 2 和 3，原机 CPU 亲和性 0–27 |
| 主机内存 | 引擎 60,000,000,000 B，cgroup 硬上限 63,959,998,464 B，限制交换 |
| 并发与上下文 | 5 个同时请求，每路 131,072 token 容量 |
| 生成参数 | 温度 0，每请求思考预算 512，最大输出 4,096 token，SSE 流式 |
| 调度 | 双卡分层、跨请求合批、16 行验证、GPU 采样、MTP 动态深度、专家驻留、前缀缓存 |
| 驻留索引 | 进程启动前设置 MAGNITUDE_MESH_INDEXED_RESIDENCY=1，仅首次读取，默认关闭 |

[profile.json](reproduce/profile.json) 中的 `env` 逐项取自该版本实测启动脚本。环境变量在进程启动前设置。`MAGNITUDE_MESH_LOCAL_ASSESS` 取实际本机模型 ID。GPU UUID 和目录由启动程序动态填写。记录的变量包含兼容开关，不能据此认定每个条件分支每轮都执行。

### 请求参数和 DSH

本机 OpenAI 兼容 base URL 为 `http://127.0.0.1:18245/inference/v1`。填入 `models` 返回的实际模型 ID。现有实验部署可在部署目录执行下例。省略不相关的历史文本与工具，只测试普通文档流式请求。

```bash
export MODEL_ID="$(cat run/model-id)"
python3 - <<'PY' | curl --fail --silent --show-error --no-buffer \
  -H 'Content-Type: application/json' --data-binary @- \
  http://127.0.0.1:18245/inference/v1/chat/completions
import json, os
print(json.dumps(dict(model=os.environ["MODEL_ID"], temperature=0,
    messages=[{"role":"user","content":"Summarize three practical ways to organize library records."}],
    stream=True, stream_options={"include_usage":True},
    thinking_budget_tokens=512, max_tokens=4096)))
PY
```

五路指同时发出五个独立请求。思考预算和输出上限是请求字段，启动引擎不会替客户端写入。原机历史测试的首次预热单独使用 `reasoning_effort=none` 与 128 token，性能测试恢复上述参数。实测 Windows DSH 通过受限文档网关转发，网关会写入这组字段。此仓库没有随服务开启局域网监听。另一台电脑可用经授权的 SSH 本地转发，使用自己的独立 DSH 配置，并确认客户端保留这些请求字段。

```bash
# 在客户端替换 SSH 别名，保持终端开启
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18245:127.0.0.1:18245 your-ssh-alias
```

## 三、在新环境从源码编译和启动

仓库包含推理工作区。完整 CLI、ICN 配套运行库、模型和原机独有的部署目录均需另备。原机请使用第一节。以下移植示例只做了静态检查和离线预检验证，没有在另一台机器上做推理验收。

### 编译

```bash
git clone --single-branch --branch R45 https://github.com/CatchCatOoO/magnitude-forfavor.git magnitude-R45
cd magnitude-R45
sha256sum -c --quiet reproduce/sources.sha256
cd inference
cargo build --release --locked -p magnitude-service-server --bin magnitude-inference
./target/release/magnitude-inference version --json
cd ..
```

如果已完整缓存依赖，可加 `--offline`。使用与驱动匹配的 NVIDIA 运行环境。源码来自 [上游 0.3.36 对应提交](https://github.com/magnitudedev/magnitude/tree/1c317ad45851a8d34c29012d4fc6db3f77b59b33)。仓库以 Linux 推理服务为范围，上游前端、Bun 打包和发布工作流不在此处。

### 准备独立运行目录

使用同版本官方 Linux CLI 和完整 ICN 目录。以下例子为新建副本准备引擎，目标目录已存在时会退出，不改动原安装。先替换路径。目录和权重文件清单见 [实测配置](reproduce/profile.json)。

```bash
export CLI="/path/to/cli/0.3.36/magnitude"
export ICN_BASE="/path/to/original/icn"
export WEIGHTS="/path/to/Qwen3.8-Flash-Next-IQ3_S"
export DRAFT="/path/to/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
export MODEL_ID="local:qwen3.8-flash-next-gsq-rco-iq3_s:3bec117000bd"
export RUNTIME="$HOME/magnitude-R45-private"
(
  set -eu
  umask 077
  test -d "$ICN_BASE/runtime" && test -d "$ICN_BASE/catalog" || exit 1
  mkdir "$RUNTIME"
  mkdir -p "$RUNTIME/icn/bin"
  cp -a "$ICN_BASE/runtime" "$ICN_BASE/catalog" "$RUNTIME/icn/"
  install -m 0755 inference/target/release/magnitude-inference "$RUNTIME/icn/bin/"
  python3 - <<'PY'
import json, os, pathlib, subprocess
p=pathlib.Path(os.environ['RUNTIME'])/'icn'
v=json.loads(subprocess.check_output([str(p/'bin/magnitude-inference'),'version','--json']))
with (p/'installation.json').open('x') as f:
    json.dump(dict(schemaVersion=1,nativeBuild=v['native_build']),f)
PY
)
```

本例模型 ID 是该组分片的实测 ID。若本地清单不同，改用自己的 `local:` ID。将分片放在低延迟 SSD，确认两张空闲卡位于合适的 NUMA 节点。原机的 CPU 编号不应照搬到不同拓扑。

### 启动与预热

在 Linux Bash 中运行。示例需要已委托内存控制器的 systemd 用户会话，使用 cgroup v2 保持内存硬限制。若内核或会话不支持，请使用管理员预先配置的受限运行环境。预检失败时不会启动引擎。原机使用 cgroup v1。此助手用设备 UUID 选择两张卡，不能替代共享主机上的 GPU 独占租约和设备隔离。

```bash
scope=(systemd-run --user --scope -p MemoryMax=63959998464 -p MemorySwapMax=0)
args=(python3 reproduce/serve.py --state "$RUNTIME/state" --icn "$RUNTIME/icn"
      --cli "$CLI" --weights "$WEIGHTS" --draft "$DRAFT"
      --model-id "$MODEL_ID" --gpus 2,3)
"${scope[@]}" "${args[@]}" --check
# 预检成功后前台运行，结束时在本终端按 Ctrl+C
"${scope[@]}" "${args[@]}"
```

预检与实际启动都核对二进制的 `native_build` 和安装清单。共享 MTP 草稿须使用上述文件名，大小为 2,786,568,256 字节，文件头为 `GGUF`。这些检查无法替代完整文件的哈希校验。`--state` 可以是新路径或当前用户的私有空目录，预检不写入部署配置。已有配置必须匹配本分支和本次参数。

本配置的 cgroup v1 或 v2 内存硬限制须在 60,939,030,528 至 63,959,998,464 字节之间，父组限额也要容纳下界。下界取自这套配置的历史实测峰值，包含文件缓存。其他任务若共享父组，仍需另查实际可用内存。

在仓库根目录的第二个终端核对模型 ID 和上下文。模型扫描和 MTP 绑定需要时间。确认 CLI 模型清单中的 drafter 为 `Bound / Present` 且 speculative method 为 `Mtp` 后再预热。若 ID 不符，先停止并改用正确 ID 和新状态目录。

```bash
python3 reproduce/check.py
# 将 CLI 改为与第一终端相同的路径
CLI="/path/to/cli/0.3.36/magnitude"
RUNTIME="$HOME/magnitude-R45-private"
MAGNITUDE_DEV_DATA_DIR="$RUNTIME/state" MAGNITUDE_DEV_PORT=18245 \
  MAGNITUDE_ICN_PATH="$RUNTIME/icn/installation.json" \
  "$CLI" models list --all --json
export MODEL_ID="local:qwen3.8-flash-next-gsq-rco-iq3_s:3bec117000bd"
python3 reproduce/check.py --model-id "$MODEL_ID" --warmup
```

仓库的 `--warmup` 关闭思考，最多生成 1,024 token，给 18 行步骤留足空间。首行应答为 `43 books`，后续须有 1 至 18 连续编号的非空步骤。流必须正常返回 `finish_reason=stop` 和 `[DONE]`。该检查仅核对算术、格式与流的完整性。日常五路请求仍按前述 512 token 思考预算运行。

在仓库根目录运行 `python3 -B -m unittest discover -s reproduce -p 'test*.py' -v` 即可离线复查预检与预热。回归测试模拟设备、内存控制器和流式回复，无需权重或显卡。实际性能由 DSH 单独验收。

## 四、本机 Windows DSH 实测

两张 4090、同一批五份文档、五路并发。首批单列，后四批热轮按共同输出时间加权。正文由客户端实际接收的文本重新分词，剔除思考 token。每路输入 124–126 token。账本题输入约 1,500–4,700 token。**未测五路各填满 131,072 token 的情况。**

| 批次 | 路 1 | 路 2 | 路 3 | 路 4 | 路 5 | 合计 tok/s | 最晚首字 s | 整批 s | 完整 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 首批 | 25.77 | 25.91 | 24.85 | 25.74 | 26.50 | **128.77** | 30.44 | 143.85 | 5/5 |
| 热轮 1 | 38.74 | 42.73 | 39.81 | 41.25 | 42.12 | **204.65** | 19.53 | 101.17 | 5/5 |
| 热轮 2 | 46.26 | 46.49 | 44.58 | 46.22 | 47.57 | **231.14** | 20.73 | 85.68 | 5/5 |
| 热轮 3 | 46.99 | 48.50 | 47.88 | 49.95 | 48.77 | **242.09** | 19.28 | 94.66 | 2/5 |
| 热轮 4 | 42.61 | 44.15 | 40.59 | 40.75 | 43.88 | **211.98** | 19.02 | 94.89 | 5/5 |
| 热轮加权 | 43.33 | 45.24 | 42.87 | 44.15 | 45.31 | **220.91** | 20.73 | 376.40 合计 | 17/20 |

四个热轮的整批吞吐为 **157.27 tok/s**。最长正文事件间隔为 0.313 秒。每路 5 秒窗口的最差均速为 32.20 tok/s。

| 核对项 | 实测值 |
| --- | ---: |
| 合计至少 200 tok/s 的完整秒 | 177/211 |
| 五路分别至少 40 tok/s 的完整秒 | 84/211 |
| 五路各自均速达到 40 的 20 秒窗口 | 102/135 |
| 启动到就绪 | 299 s |
| 就绪后首题首字 / 热机同题首字 | 152.21 / 2.92 s |
| 主机内存峰值（含缓存） | 60.939 GB |
| OOM 终止 | 0 |
| 五路短题 / 四路多轮账本答对 | 5/5 · 32/32 |

四路账本最晚可见首字，单位为秒。

| 账本行数 | 首次 | 追问 | 修改数字 | 修改后重发 |
| --- | ---: | ---: | ---: | ---: |
| 128 | 45.98 | 14.59 | 43.75 | 13.12 |
| 32 | 17.80 | 11.44 | 18.98 | 8.69 |

### 计量口径与限制

- 共同输出取最晚一路开始正文至第一路结束正文的交集。整批从最早启动客户端到最后一路完成。首字从各路自己的客户端启动算到可见正文出现。
- 每个完整秒与共同输出起点对齐。20 秒窗口每秒移动一次，不跨批。相邻窗口重叠，不能视为独立测试。
- 长文完整交付要求正常结束、至少 40 条编号连续、结尾有标点。该规则衡量格式和完整性，不能评分长文事实准确度。短题、账本按标准答案核对。
- 每版一次独立启动。缓存、系统负载与生成长度都可能影响差异。每路长期保持 40 tok/s 和合计持续 300 tok/s 均未证实。
- 只看双方五份长文均完整的三个配对热轮，R40 与 R45 的共同均速分别为 209.97 与 215.26 tok/s，整批累计时间分别为 281.50 与 281.74 秒。

## 来源与改动

遵循 [Apache License 2.0](LICENSE)，保留上游源码中的第三方声明。此分支是针对双卡推理修改的独立版本。相对上游的改动文件及其 SHA256 见 [清单](reproduce/sources.sha256)。实验构建的二进制 SHA256 为 `7410053be2ecc4d38319388086dfddfee84f3b02831bb0c65614abdb7a957e98`，不同构建路径或工具链可能生成不同摘要。
