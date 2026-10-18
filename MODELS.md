# 选择模型与快速测试

推理在 **M5Max_local** 上运行。本机 `Documents/workspace/ml-infra-lab` 只有代码，
没有权重和 API Key；不要在本机运行旧聊天脚本，以免重新下载模型。

| 脚本别名 | 模型 | 权重大小 | 用途 |
|---|---|---|---|
| `qwen38` | `mlx-community/Qwen3.8-Flash-Next-4bit` | 111.5 GB / 103.9 GiB | 新模型，先短测 |
| `qwen35` | `mlx-community/Qwen3.5-122B-A10B-4bit` | 69.6 GB / 64.8 GiB | 原模型，作为对照 |

## 先做一次短测

开盖、接电，关闭其他大内存程序，不要同时加载这两个模型。
在远端终端执行：

```bash
cd /Users/cowtony/code/ml-infra-lab
./model.sh list
./model.sh test qwen38
```

`test` 只读本地缓存，检查分片文件头和大小；关闭 thinking，默认最多生成
64 个 token，prefill 分块为 128。输出包含模型回答、生成速度和 MLX 峰值内存。
这不是全面性能或质量评测，也不保证大模型一定能在 128 GB 内存上加载成功。

自定义问题，或使用同一问题对照原模型：

```bash
./model.sh test qwen38 "用三句话解释什么是 KV cache。"
./model.sh test qwen35 "用三句话解释什么是 KV cache。"
```

每次短测结束都会退出进程并释放模型内存。首次加载需要时间；若出现
Metal 内存错误，停止测试，不要并行重试。103.9 GiB 权重只剩很少运行余量，
缩短输出不能解决所有加载阶段的内存问题。

## 已完成的短测（2026-10-18）

M5Max_local，128 GB 内存，电池供电；MLX 0.32.2 / mlx-vlm 0.7.2。
Qwen3.8 两次独立启动均正常退出，thinking 关闭，prefill 分块为 128：

| 问题 | 输入 / 生成 token | 总耗时 | 生成速度 | MLX 峰值内存 |
|---|---|---|---|---|
| 2 + 2 | 28 / 10 | 89.7 秒 | 42.3 token/s | 112.6 GB |
| 两句话解释 KV cache | 30 / 57 | 43.6 秒 | 38.5 token/s | 112.6 GB |

总耗时包括加载；速度仅是这两个小样本的解码指标，不是稳定吞吐或质量评测。
首次加载期间观察到约 18.6 GiB swap，说明内存余量紧张。
短测通过不代表长上下文、多并发或常驻服务已经验证。
日志保留在远端 `models/runs/qwen38-smoke.aWrq1M/test.log` 和
`models/runs/qwen38-kvcache.1Sqfam/test.log`，不包含于 Git。

## 聊天或启动 API

短测成功后，再任选一种：

```bash
./model.sh chat qwen38
./model.sh serve qwen38
```

聊天用 `/exit` 退出；API 服务用 `Ctrl+C` 停止。
API 默认仅监听 `127.0.0.1:8080`，并发解码为 1，读取远端已有的
`config/api-key`。在远端另一个终端测试服务：

```bash
cd /Users/cowtony/code/ml-infra-lab
./model.sh call qwen38 "只回答：API 正常"
```

需要局域网访问时，显式使用 `LLM_HOST=0.0.0.0 ./model.sh serve qwen38`。
API 中的 `model` 字段使用 `./model.sh path qwen38` 输出的本地 snapshot 路径，
不要混用旧模型名；`model.sh call` 会自动设置正确路径。

## 缓存和注意事项

远端缓存：`/Users/cowtony/code/ml-infra-lab/models/huggingface/hub/`。
脚本固定使用已下载的 revision，不联网更新或自动下载；缺文件就报错退出。
可用 `HF_HOME` 指向已有缓存、用 `LLM_MAX_TOKENS` 调整输出上限。
`models/`、API Key 和 `agent-workspace/` 仍被 Git 忽略，不同步权重。

脚本使用 `caffeinate -i` 防空闲睡眠，**不能保证合盖不睡眠**。
旧入口 `chat-qwen.sh`、`start-server.sh` 仍默认使用 Qwen3.5，不会自动切换到新模型。
