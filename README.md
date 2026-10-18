# 本地 MLX 推理实验室

这个项目使用 Apple MLX 在 Apple Silicon Mac 上运行本地模型。

**先看 [MODELS.md](MODELS.md)**：新模型用 `qwen38`，原模型用 `qwen35`。
在远端 `/Users/cowtony/code/ml-infra-lab` 中运行 `./model.sh list` 查看缓存，
运行 `./model.sh test qwen38` 做一次短测。新入口只读已有权重，不自动下载。

下面保留原有 `Qwen3.5-122B-A10B-4bit` 的安装与 API 使用说明；
旧脚本仍默认使用原模型。

## 目录结构

```text
~/code/ml-infra-lab/
├── README.md
├── chat-qwen.sh
└── models/
    └── huggingface/
```

- `chat-qwen.sh`：启动命令行聊天。
- `models/huggingface`：模型权重和 Hugging Face 缓存。
- MLX、Python 和 uv 安装在 `~/.local`。

## 1. 安装 uv

当前系统已安装 Xcode 27.0，并已接受许可协议；系统自带 Python 3.9.6 和 Apple Clang 21.0.0 均可正常使用。为了避免修改系统 Python，并为 MLX 使用独立、可复现的 Python 3.12 环境，这里仍使用 uv：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv python install 3.12
```

检查安装：

```bash
~/.local/bin/uv --version
~/.local/bin/uv python list --only-installed
```

## 2. 安装 MLX 推理工具

`mlx-vlm` 用于在 Apple Silicon 上运行支持文本和图片输入的 MLX 模型：

```bash
~/.local/bin/uv tool install --python 3.12 mlx-vlm
```

检查安装：

```bash
~/.local/bin/uv tool list
```

安装后提供以下命令：

```text
mlx_vlm.generate  单次生成
mlx_vlm.chat      命令行聊天
mlx_vlm.server    本地 API 服务
```

## 3. 指定可见的模型目录

Hugging Face 默认将模型放在隐藏目录 `~/.cache/huggingface`。这里通过 `HF_HOME` 将模型放到 workspace：

```bash
export HF_HOME="$HOME/ml-infra-lab/models/huggingface"
```

只对当前 Terminal 生效。每次运行模型前都需要设置，或者使用项目中的启动脚本。

## 4. 下载模型并执行首次推理

下面一条命令会自动下载模型；下载完成后加载模型并生成回答：

```bash
export HF_HOME="$HOME/ml-infra-lab/models/huggingface"

~/.local/bin/mlx_vlm.generate \
  --model mlx-community/Qwen3.5-122B-A10B-4bit \
  --max-tokens 128 \
  --temperature 0.0 \
  --prompt "请用三句话解释什么是 ML Infra，并说明本地部署大模型的价值。"
```

参数说明：

- `--model`：Hugging Face 模型仓库名称。
- `--max-tokens`：最多生成多少个新 Token。
- `--temperature 0.0`：降低随机性，使输出更稳定。
- `--prompt`：发送给模型的问题。

第一次运行会下载约 70–80GB 文件。再次运行时会直接复用本地缓存，不会重复下载。

如果下载被中断，重新运行同一条命令即可断点续传。

## 5. 启动命令行聊天

直接运行：

```bash
cd ~/code/ml-infra-lab
./chat-qwen.sh
```

脚本实际执行的是：

```bash
export HF_HOME="$HOME/ml-infra-lab/models/huggingface"

~/.local/bin/mlx_vlm.chat \
  --model mlx-community/Qwen3.5-122B-A10B-4bit
```

按 `Ctrl+C` 退出聊天并释放模型占用的内存。

## 6. 查看下载和资源占用

查看模型目录大小：

```bash
du -sh ~/code/ml-infra-lab/models/huggingface
```

每 5 秒刷新一次：

```bash
while true; do
  clear
  date
  du -sh ~/code/ml-infra-lab/models/huggingface
  sleep 5
done
```

检查模型进程：

```bash
pgrep -fal mlx_vlm
```

查看模型进程的 CPU 和内存：

```bash
ps -axo pid,%cpu,%mem,rss,etime,command | grep '[m]lx_vlm'
```

查看系统内存压力：

```bash
memory_pressure
```

也可以使用 macOS 活动监视器观察 `python3.12`、内存压力、Swap 和 GPU 历史记录。

## 核心原理

下载命令看起来很简单，是因为 `mlx-vlm` 会自动完成以下工作：

1. 根据模型名称连接 Hugging Face。
2. 下载配置、Tokenizer 和分片权重。
3. 将文件缓存在 `HF_HOME`。
4. 使用 MLX 将量化权重加载到统一内存。
5. 在 Apple GPU 上执行推理。

当前运行的只是本地模型推理程序，不是 Agent。要让模型自动读写文件或执行命令，还需要在模型外部接入 Agent 框架和工具权限。

## 7. 启动局域网 API 服务

API 服务会将模型常驻在统一内存中，避免每次请求都重新加载约 65GB 权重。

```bash
cd ~/code/ml-infra-lab
./start-server.sh
```

启动脚本通过环境变量与具体模型解耦：

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `LLM_MODEL` | `mlx-community/Qwen3.5-122B-A10B-4bit` | MLX 模型目录或 Hugging Face 仓库名 |
| `LLM_HOST` | `0.0.0.0` | 服务监听地址 |
| `LLM_PORT` | `8080` | 服务端口 |
| `LLM_MAX_NUM_SEQS` | `2` | 最大并发解码序列数 |
| `HF_HOME` | `~/code/ml-infra-lab/models/huggingface` | 模型缓存位置 |
| `LLM_API_BASE` | `http://127.0.0.1:8080` | 客户端调用地址 |

例如切换成另一个兼容 MLX 的模型：

```bash
LLM_MODEL="mlx-community/其他模型" ./start-server.sh
```

服务端和客户端应使用相同的 `LLM_MODEL`。修改模型后需要重启服务；Spring Boot 只依赖 OpenAI 兼容接口，不需要修改业务调用协议。

服务地址：

```text
本机：http://127.0.0.1:8080
局域网：http://Mus-MacBook-Pro.local:8080
备用局域网地址：http://192.168.86.200:8080
```

局域网 IP 可能由路由器重新分配，因此客户端优先使用 `Mus-MacBook-Pro.local`，或者在路由器中为 MacBook Pro 设置 DHCP 地址保留。

服务使用 OpenAI 兼容接口：

```text
POST /v1/chat/completions
GET  /health
GET  /v1/metrics
```

API Key 位于 `config/api-key`，文件权限为 `600`，并已被 `.gitignore` 排除。不要将其提交到 Git 或写进业务代码。

本机测试文本请求：

```bash
./call-api.sh "只回答：API 正常"
```

图片识别脚本现在也调用常驻 API，不会重复加载模型：

```bash
./analyze-image.sh ~/Desktop/test.png "识别图片中的文字并总结内容。"
```

按 `Ctrl+C` 停止 API 服务并释放模型内存。

### 从 Mac mini 测试

安全地把 `config/api-key` 中的值复制到 Mac mini 的环境变量，然后执行：

```bash
export LLM_API_KEY="复制得到的 API Key"

curl --fail-with-body \
  http://Mus-MacBook-Pro.local:8080/v1/chat/completions \
  -H "Authorization: Bearer $LLM_API_KEY" \
  -H "Content-Type: application/json" \
  --data '{
    "model": "mlx-community/Qwen3.5-122B-A10B-4bit",
    "messages": [
      {"role": "user", "content": "请用一句话说明服务是否正常。"}
    ],
    "max_tokens": 128
  }'
```

### Spring Boot 调用示例

不要把密钥直接写入 `application.yml`，通过 Mac mini 的环境变量提供：

```bash
export LLM_API_BASE="http://Mus-MacBook-Pro.local:8080"
export LLM_API_KEY="复制得到的 API Key"
export LLM_MODEL="mlx-community/Qwen3.5-122B-A10B-4bit"
```

`application.yml`：

```yaml
llm:
  api-base: ${LLM_API_BASE}
  api-key: ${LLM_API_KEY}
  model: ${LLM_MODEL}
```

使用 Spring `RestClient` 调用 OpenAI 兼容接口：

```java
RestClient client = RestClient.builder()
    .baseUrl(llmApiBase)
    .defaultHeader("Authorization", "Bearer " + llmApiKey)
    .build();

Map<String, Object> request = Map.of(
    "model", llmModel,
    "messages", List.of(
        Map.of("role", "user", "content", "分析本月的记账数据并总结异常支出。")
    ),
    "max_tokens", 512
);

String response = client.post()
    .uri("/v1/chat/completions")
    .contentType(MediaType.APPLICATION_JSON)
    .body(request)
    .retrieve()
    .body(String.class);
```

当前 macOS 防火墙处于关闭状态。API 已通过 Bearer Token 保护，但服务运行时仍应只连接可信局域网，不要在公共 Wi-Fi 上启动，也不要在路由器上配置端口转发。

## 8. 本机最小 Agent

这个 Agent 与记账软件无关，只是与它共享同一个模型服务：

```text
本机 Agent ─── localhost:8080 ──┐
                                ├── Qwen MLX 服务
Mac mini 记账服务 ── 局域网 ────┘
```

确保 API 服务正在运行，然后启动交互式 Agent：

```bash
cd ~/code/ml-infra-lab
./run-agent.sh
```

也可以直接执行一次任务：

```bash
./run-agent.sh "创建 notes.txt，写入三条学习 ML Infra 的建议，然后读取并检查内容。"
```

Agent 代码位于 `agent/agent.py`，默认只能访问 `agent-workspace`。第一版提供以下工具：

- `list_files`：列出工作区文件。
- `read_file`：读取不超过 100KB 的 UTF-8 文本文件。
- `write_file`：在工作区内创建或覆盖文本文件。
- `run_safe_command`：只允许 `pwd`、`list` 和 `word_count` 三种预定义操作。

路径在执行前会解析并校验，`../` 和符号链接不能越出 `agent-workspace`。当前版本不支持删除文件、任意 Shell、访问用户主目录或访问网络凭据。

可通过环境变量切换模型服务或 Agent 工作区：

```bash
LLM_API_BASE="http://127.0.0.1:8080" \
LLM_MODEL="mlx-community/Qwen3.5-122B-A10B-4bit" \
AGENT_WORKSPACE="$HOME/ml-infra-lab/agent-workspace" \
./run-agent.sh
```
