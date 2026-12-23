# 本地 MLX 推理实验室

**下载 = 文件留在磁盘；加载 = 模型常驻内存；请求 = 通过 HTTP 使用已有模型。**
根目录脚本是操作入口，`scripts/` 是共用配置和校验；下载和加载在 M5Max 上执行。
本项目直接使用 `mlx_vlm.server` 提供兼容 OpenAI Chat Completions 的 API，不手写推理服务器。

## MLX 是什么

| 名字 | 角色 |
|---|---|
| **MLX** | Apple 开源的机器学习计算框架，负责在 Apple Silicon 的 CPU/GPU 上计算；不是模型。 |
| **mlx-vlm** | 基于 MLX 的社区推理工具包，负责运行语言和视觉语言模型。 |
| **mlx_vlm.server** | mlx-vlm 提供的现成服务命令：加载模型、保持常驻、接收 HTTP 请求。 |
| **Qwen** | 实际的模型和权重；由服务命令加载，用 MLX 执行计算。 |

## 根目录脚本

| 脚本 | 做什么 | 用法 |
|---|---|---|
| `download-model.sh` | 调用 `hf download`，只下载文件 | `./download-model.sh OWNER/MODEL` |
| `start-server.sh` | 加载一次，持续提供 HTTP API | `./start-server.sh qwen38` |
| `call-api.sh` | 发一次文本请求，不加载权重 | `./call-api.sh qwen38 "你好"` |
| `analyze-image.sh` | 发图片理解请求，不生成图片/视频 | `./analyze-image.sh qwen38 picture.png "图中是什么？"` |
| `run-agent.sh` | 调用模型和工作区文件工具，不另加载模型 | `./run-agent.sh qwen38 "列出工作区文件"` |
| `chat-qwen.sh` | 在终端聊天，不启动 HTTP 服务 | `./chat-qwen.sh qwen38` |
| `generate-video.sh` | 使用 Wan 5B 生成短视频，结束后释放模型 | `./generate-video.sh "An orange cat blinking in sunlight"` |
| `model.sh` | 查询缓存、路径和单次测试；兼容旧入口 | `./model.sh list` / `./model.sh test qwen38` |

文本和图片理解入口默认 `qwen38`，可传入 `qwen35` 或 `qwen38-27b`；视频入口固定使用 Wan 2.2 5B。
下载命令用仓库 ID，不用别名。
`qwen38` 是 Flash-Next 4-bit，`qwen35` 是 122B-A10B 4-bit。
`qwen38-27b` 是已下载的 Qwen3.8-27B 8-bit，权重约 29.5 GB，适合先测试服务调用。
`call-api.sh`、图片识别和 Agent 应选择与服务相同的模型。

## 调用结构

箭头从使用者指向依赖；实线是调用，虚线是读取配置或磁盘文件。省略返回值和日志。

### 脚本与 Qwen 服务

```mermaid
%%{init: {"theme": "neutral", "flowchart": {"curve": "basis", "nodeSpacing": 22, "rankSpacing": 36}}}%%
flowchart TB
    START(["start-server.sh"]) -. 准备 .-> RT["scripts/model-runtime.sh<br/>缓存校验 · 防重复加载"]
    CHAT(["chat-qwen.sh"]) -. 准备 .-> RT
    UTIL(["model.sh"]) --> RT
    CALL(["call-api.sh"]) --> HTTP
    IMAGE(["analyze-image.sh"]) --> HTTP["http-request.sh<br/>scripts/ · JSON + curl"]
    AGENT(["run-agent.sh"]) --> LOOP["agent/agent.py<br/>请求模型 → 执行工具<br/>→ 回传结果，继续请求"]

    RT -. source .-> CONFIG["model-config.sh<br/>scripts/ · 别名与固定版本"]
    RT --> CHECK["check-model.py<br/>只读文件头，不加载权重"]
    CALL -.-> CONFIG
    IMAGE -.-> CONFIG
    AGENT -.-> CONFIG
    subgraph PACKAGE["mlx-vlm · 现成工具"]
        API["<b>mlx_vlm.server</b><br/>HTTP 模型服务<br/>加载一次 · 常驻内存<br/>127.0.0.1:8080/v1"]
        CLI["mlx_vlm.chat / generate<br/>交互聊天 / 单次测试"]
    end
    START -->|exec 启动服务| API
    CHAT --> CLI
    UTIL -->|test| CLI
    HTTP -->|HTTP 请求| API
    LOOP -->|HTTP 请求| API
    LOOP -->|执行工具| TOOLS["列目录 / 读写文本<br/>字数统计"]
    TOOLS --> SPACE[("agent-workspace/<br/>Agent 所在机器的工作区")]
    API -->|加载一个模型| QWEN["选择一个 Qwen 模型<br/>3.8-27B 8-bit / Flash-Next 4-bit<br/>3.5-122B-A10B 4-bit"]
    CLI -->|加载一个模型| QWEN
    API -->|计算依赖| MLX["MLX · Apple 计算框架<br/>Apple Silicon · CPU/GPU"]
    CLI -->|计算依赖| MLX
    QWEN -. 权重 .-> CACHE[("models/huggingface/hub/<br/>磁盘缓存")]

    classDef entry fill:#eaf2fb,stroke:#668aac,color:#203b56;
    classDef code fill:#fff4dc,stroke:#b99554,color:#514021;
    classDef engine fill:#e8f5ee,stroke:#65967b,color:#214c35;
    classDef server fill:#d4eddf,stroke:#26764d,stroke-width:3px,color:#16432b,font-size:18px;
    classDef model fill:#fcece3,stroke:#bc8866,color:#563824;
    classDef data fill:#f1f3f5,stroke:#8e9ba8,color:#34414d;
    class START,CHAT,UTIL,CALL,IMAGE,AGENT entry;
    class RT,CONFIG,CHECK,HTTP,LOOP,TOOLS code;
    class CLI,MLX engine;
    class API server;
    class QWEN model;
    class SPACE,CACHE data;
```

**绿色粗边框的 `mlx_vlm.server` 才是真正的模型服务**，`start-server.sh` 只是启动它的脚本。
`call-api.sh` 和 Agent 只使用服务，不加载模型；Agent 的文件工具由 Python 执行，不是模型直接操作文件。

### 下载与视频生成

```mermaid
%%{init: {"theme": "neutral", "flowchart": {"curve": "basis", "nodeSpacing": 24, "rankSpacing": 34}}}%%
flowchart TB
    QUEUE["download-queue.sh<br/>scripts/ · 批量下载与重试"] --> DOWNLOAD(["download-model.sh"])
    DOWNLOAD --> HF["hf download<br/>Hugging Face CLI<br/>只保存，不运行模型"]
    HF -->|保存文件| CACHE[("models/huggingface/hub/<br/>权重 + Tokenizer")]
    CACHE --- STOCK["已下载，尚未接入启动入口<br/>Qwen3-Coder-Next 4-bit<br/>LTX-2.3 Q4 + Gemma"]

    VIDEO(["generate-video.sh"]) --> ENGINE["mlx_video<br/>models.wan_2.generate<br/>独立 Python 环境"]
    ENGINE -. 读取已有文件 .-> CACHE
    ENGINE -->|执行流水线| T5["UMT5-XXL 文本编码器<br/>提示词 → 文本条件<br/>编码后释放"]
    T5 -->|文本条件| WAN["Wan2.2 TI2V-5B<br/>MLX 8-bit · 扩散去噪"]
    WAN -->|latent| VAE["Wan2.2 VAE<br/>latent → 图像帧"]
    VAE --> MP4[("MP4 视频<br/>默认 models/outputs/")]

    classDef entry fill:#eaf2fb,stroke:#668aac,color:#203b56;
    classDef code fill:#fff4dc,stroke:#b99554,color:#514021;
    classDef engine fill:#e8f5ee,stroke:#65967b,color:#214c35;
    classDef model fill:#fcece3,stroke:#bc8866,color:#563824;
    classDef data fill:#f1f3f5,stroke:#8e9ba8,color:#34414d;
    class DOWNLOAD,VIDEO entry;
    class QUEUE code;
    class HF,ENGINE engine;
    class T5,WAN,VAE model;
    class CACHE,STOCK,MP4 data;
```

视频图下半部分表示生成时的数据流；“文件已下载”不等于“模型已加载”，视频生成也不经过 Qwen API。

## 接入自己的 App

业务后端直接调用 `POST /v1/chat/completions`；普通总结、分类、问答不需要 Agent。
把 HTTP 请求封装在业务后端的一个客户端里，用三项配置选择提供商：

```bash
LLM_API_BASE=http://127.0.0.1:8080/v1
LLM_MODEL=模型服务返回的模型名或本地snapshot路径
LLM_API_KEY=服务密钥
```

以后更换付费 LLM API，先改这三项并验证生成参数、工具调用和图片格式的兼容性。
业务代码不依赖 MLX 或本地权重；密钥只留在后端，不发给前端。
`localhost` 只指调用方所在的机器：App 在另一台机器或容器中时，需要网络地址或 SSH 隧道。
默认不开放公网端口。先打通一个简单请求，再考虑队列、限流和监控，不必先做网关。

### 局域网测试小模型

M5Max 上启动：`LLM_HOST=0.0.0.0 ./start-server.sh qwen38-27b`。
另一台机器访问 `http://Mus-MacBook-Pro.local:8080/v1`，所有请求都要带
`Authorization: Bearer $LLM_API_KEY`；密钥在 M5Max 的 `config/api-key`。
用 `GET /health` 的 `loaded_model` 查询当前模型 ID，不要从缓存列表中随意选择另一个模型。
另一台机器上可先通过 SSH 安全读取现有密钥（不在终端显示），再调用：

```bash
export LLM_API_KEY="$(ssh cowtony@192.168.86.158 'cat /Users/cowtony/code/ml-infra-lab/config/api-key')"
BASE=http://192.168.86.158:8080
MODEL=$(curl -fsS -H "Authorization: Bearer $LLM_API_KEY" "$BASE/health" |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["loaded_model"])')
curl --fail-with-body --max-time 120 "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer $LLM_API_KEY" -H "Content-Type: application/json" \
  --data "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}],\"max_tokens\":128}"
```

如果该机器尚无 SSH 权限，先自行设置 `LLM_API_KEY`，其余 HTTP 调用不依赖 SSH。
不要填写另一台机器自己的 localhost，也不要在路由器上开放此 API 端口。

## 最小流程

连接远端并进入仓库，公网时把 SSH 别名换成 `M5Max_public`：

```bash
ssh M5Max_local
cd /Users/cowtony/code/ml-infra-lab
```

1. **下载到磁盘**，已下载的不用重复下：

```bash
./download-model.sh mlx-community/Qwen3.8-Flash-Next-4bit
# 加 --revision COMMIT 可固定版本；不加则下载仓库 main。
```

2. **加载并常驻**，等待 `Application startup complete`：

```bash
./start-server.sh qwen38
```

3. 在远端另一个终端进入同一目录，**反复请求**：

```bash
./call-api.sh qwen38 "你好"
./call-api.sh qwen38 "解释一下 KV cache"
```

请求完成不卸载模型。前台服务用 `Ctrl+C` 停止；切换模型前先停旧服务。
终端聊天用 `/exit` 退出；`model.sh test` 生成一次后退出，不能替代常驻服务。

## 怎么读和改

先读根目录脚本的用途、参数和 `exec` 调用，再跟进对应实现：

- `scripts/model-config.sh`：别名、仓库 ID、revision、缓存路径；新增兼容模型只在这里登记别名列表和 `case` 分支。
- `start-server.sh` / `chat-qwen.sh`：直接展示模型启动命令；共用 `scripts/model-runtime.sh` 的启动前检查。
- `scripts/check-model.py`：只校验本地权重文件，不导入 MLX。
- `scripts/http-request.sh`：构造 JSON、附上 API Key、用 `curl` 发 HTTP；文本和图片共用。
- `agent/agent.py`：模型返回工具调用后，执行受限工作区操作，再把结果发回模型。

脚本里的 `$1` 是第一个参数；`${变量:-默认值}` 是默认值；`export` 把设置传给子进程；
`source` 读取共用配置，不加载模型；`exec` 交给实际程序运行，不额外保留包装进程。

`hf` 是 `huggingface_hub` 的 Python CLI，位于 `~/.local/share/uv/tools/mlx-vlm/bin/hf`。
下载脚本默认禁用 Xet、使用一个线程；重复执行复用缓存，不启动推理。
下载成功不代表能加载：新增模型还需兼容对应推理后端；当前加载入口登记的是三款 Qwen。

缓存在远端 `models/huggingface/hub/`；`HF_HOME` 可改路径。API 默认 `127.0.0.1:8080`、
并发 1，密钥在 `config/api-key` 或 `LLM_API_KEY`；`LLM_MAX_TOKENS` 可调整输出上限。
文本、图片和 Agent 客户端支持 `LLM_API_BASE`、`LLM_MODEL`、`LLM_API_KEY`，无需本地权重。
Agent 默认仅操作 `agent-workspace/`。模型、密钥和 Agent 工作区均被 Git 忽略。

保持开盖、接电，不要重复加载大模型；`caffeinate -i` 只防空闲睡眠。
视频环境独立位于 `models/venvs/mlx-video/`，不改 Qwen 环境。
视频 demo 默认 512×320、49 帧（约 2 秒）、20 步，输出到 `models/outputs/wan22-demo.mp4`；
可用 `VIDEO_FRAMES=33 VIDEO_STEPS=10 ./generate-video.sh "prompt"` 调整，不要与大模型服务同时运行。
M5Max 已实测猫咪 demo：20 步去噪约 23 秒，完整生成约 39 秒；这是低分辨率短片，不是长视频性能基准。
验证脚本可运行 `python3 -m unittest discover -s tests -v`，测试使用模拟工具，不下载或加载模型。
