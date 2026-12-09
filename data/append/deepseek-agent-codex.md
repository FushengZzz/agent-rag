# 接入 Codex

Codex 是 OpenAI 推出的 AI 编程助手，通过 [Responses API](https://api-docs.deepseek.com/zh-cn/guides/responses_api.md) 与模型交互，DeepSeek API 原生支持该格式。

Codex 的各个客户端形态——Codex CLI、ChatGPT 桌面端、VS Code 的 Codex 插件（Codex IDE extension）——共用同一份配置文件，按本文配置一次，即可在所有形态使用 DeepSeek 模型。

## 1. 将 DeepSeek 配置为模型提供方

### 方式一：一键配置脚本（推荐）

我们提供了一键配置脚本，自动完成全部配置。运行前请确保已安装 Codex CLI 或 ChatGPT 桌面端，并至少运行过一次（即 `~/.codex` 目录已存在）。

macOS / Linux 用户在终端中执行：

```bash
bash <(curl -fsSL https://cdn.deepseek.com/api-docs/codex-deepseek-setup.sh)
```

Windows 用户在 PowerShell 中执行：

```powershell
irm https://cdn.deepseek.com/api-docs/codex-deepseek-setup-en.ps1 | iex
```

运行后按菜单选择操作：第 1 项为修改 Codex 配置，使用 `deepseek-flash` 模型，该模型同时支持[图片输入](https://api-docs.deepseek.com/zh-cn/guides/vision.md)；第 2 项为使用 `deepseek-v4-pro` 模型；第 9 项为恢复默认的 Codex 配置，删除 deepseek 相关配置。首次运行会提示输入 API Key（以 `sk-` 开头，在 [DeepSeek Platform](https://platform.deepseek.com/api_keys) 获取）。

一键配置脚本 1.5.0 为 `deepseek-flash` 和 `deepseek-v4-pro` 默认启用 **Alpha Search（独立联网搜索）**。此功能需要 Codex 0.164 或更高版本。支持的操作和计费规则见[联网搜索](#联网搜索)。

脚本会依次完成以下工作：

1. **备份现有配置**：将 `~/.codex/config.toml` 备份到 `~/.codex/backup-deepseek/`，随时可以还原。
2. **写入模型目录 `~/.codex/models.json`**：向 Codex 声明 DeepSeek 模型的元数据（上下文窗口长度、支持的推理强度档位、工具调用格式等），使 Codex 能像使用内置模型一样使用 DeepSeek 模型。
3. **更新 `~/.codex/config.toml`**，写入 DeepSeek 模型提供方、独立联网搜索、关闭不稳定功能告警和桌面端推理强度档位的设置。脚本会保留已有的 MCP 服务器和项目信任级别等配置。各字段的作用见下文[字段说明](#configtoml-字段说明)。
4. **检查生成的文件**。检查通过后，脚本才会替换当前使用的配置文件。如果检查失败，脚本会中止并提示错误。

如果此前用过旧版脚本，运行 1.5.0 并选择第 1 或第 2 项即可更新已有配置。脚本也会刷新模型目录，将旧版的 `deepseek-v4-flash`、`deepseek-v4-flash-vision-exp` 等条目替换为当前的 `deepseek-flash` 和 `deepseek-v4-pro`。选择第 9 项可恢复到安装前的配置。

### 方式二：手动编辑配置文件

首先，创建模型目录文件 `~/.codex/models.json`，向 Codex 声明 DeepSeek 模型的元数据。文件内容如下（与一键脚本写入的内容一致，包含 `deepseek-flash` 和 `deepseek-v4-pro` 两个模型）。其中 `deepseek-flash` 的 `input_modalities` 包含 `image`，Codex 正是据此判断该模型可以接收图片：

**点击展开 models.json 完整内容**

然后，编辑 Codex 配置文件 `~/.codex/config.toml`（不存在则新建），添加以下内容。其中 `experimental_bearer_token` 填入你的 API Key（在 [DeepSeek Platform](https://platform.deepseek.com/api_keys) 获取）：

如果你在更新已有配置，请删除顶层的 `web_search` 字段，使搜索配置与脚本的默认设置一致。`suppress_unstable_features_warning` 要写在顶层（第一个 `[section]` 之前）。将各字段分别写入对应的 `[features]`、`[model_providers.deepseek]` 和 `[desktop]` 配置段，缺少哪个段就新建哪个段。

### config.toml 字段说明

| 字段                                                               | 作用                                                                                                       |
| :--------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------- |
| `model`                                                          | 默认使用的模型                                                                                                  |
| `model_provider`                                                 | 使用的模型提供方，对应下方 `[model_providers.<id>]` 配置段的 id                                                           |
| `preferred_auth_method`、`forced_login_method`                    | 使用 API Key 认证，跳过 ChatGPT 账号登录                                                                            |
| `model_reasoning_effort`                                         | 推理强度。

值越高，模型思考越深入，回答质量越高，耗时也越长                                                                            |
| `show_raw_agent_reasoning`                                       | 显示模型的原始思考过程。

仅在 Codex CLI 中有效，按 `Ctrl + T` 后展示思考过程                                                        |
| `suppress_unstable_features_warning`                             | 关闭 Codex 在启用不稳定功能时显示的告警                                                                                  |
| `model_catalog_json`                                             | 自定义模型目录文件（`models.json`）的路径，Codex 从中读取模型元数据                                                              |
| `[features]` 中的 `standalone_web_search`                          | 启用 Codex 的独立联网搜索功能                                                                                       |
| `[model_providers.deepseek]` 中的 `name`                           | 模型提供方的显示名称                                                                                               |
| `[model_providers.deepseek]` 中的 `base_url`                       | DeepSeek API 的接口地址                                                                                       |
| `[model_providers.deepseek]` 中的 `wire_api`                       | 与模型通信使用的协议，`"responses"` 表示 [Responses API](https://api-docs.deepseek.com/zh-cn/guides/responses_api.md) |
| `[model_providers.deepseek]` 中的 `experimental_bearer_token`      | 你的 API Key，直接写在配置文件里                                                                                     |
| `[model_providers.deepseek]` 中的 `supports_standalone_web_search` | 告知 Codex，DeepSeek 提供方支持独立联网搜索                                                                            |
| `[desktop]` 中的 `enabled-reasoning-efforts`                       | ChatGPT 桌面端可选的推理强度档位                                                                                     |

### 联网搜索

启用 Alpha Search 后，Codex 通过独立的 Search 与 Fetch API 搜索网页、打开网页，也可以在网页内查找文本。每条返回结果的查询计为一次 Search 请求。打开网页或在页内查找时，每次成功抓取网页计为一次 Fetch 请求。这些独立请求按成功请求次数计费。详见[《网页搜索与抓取》中的计费规则](https://api-docs.deepseek.com/zh-cn/guides/search.md#billing)。

如需关闭 Alpha Search，在 `~/.codex/config.toml` 的顶层（第一个 `[section]` 之前）加入 `web_search = "disabled"`，然后重启 Codex。这样会关闭 Codex 的联网搜索，不再产生 Search 或 Fetch 请求。注意：之后如果在配置脚本中再次选择第 1 或 2 项，脚本会删除这一设置并重新开启 Alpha Search。

## 2. 开始使用

配置完成后，Codex CLI、ChatGPT 桌面端、VS Code 的 Codex 插件都会读取同一份配置文件，无需分别配置：

- **Codex CLI**：进入项目目录，执行 `codex` 命令。确认启动信息中显示的是你选择的模型（`deepseek-flash` 或 `deepseek-v4-pro`）。

```
  cd /path/to/my-project
  codex
  ```

- **ChatGPT 桌面端**：模型选择器会显示「自定义」或你选择的模型名，具体取决于客户端版本。显示「自定义」时，Codex 使用配置文件中 `model` 指定的模型。显示模型名时，可直接在客户端里切换模型。

- **VS Code 的 Codex 插件（Codex IDE extension）**：与 Codex CLI 共用同一份配置，安装插件后即可直接使用。

> **切换提供方后的历史会话**
>
> 切换到 DeepSeek 后，如果发现之前的历史会话不见了，无需担心——它们并没有被删除。Codex 会按登录方式分组存放会话记录：使用 ChatGPT 官方订阅产生的会话与使用第三方 API（如 DeepSeek）产生的会话分属两组，界面上只显示与当前配置匹配的一组。恢复原配置（例如通过一键脚本菜单第 9 项）即可重新看到之前的会话，此时 DeepSeek 的会话会被隐藏。切换后需重启 ChatGPT 客户端才会生效。
