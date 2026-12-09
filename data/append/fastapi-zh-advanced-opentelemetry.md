# OpenTelemetry

当你的 API 运行时，你可能想知道它接收了多少流量、哪些请求较慢，以及何时发生错误。

**遥测**是反映应用行为的数据，可以帮助你回答这些问题。常见类型包括：

- **指标（Metrics）**：可以按时间汇总的测量值，例如响应时间和正在处理的请求数。
- **追踪（Traces）**：记录单个请求及处理该请求所执行的操作。每个计时的操作称为一个 **span**。
- **日志（Logs）**：带有时间戳的事件记录，例如应用启动或操作失败。

[**OpenTelemetry**](https://opentelemetry.io/) 是一套用于收集遥测数据并将其发送到监控服务的标准和工具，你可以在监控服务的仪表板中查看这些数据。

**FastAPI 默认提供 OpenTelemetry 支持**，用于 HTTP 请求的追踪、指标和日志。WebSocket 连接也提供追踪和日志。要查看这些数据，请配置监控服务来接收它们。

## 安装 FastAPI

安装 FastAPI 时启用 `standard` 扩展依赖，其中包含发送遥测数据所需的包：

<div class="termy">

```console
$ uv add "fastapi[standard]"
---> 100%
export FASTAPI_OTEL_AUTO_CONFIGURE=true
export OTEL_SERVICE_NAME=my-api
export OTEL_EXPORTER_OTLP_ENDPOINT=https://collector.example.com
```

`FASTAPI_OTEL_AUTO_CONFIGURE=true` 启用 FastAPI 的 exporter 自动配置。`OTEL_SERVICE_NAME` 用于在监控服务中标识你的应用。端点是接收数据的基础 URL。追踪会发送到该 URL 下的 `/v1/traces`，指标发送到 `/v1/metrics`，日志发送到 `/v1/logs`。

如果你的服务需要身份验证，请将 `OTEL_EXPORTER_OTLP_HEADERS` 设置为该服务指定的请求头，例如 `api-key=YOUR_API_KEY`。

## 运行应用

在同一个终端中启动应用：

<div class="termy">

```console
$ uv run fastapi run
```

</div>

在另一个终端中发送请求：

```console
$ curl http://127.0.0.1:8000/items/1
{"item_id":1}
from fastapi import FastAPI

app = FastAPI(
    telemetry={
        "tracing": False,
        "exclude": lambda scope: scope["path"] == "/health",
    }
)
```

在 `telemetry` 字典中显式设置的 `auto_configure` 值会覆盖 `FASTAPI_OTEL_AUTO_CONFIGURE`。使用 `telemetry={"auto_configure": True}` 在代码中启用自动配置，或使用 `telemetry={"auto_configure": False}` 为某个应用禁用自动配置，即使环境变量已启用它。
