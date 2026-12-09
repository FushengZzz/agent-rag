# 模板

你可以在 **FastAPI** 中使用任何你想用的模板引擎。

常见选择是 Jinja2，它也是 Flask 和其他工具使用的模板引擎。

有一些工具可以轻松配置它，你可以直接在 **FastAPI** 应用中使用（由 Starlette 提供）。

## 安装依赖项

将 `jinja2` 添加到你的项目中：

<div class="termy">

```console
$ uv add jinja2

---> 100%
{!../../docs_src/templates/templates/item.html!}
```

### 模板上下文值

在包含如下语句的 HTML 中：

```jinja
Item ID: {{ id }}
```

...它会显示你传入的 "context" `dict` 中取得的 `id`：

```Python
{"id": id}
```

例如，当 ID 为 `42` 时，会渲染成：

```html
Item ID: 42
```

### 模板 `url_for` 参数

你还可以在模板内使用 `url_for()`，其参数与*路径操作函数*使用的参数相同。

所以，该部分：

```jinja
<a href="{{ url_for('read_item', id=id) }}">
```

...将生成一个链接，指向由*路径操作函数* `read_item(id=id)` 处理的同一个 URL。

`url_for()` 根据当前请求返回一个包含协议和主机的绝对 URL。

例如，如果你的应用部署在 `https://example.com`，当 ID 为 `42` 时，会渲染成：

```html
<a href="https://example.com/items/42">
```

### 模板中的 URL 路径

对于指向同一站点的链接，你可以使用 `.path` 属性仅获取 URL 路径，例如，在 `templates/item_path.html` 中：

```jinja hl_lines="4 7"
{!../../docs_src/templates/templates/item_path.html!}
```

将模板名称传递给 `TemplateResponse`：

使用同一个示例，条目链接会渲染成：

```html
<a href="/items/42">
```

开头的 `/` 表示该路径相对于当前站点的根路径。

`.path` 属性不包含协议、主机、查询参数和片段。对于指向其他主机的链接，请使用完整 URL。

如果你的应用位于代理之后，请按照[代理背后](behind-a-proxy.md)中的说明配置转发请求头和 `root_path`。

## 模板与静态文件

你还可以在模板内部使用 `url_for()`，例如将它与你挂载的 `name="static"` 的 `StaticFiles` 一起使用。

```jinja hl_lines="4"
{!../../docs_src/templates/templates/item.html!}
```

在这个示例中，它会通过以下内容链接到 `static/styles.css` 中的 CSS 文件：

```CSS hl_lines="4"
{!../../docs_src/templates/static/styles.css!}
```

而且因为你使用了 `StaticFiles`，该 CSS 文件会由你的 **FastAPI** 应用在 URL `/static/styles.css` 自动提供。

## 更多说明

包括如何测试模板在内的更多详情，请查看 [Starlette 的模板文档](https://starlette.dev/templates/)。
