# OpenAPI 回调

你可以创建一个包含*路径操作*的 API，该*路径操作*可以触发对其他人创建的*外部 API*的请求（很可能就是那个会*使用*你的 API 的同一个开发者）。

当你的 API 应用调用*外部 API*时，这个过程被称为“回调”。因为外部开发者编写的软件会先向你的 API 发送请求，然后你的 API 再*回调*，向*外部 API*发送请求（很可能也是该开发者创建的）。

在这种情况下，你可能希望记录该外部 API *应该*是什么样子。它应该有哪些*路径操作*，应该接收什么请求体，应该返回什么响应等。

## 使用回调的应用

让我们通过一个例子来看这一切。

假设你开发一个可以创建发票的应用。

这些发票会有 `id`、`title`（可选）、`customer` 和 `total`。

你的 API 用户（外部开发者）会通过 POST 请求在你的 API 中创建一张发票。

然后你的 API 会（假设）：

* 将发票发送给外部开发者的某个客户。
* 收款。
* 向 API 用户（外部开发者）发回通知。
    * 这会通过（从*你的 API*）向该外部开发者提供的某个*外部 API*发送 POST 请求来完成（这就是“回调”）。

## 常规 **FastAPI** 应用

我们先看看在添加回调之前，常规 API 应用会是什么样子。

它会有一个接收 `Invoice` 请求体的*路径操作*，以及一个包含回调 URL 的查询参数 `callback_url`。

这部分很常规，大部分代码你应该已经很熟悉了：

`callback_url` 查询参数使用 Pydantic 的 [Url](https://pydantic.dev/docs/validation/latest/api/pydantic/networks/) 类型。

唯一的新内容是*路径操作装饰器*中的参数 `callbacks=invoices_callback_router.routes`。接下来我们会看看它是什么。

## 为回调编写文档

实际的回调代码会高度依赖你自己的 API 应用。

而且很可能在不同应用之间差异很大。

它可能只有一两行代码，例如：

```Python
callback_url = "https://example.com/api/v1/invoices/events/"
httpx.post(callback_url, json={"description": "Invoice paid", "paid": True})
"{$callback_url}/invoices/{$request.body.id}"
```

所以，如果你的 API 用户（外部开发者）向*你的 API*发送请求到：

```
https://yourapi.com/invoices/?callback_url=https://www.external.org/events
```

并带有如下 JSON 请求体：

```JSON
{
    "id": "2expen51ve",
    "customer": "Mr. Richie Rich",
    "total": "9999"
}
```

那么*你的 API*会处理该发票，并在稍后的某个时间点，向 `callback_url`（*外部 API*）发送回调请求：

```
https://www.external.org/events/invoices/2expen51ve
```

并带有类似如下内容的 JSON 请求体：

```JSON
{
    "description": "Payment celebration",
    "paid": true
}
```

它会预期该*外部 API*返回类似如下 JSON 请求体的响应：

```JSON
{
    "ok": true
}
