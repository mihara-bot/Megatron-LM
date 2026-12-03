# Polaris 数据命令速查 · 0.2 alpha

> **请勿向节点本地 `/tmp` 写入作业数据。** 下载和解压使用 `$HOME/tmp`，缓存使用 `$HOME/cache`，日志和 checkpoint 使用 `$HOME/runs`。这些目录都位于共享盘 `/fast`。每个 Pod 的本地临时存储总限额为 **50 GiB**，同节点作业和日志共同占用，超限会驱逐整个 Pod。

以下命令可在Polaris登录终端，或通过`srun`申请到的计算终端执行。实际个人远端目录是`users/<用户名>/`；`mine/`自动映射到本人目录，也可写`"users/$USER/"`。`public/datasets/`和`public/models/`由大家共同使用；本地路径指集群上的文件或目录。

## 列出和下载

```bash
polaris-data ls mine/
polaris-data ls "users/$USER/"
polaris-data ls public/datasets/ --recursive
mkdir -p -- "$HOME/tmp"
polaris-data get public/datasets/DATASET_NAME/file.parquet "$HOME/tmp/file.parquet"
polaris-data get public/datasets/DATASET_NAME/ "$HOME/tmp/DATASET_NAME" --recursive
```

将`DATASET_NAME`换成实际名称。`--recursive`表示包括子目录，下载不覆盖已有本地文件。

多节点作业共享同一个 `/fast` 路径。下载完成后，让各节点读取同一份文件。用 `df -h /fast` 查看共享盘可用空间。

## 通过本机 S3 网关开发

在 **Polaris 的 SSH 终端或 Slurm 作业**内运行程序。网关端点是运行该程序的节点上的 `http://127.0.0.1:18082`。如果使用 IDE 远程开发，让 Python 解释器也在 Polaris 上运行。

`polaris-data` 和 S3 网关访问同一个对象存储桶 `bucket1`。手工搬文件可以继续用 `polaris-data`，程序可以用 S3 SDK 列举、分段读和上传对象。

| `polaris-data` 路径 | S3 SDK 中的 `Key` | 网关默认权限 |
|---|---|---|
| `mine/checkpoints/run-001.pt` | `users/<你的用户名>/checkpoints/run-001.pt` | 个人读写 |
| `public/datasets/example/data.parquet` | `public/datasets/example/data.parquet` | 公共只读 |

SDK 的 `Bucket` 和 `Key` 分别传入。个人前缀可直接读环境变量 `POLARIS_S3_USER_PREFIX`，包含末尾的 `/`。`mine/` 是 `polaris-data` 的简写。

### 加载个人配置

切换到项目的 Python 环境。如果还缺少 SDK，在该环境运行 `python -m pip install boto3`。

```bash
set +x
source "$HOME/.config/polaris/s3.env"
polaris-data ls mine/
```

配置已包含个人凭据、端点、`us-east-1` 和桶名。请把配置留在个人目录，避免将凭据写进代码、日志或作业提交参数。其他 S3 客户端也使用同一配置中的地址与凭据，并将桶寻址方式设为 **path style**。 [Botocore 的 S3 客户端配置](https://docs.aws.amazon.com/botocore/latest/reference/config.html)

### Python 列举、按范围读取和写入

将下面的程序保存为项目里的 `s3_demo.py`。默认列举少量对象，传入 `--key` 时读取对象开头，`--write-demo` 会在自己的 `dev/` 目录写入一个带唯一名称的 JSON 对象并读回。

```python
import argparse
import os
from contextlib import closing
from uuid import uuid4

import boto3
from botocore.config import Config

parser = argparse.ArgumentParser()
action = parser.add_mutually_exclusive_group()
action.add_argument("--key", help="要读取的 S3 对象键")
action.add_argument("--write-demo", action="store_true", help="在个人目录写入测试对象")
args = parser.parse_args()

bucket = os.environ["POLARIS_S3_BUCKET"]
mine = os.environ["POLARIS_S3_USER_PREFIX"]
s3 = boto3.client(
    "s3",
    endpoint_url=os.environ["AWS_ENDPOINT_URL_S3"],
    region_name=os.environ["AWS_DEFAULT_REGION"],
    config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
)

if args.key:
    response = s3.get_object(Bucket=bucket, Key=args.key, Range="bytes=0-4095")
    with closing(response["Body"]) as body:
        data = body.read(4096)
    print(response.get("ContentRange", ""), f"读取 {len(data)} 字节")
elif args.write_demo:
    key = f"{mine}dev/quickstart-{uuid4().hex}.json"
    payload = b'{"ok": true}\n'
    s3.put_object(Bucket=bucket, Key=key, Body=payload, ContentType="application/json")
    with closing(s3.get_object(Bucket=bucket, Key=key)["Body"]) as body:
        assert body.read() == payload
    print(f"s3://{bucket}/{key}")
else:
    for prefix in ("public/datasets/", mine):
        response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=10)
        print(prefix)
        for item in response.get("Contents", []):
            print(f"  {item['Size']:>10}  {item['Key']}")
```

先列举，再把返回的非空对象键填给 `--key`。

```bash
python s3_demo.py
python s3_demo.py --key "public/datasets/DATASET_NAME/file.parquet"
python s3_demo.py --write-demo
polaris-data ls mine/dev/
```

处理大对象时可按所需字节段设置 `Range`，或用 `get_object` 返回的 `Body.iter_chunks()` 分批消费。需要遍历完整前缀时，用 `get_paginator("list_objects_v2")`。上传大文件可用 `s3.upload_file()`。SDK 写入同一个 `Key` 会替换对象，请为新数据或 checkpoint 选用版本化路径。 [Boto3 分段读取](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/get_object.html) · [Boto3 分页列举](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/paginator/ListObjectsV2.html)

### 在 Slurm 作业中使用

在已有的 `sbatch` 脚本里，把加载配置放到执行 Python 的步骤中。下面假设项目环境已经激活，当前目录有 `s3_demo.py`。多节点作业的每个 worker 都用自己的节点网关访问同一个桶。

```bash
srun ht-run bash -c '
    set +x
    source "$HOME/.config/polaris/s3.env" || exit 1
    exec python ./s3_demo.py
'
```

项目如果已经集成 NVIDIA Multi-Storage Client，可以使用 `msc://polaris/public/datasets/…` 或 `msc://polaris/users/<你的用户名>/…`。`s3.env` 已设置该客户端所需的 `MSC_CONFIG`。需要普通文件路径的库，可以通过 `polaris-data get` 下载到 `/fast`。应用创建的缓存、下载和临时文件也放在 `/fast`。 [MSC 路径与配置](https://nvidia.github.io/multi-storage-client/user_guide/quickstart.html)

### 常见连接问题

- **连接被拒绝**时，在程序所在节点运行 `curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:18082/_healthz`，检查本机网关是否可用。
- **403** 时，确认程序已加载本人的 `s3.env`，对象键使用真实个人前缀或公共前缀。公共数据通过网关默认只读。
- **`NoSuchKey`** 时，用 `polaris-data ls` 核对完整键名和大小写。S3 SDK 的 `Key` 从 `users/` 或 `public/` 开始。

## 上传

```bash
polaris-data put ./checkpoint.pt mine/checkpoints/run-001.pt
polaris-data put ./dataset mine/datasets/run-001/ --recursive
polaris-data put ./dataset public/datasets/MY_DATASET/ --recursive
```

目录上传复制里面的内容，不额外套一层源目录名。大文件自动分片，只接受已写完的普通文件，不跟随符号链接，不读FIFO或设备文件；单文件上限5 TiB。

上传不覆盖远端同名对象，更新时使用新版本目录。公共目录由大家共同维护，发布前核对目标名称。

旧checkpoint请及时归档并整理，保留少量运行和元数据空间，不要等`/fast`完全写满才上传，以免训练无法保存新的checkpoint。

checkpoint先写`/fast`，等全部rank写完后，选择已经写完且不再修改的旧checkpoint上传。共享目录只需一个节点上传一次，避免各节点重复`put`同名对象。确认输出`COMMITTED`并用远端`ls`核对，再手工清理对应本地文件；保留当前训练最近可恢复的checkpoint。

## 删除：先预览，再确认

```bash
polaris-data rm mine/results/OLD_RUN/ --recursive
```

检查清单，将输出中的两个值填入：

```bash
polaris-data rm --plan OPERATION_ID --digest PLAN_DIGEST --yes
polaris-data rm-status OPERATION_ID
```

不加`--yes`不会删除。目录需要`--recursive`，单份计划最多1000个对象、15分钟有效。个人根和公共分类根不能整根清空。

工具没有回收站，不查询或清理底层历史版本。确认前保留需要的副本，删除公共数据前先协调。

## 中断或结果不明确

```bash
polaris-data put-status UPLOAD_HANDLE
polaris-data rm-status OPERATION_ID
```

保留命令输出中的编号再查询。`Ctrl-C`不代表请求已撤销，递归操作也不会整体回滚。已完成的文件会保留；遇到未知状态时联系管理员，不盲目重发删除。

`polaris-data put/get` 在对象存储与个人共享盘之间复制数据，两个位置的副本各自管理。

登录、运行任务和环境配置见[Polaris用户指南](POLARIS_USER_GUIDE.md)。
