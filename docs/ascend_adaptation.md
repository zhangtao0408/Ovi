# OVI 华为昇腾（Ascend）适配说明

本文档说明在本仓库 `dev/ascend-adapt` 分支上对 OVI 推理所做的昇腾适配：修改文件清单、环境变量、运行方式，以及相对原始 Ovi-Pack 的取舍与修正。

## 背景与依赖

- **硬件 / 软件**：需在安装华为 CANN 与对应版本 **PyTorch + torch_npu** 的环境中运行（版本组合以华为官方文档为准）。
- **Python 依赖**：仍使用本仓库根目录 [`requirements.txt`](../requirements.txt)。**不要**用 Ovi-Pack 中附带的大段 CPU torch pin 与无关业务包整体替换该文件；昇腾栈通过 CANN 安装脚本或官方 wheel 单独安装 `torch_npu`。
- **注意力**：在 NPU 上若可用，会通过 `mindiesd` 提供 `attention_forward` / `attention_forward_varlen`（与 `torch_npu` 一同 try-import）；不可用则回退为与 CUDA 类似的 SDPA 路径（见 `ovi/modules/attention.py`）。

## 修改文件清单（按模块）

| 文件 | 改动摘要 |
|------|-----------|
| [`inference.py`](../inference.py) | 可选导入 `torch_npu`：`jit_compile=False`、`allow_internal_format=False`；`distributed` 使用 `hccl`；按 NPU/CUDA 分别 `set_device`；可选预热 2 step；同步 `torch.npu` / `torch.cuda`。 |
| [`ovi/distributed_comms/util.py`](../ovi/distributed_comms/util.py) | `get_device()` 在 NPU 上返回 `torch.device("npu", local_rank)`。 |
| [`ovi/distributed_comms/communications.py`](../ovi/distributed_comms/communications.py) | `all_to_all` 路径上的同步改为 `_device_synchronize()`（NPU/CUDA 分支）。 |
| [`ovi/modules/attention.py`](../ovi/modules/attention.py) | 环境变量 `ALGO`（0/1）、NPU 上 `ascend_laser_attention` / `fused_attn_score` 分发；varlen 与 `flash_attention` 入口的 NPU 分支。 |
| [`ovi/modules/model.py`](../ovi/modules/model.py) | RoPE：NPU 上 complex 算子规避、dtype 用 float32；`torch_npu.npu_rms_norm` 等。 |
| [`ovi/modules/vae2_2.py`](../ovi/modules/vae2_2.py) | NPU 上 `F.pad` 后 cast 到 `bfloat16`。 |
| [`ovi/modules/mmaudio/ext/bigvgan/alias_free_torch/filter.py`](../ovi/modules/mmaudio/ext/bigvgan/alias_free_torch/filter.py) | NPU 上 pad 使用 fp16 再回 bf16 的 workaround。 |
| [`ovi/modules/mmaudio/ext/bigvgan/alias_free_torch/resample.py`](../ovi/modules/mmaudio/ext/bigvgan/alias_free_torch/resample.py) | 同上；非 NPU 分支保持与上游一致的 `F.pad(x, ...)`。 |
| [`ovi/utils/fm_solvers_unipc.py`](../ovi/utils/fm_solvers_unipc.py) | NPU 上用 `inverse + matmul` 替代部分 `torch.linalg.solve`。 |
| [`ovi/ovi_fusion_engine.py`](../ovi/ovi_fusion_engine.py) | NPU 显存日志；`offload_to_cpu` 使用 `torch.npu.*`；**NPU 上禁止 `qint8`（optimum.quanto）** 并抛出明确错误。 |

## 未改动的默认配置

- [`ovi/configs/inference/inference_fusion.yaml`](../ovi/configs/inference/inference_fusion.yaml) 保持仓库默认，避免把单机 8 卡测试参数强加给所有用户。
- 多卡 NPU 示例单独放在 [`ovi/configs/inference/inference_fusion_ascend_8gpu.example.yaml`](../ovi/configs/inference/inference_fusion_ascend_8gpu.example.yaml)。

## 环境变量（常用）

| 变量 | 含义 |
|------|------|
| `ASCEND_RT_VISIBLE_DEVICES` | 可见 NPU 序号，逗号分隔。 |
| `PYTORCH_NPU_ALLOC_CONF` | 如 `expandable_segments:True`，显存分配策略。 |
| `TASK_QUEUE_ENABLE` | NPU 任务队列相关优化（示例脚本默认 `2`）。 |
| `CPU_AFFINITY_CONF` | CPU 亲和性（示例脚本默认 `1`）。 |
| `ALGO` | `0`：`fused_attn_score`；`1` 且自注意力时：`ascend_laser_attention`。 |

## 运行示例

```bash
# 按需导出设备与变量后执行（或直接使用脚本）
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ALGO=1
./scripts/start_npu_inference.example.sh
```

脚本内可通过 `NPROC`、`CONFIG` 覆盖进程数与配置文件路径。

单条 i2v 测试数据见 [`example_prompts/gpt_examples_i2v_single.csv`](../example_prompts/gpt_examples_i2v_single.csv)（图片路径与同目录下其他 i2v CSV 一致，需自备 `example_prompts/pngs/` 资源）。

## 相对 Ovi-Pack 的修正与未采纳项

1. **`resample.py`**：Ovi-Pack 非 NPU 分支误写为 `F.pad(x.to, ...)`，已改为 `F.pad(x, (self.pad, self.pad), mode='replicate')`。
2. **`inference.py`**：NPU 可用时不再调用 `torch.cuda.set_device`；去掉未使用的 `transfer_to_npu` 导入。
3. **`ovi_fusion_engine.py`**：保留对 `optimum.quanto` 的正常导入；在 NPU 上若配置 `qint8: true` 则 **显式报错**，避免静默将 `quantize` 置为 `None`。
4. **`requirements.txt` / `.gitignore`**：不采纳 Ovi-Pack 中忽略全部 `*.csv`/`*.json` 或混入无关 pip 依赖的做法；本仓库仅追加常见运行产物与算子缓存相关忽略项（见根目录 `.gitignore`）。

## 验证建议

- **无 NPU**：未安装 `torch_npu` 时应走 CUDA/CPU 原逻辑（`inference.py` 中 `npu_available=False`）。
- **有 NPU**：使用 example 配置与 `torchrun` 做短步数冒烟测试，确认 HCCL 初始化、warmup、写盘路径正常。

## 分支与 PR

适配代码合入分支：**`dev/ascend-adapt`**。提交 PR 时请在描述中链接本文档。
