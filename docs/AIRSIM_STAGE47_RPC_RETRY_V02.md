# 连续采集 RPC 容错执行单 V02

本版处理长时间采集的偶发 simGetImages 超时。服务器历史记录有两种故障，Vulkan 设备内存分配失败导致崩溃，以及图像请求超时但恢复成功。用户十次独立图像请求均成功，耗时约 1.27–1.39 秒。这不能证明超时根因，也不能证明本版解决了渲染崩溃。

目标是保留完整采集证据，在暂时超时后有限恢复。结束条件为完整保存 2685 帧、恢复成功、生成 CAPTURE_OK，随后回放输出 DONE 2269 outputs 并保存返回包。valid 不是精度验收结论。再次出现 Vulkan 崩溃或耗尽重试时停止重复全量运行，保留证据并定位。

## 上传文件

[stage47_v02.zip](../exports/airsim_continuous_retry__20261223_133029_160389__v02/stage47_v02.zip)，249449 字节。上传到服务器 /data/workspace/WYQ/mstd/code/exports/stage47_v02.zip。原 V01 压缩包、源码和失败实验保持原状。首次运行补充新增源码，若发现源码冲突，使用项目 cache 下独立的匹配快照。

SHA256 为 9d96ec987cfecbbcac0dc0e318036bbdf61943fb106fa78c967d13ef592e474e。

## 变化与边界

- RPC 单次等待上限从 20 秒调整为 60 秒。
- 只有图像请求超时才重试，每次图像请求最多尝试三次。重新连接前关闭旧连接，等待两秒，新连接需 ping 成功且仿真仍暂停。重连检查失败立即停止。
- 保留每帧两次刷新和第三次读取、全部位姿和深度检查。位姿不符、无效深度及写盘失败不重试。不跳帧、不修改轨迹、不增加断点续采。
- 每十帧打印进度。每次图像请求的开始、结束、耗时、重试及帧号写 rpc_events.jsonl，策略写 rpc_policy.json。
- 主异常写 primary_error.json。恢复失败仍保留 restore.json，恢复本身抛异常时写 restore_exception.json，主异常不被覆盖。
- 使用独立 collect_continuous_v02.py 和重试模块。神经模型和回放仍来自 SHA256 锁定的原 V01 发布包。

每次请求上限并非整帧上限，每帧仍有三次图像请求，另外还有重连及恢复调用。该版不能恢复已崩溃的 AirSim。

## 服务器命令

在没有其他采集任务运行时执行。AirSim 正常运行即可，无需因为更新脚本重新启动。

```bash
cd /data/workspace/WYQ/mstd/code
conda activate airsim_capture
echo '9d96ec987cfecbbcac0dc0e318036bbdf61943fb106fa78c967d13ef592e474e  exports/stage47_v02.zip' | sha256sum -c - &&
python -B -u exports/stage47_v02.zip check
```

检查成功后先试算。

```bash
mkdir -p cache/stage47_logs
set -o pipefail
python -B -u exports/stage47_v02.zip smoke \
  2>&1 | tee "cache/stage47_logs/smoke_v02_$(date +%Y%m%d_%H%M%S).log"
```

必须看到本次新的 Capture 目录、CAPTURE_OK 和 DONE 9 outputs，再正式运行。

```bash
python -B -u exports/stage47_v02.zip full \
  2>&1 | tee "cache/stage47_logs/full_v02_$(date +%Y%m%d_%H%M%S).log"
```

每次 full 都从头采集到新目录。失败后保留日志和实验目录，不把旧数据改为完成。成功后下载终端 RETURN 打印的 results.zip 和 capture.zip。

## 本地验证

六项测试通过，覆盖超时后重连成功、三次上限、非超时不重试、非暂停状态停止、原始异常在恢复失败时保留，以及真实 Session 假客户端完整采集 41 帧、恰好 123 次图像请求。另检查 ZIP 完整性、重复部署、冲突源码保留和回放导入。未在 Linux AirSim/GPU 上验证，重试有效性需服务器实际记录确认。

源码入口为 tools/collect_continuous_v02.py、tools/airsim_rpc_retry_v01.py、tools/stage47_entry_v02.py，打包入口为 tools/package_continuous_v02.py。发布产物已登记 experiments/registry.csv，并保存 artifact.json、checksums.json 和 verification.json。没有新增刺激。
