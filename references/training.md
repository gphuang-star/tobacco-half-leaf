# 标注、继续训练和指定模型预测

以下命令在skill目录执行。仓库内也可直接运行 `python training/cli.py ...`。实际参数以子命令 `--help` 为准。

## 新照片与已有工程

```powershell
python scripts/leaf_tool.py prepare "D:\leaf-photos" "D:\leaf-work\dataset"
python scripts/leaf_tool.py serve --dataset "D:\leaf-work\dataset" --port 8766 --open
```

prepare默认只扫描文件夹根部；`--recursive`才递归。标注服务默认回环地址，本机浏览器打开。照片按工作分辨率建立副本，原图不改动。页面可自动预标注枯斑与反光，采用后修正并保存；仅“已核对”且含有效标注的记录参与训练，不必把全部照片标完才试训。每次工作后导出工程备份。

已有本标注工具的ZIP工程可恢复到一个新目录：

```powershell
python scripts/leaf_tool.py import-project "D:\saved-project.zip" "D:\leaf-work\restored"
python scripts/leaf_tool.py inspect "D:\leaf-work\restored"
```

离线HTML保存的JSON工程也可通过import-project恢复；不要用病斑面积复核的session.json代替训练标注。两者标签语义不同。

## 标签与数据划分

每头独立记录0未知、1否、2是：

| 组织判断 | lesion | glare |
| --- | --- | --- |
| 看得清的真实枯斑，含白色中心 | 是 | 根据是否确有反光单独判断 |
| 明确健康组织、正常白色绒毛 | 否 | 根据是否确有反光单独判断 |
| 反光遮住，无法判断病斑 | 未知 | 是 |
| 没有涂画或未核对 | 未知 | 未知 |

不从反光标签反推无病斑；两头允许同时为是。不把所有紫色一键去除的结果直接当成训练真值。人工采用的自动预标注保留来源，并非纯手绘数据。

同一片叶多次拍照填写同一物理叶片组；来源不同的叶片分不同组。工具按组分训练/验证，完全重复图片归并；未填组时仍不能保证非完全重复的连拍不会泄漏。训练前检查组、明确正负标注、含反光/不含反光及不同曝光覆盖。

```powershell
python scripts/leaf_tool.py inspect "D:\leaf-work\dataset"
python scripts/leaf_tool.py train "D:\leaf-work\dataset" "D:\leaf-work\models"
```

每次训练产生新版本模型与report.json。加入新标注、修正旧标注后重新train；当前用CPU随机森林重新拟合，不是接续上次神经网络权重。报告验证集的各头precision/recall/IoU等实际指标与跳过原因；样本不足应补标或调整分组，不能把训练集分数当验证精度。验证指标只针对已标注像素，不能当作整叶枯斑面积精度。

新照片另建标注集并核对后，可以与旧标注合并到新的目录再训练，保留两份原项目。重复原图若标注冲突，先由用户核对选择，不自动覆盖：

```powershell
python scripts/leaf_tool.py merge-datasets "D:\leaf-work\combined" "D:\leaf-work\old-dataset" "D:\leaf-work\new-dataset"
python scripts/leaf_tool.py train "D:\leaf-work\combined" "D:\leaf-work\models"
```

## 推理与桌面复核

```powershell
python scripts/leaf_tool.py predict --model-dir "D:\leaf-work\models\rtrees_实际生成的目录" --folder "D:\new-leaves" --out "D:\leaf-work\predictions" --export-efficacy
```

显式提供模型目录。预测输出病斑和反光候选；不自动按反光掩膜删去病斑。`batch_report.json`记录逐张输出路径；每张的review目录下有兼容现有GUI的session.json、results.csv、标注图及原图坐标掩膜。病斑使用指定模型，GUI中的紫色提示仍来自1.5原有提示算法，模型反光掩膜另存，不能声称两者相同。

如果有效标注只能训练病斑头，预测时加 `--head lesion`；默认双头预测要求两头都有模型。只有单一叶片组时可能仅完成无独立验证的试训，应按报告如实说明，不能当成验证通过。

现有GUI读取工程可继续人工修改。模型病斑以显式修正掩膜保存，重新分析仍保留；“清空手工修正”会清除该掩膜并恢复颜色算法，操作前保留预测副本。先在没有参与训练的整片叶上核对漏检、绒毛误检、叶脉、亮斑、边界和CK/处理面积，再决定模型是否有实际改善。
