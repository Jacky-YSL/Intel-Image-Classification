# Intel Image Classification 数据分析

## 数据集概括
- 共6个类别
- 每个类别包含若干训练图片和测图图片、预测图片

## 类别观察

### Mountain
特点：
- 岩石、山峰、植被

容易混淆：
- Glacier

原因：
- 雪山和冰川具有高度相似的纹理和颜色特征，属于Inter-class Similarity（类别间相似性）

### Glacier
特点：
- 大面积冰雪
- 白色区域明显

容易混淆：
- Mountain

### Street
特点：
- 有交通标识符
- 有较多的行人和车辆

容易混淆：
- Building

原因：
- 许多道路旁都有建筑，若是道路和建筑占比差不多难以分类

### Building
特点：
- 高大，大多有窗户

容易混淆：
- Street

### Sea
特点：
- 水、浪花

### Forest
特点：
- 树林、植被

## 初步发现

1. Mountain 与 Glacier 存在明显类别重叠。
2. Street 与 Buildings 在拍摄角度不同的情况下容易混淆。
3. 存在少量疑似错误标注图片。
4. 部分图片背景颜色可能成为模型判断依据，而不是目标本身。