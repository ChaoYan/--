# 深度学习股价预测题目

## 题目概述

本题目基于股票价格数据进行深度学习建模分析，要求构建LSTM神经网络模型预测未来股价走势。题目涵盖了深度学习项目的完整流程：数据预处理、特征工程、模型构建、训练评估和超参数优化。

## 文件说明

### 核心文件
- `深度学习题目.txt` - 完整的题目要求和评分标准
- `stock_data.csv` - 模拟股票数据集（2020-2023年）
- `requirements.txt` - 依赖包列表

### 安装依赖包（如需要）
```bash
pip install -r requirements.txt
```



## 题目要求

### 第一部分：数据预处理（5分）
- 处理缺失值和异常值
- 计算技术指标（MA5、MA20、RSI、布林带等）
- 数据标准化
- 输出：`1.1.csv`

### 第二部分：特征工程（5分）
- 创建时间窗口特征（30天序列）
- 数据集划分（7:2:1）
- 输出：`1.2_train.csv`, `1.2_val.csv`, `1.2_test.csv`

### 第三部分：模型构建（6分）
- 构建LSTM神经网络
- 包含Dropout层防止过拟合
- 设置优化器和损失函数
- 输出：`1.3_model.json`

### 第四部分：训练与评估（6分）
- 模型训练和监控
- 性能评估（RMSE、MAE、MAPE）
- 预测结果可视化
- 输出：`1.4_metrics.csv`, `1.4_prediction_plot.png`

### 第五部分：超参数优化（3分）
- 网格搜索或随机搜索
- 性能对比分析
- 输出：`1.5_optimization_results.csv`

## 输出文件说明

- `1.1.csv` - 预处理后的数据
- `1.2_train.csv`, `1.2_val.csv`, `1.2_test.csv` - 训练、验证、测试集
- `1.3_model.json` - 模型结构
- `1.4_metrics.csv` - 评估指标
- `1.4_prediction_plot.png` - 预测结果图
- `1.5_optimization_results.csv` - 超参数优化结果
- `best_model.h5` - 最佳模型权重
- `data_analysis.png` - 数据分析图表
