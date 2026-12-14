# ViT：Transformer Encoder 主干

聚焦 ViT 中 Transformer Encoder 的 Pre-LN 数据流、单层张量形状变化、视觉场景下的多头自注意力重点，以及各向同性主干结构。

[TOC]

___

## 5 ViT中的Transformer Encoder主干

经过前几章的准备，输入图像已经被切成 patch、映射为向量、拼上 CLS Token 并加上了位置编码，得到送入主干的初始序列：

$$
Z_0 \in \mathbb{R}^{(B, N+1, d_{model})}
$$

自注意力的 Q/K/V 计算、多头拼接、残差连接以及 LayerNorm 等通用机理，已在 [Transformer-1-注意力机制](1-Transformer-1-%E6%B3%A8%E6%84%8F%E5%8A%9B%E6%9C%BA%E5%88%B6.md) 与 [Transformer-3-Encoder结构解析](3-Transformer-3-Encoder%E7%BB%93%E6%9E%84%E8%A7%A3%E6%9E%90.md) 中讲透；CLS Token 的全局汇总与位置编码的注入也已在前两篇展开。本篇不再重复基础推导，直接聚焦 **ViT 中 Encoder 主干的结构特点、张量数据流与视觉建模关键点**。

![image-20261210193200920](assets/image-20261210193200920.png)

### 5.1 单个 ViT Encoder Block 的结构与关键差异

ViT 的主干由 $L$ 个结构完全相同的 Encoder Block 堆叠而成。对第 $l$ 层（$l=1, \dots, L$），前向计算直接由两条核心公式定义：

$$
Z'_l = Z_{l-1} + \text{MHSA}(\text{LN}(Z_{l-1}))
$$

$$
Z_l = Z'_l + \text{MLP}(\text{LN}(Z'_l))
$$

相比原始 NLP Transformer 论文中的 Encoder，ViT 的实现有 **3 个关键工程差异**：

1. **采用 Pre-LN 结构**：先经过 `LayerNorm` 再进入子层（MHSA 或 MLP），算完后直接与原主干做残差相加；在全部 $L$ 层堆叠结束后、送入分类头之前，还会再补一次最终的 `LayerNorm`。
2. **MLP 使用 GELU 激活**：结构为 `Linear(d_model -> d_ff) -> GELU -> Linear(d_ff -> d_model)`，通常取 $d_{ff} = 4 \times d_{model}$，替代了原始 Transformer 中的 ReLU。
3. **纯双向自注意力、无因果掩码**：所有 patch token 与 CLS Token 在每一层中两两可见，不存在文本解码器里的遮罩限制。

为了直观把握数据在单层内的流动，下表以 **ViT-Base/16**（$224 \times 224$ 图像、$P=16 \Rightarrow N=196, N+1=197, d_{model}=768, h=12, d_{head}=64, d_{ff}=3072$）为例，追踪完整张量形状：

| 步骤 | 操作 | 符号形状 | ViT-Base/16 示例 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 输入 $Z_{l-1}$ | $(B, N+1, d_{model})$ | $(B, 197, 768)$ | 含 1 个 CLS + 196 个 patch |
| 1 | `LN` | $(B, N+1, d_{model})$ | $(B, 197, 768)$ | 沿最后一维特征归一化 |
| 2 | `MHSA` 内部投影 | $(B, h, N+1, d_{head})$ | $(B, 12, 197, 64)$ | 拆分为 $h$ 个并行头计算 $Q, K, V$ |
| 3 | `MHSA` 注意力矩阵 | $(B, h, N+1, N+1)$ | $(B, 12, 197, 197)$ | 每个 token 对全序列的相关性权重 |
| 4 | `MHSA` 拼接与投影 | $(B, N+1, d_{model})$ | $(B, 197, 768)$ | 多头结果拼接后线性映射回 $d_{model}$ |
| 5 | 残差相加 $Z'_l$ | $(B, N+1, d_{model})$ | $(B, 197, 768)$ | 与步骤 0 输入直接相加 |
| 6 | `LN` + `MLP` 升维 | $(B, N+1, d_{ff})$ | $(B, 197, 3072)$ | 展开至 $4 \times d_{model}$ 并过 GELU |
| 7 | `MLP` 降维 + 残差相加 | $(B, N+1, d_{model})$ | $(B, 197, 768)$ | 压缩回 $d_{model}$，与 $Z'_l$ 相加输出 $Z_l$ |

可以看到，无论内部经过多头拆分还是升维展开，**Encoder Block 对外的输入与输出形状始终保持为 $(B, N+1, d_{model})$**。

### 5.2 多头自注意力（MHSA）在 ViT 中的重点

单头注意力依然遵循通用缩放点积形式 $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$，将整条序列的 Value 按相关性加权汇总。放到视觉场景下，真正需要抓住以下 3 个重点：

1. **全图跨 patch 交互（Token Mixing）**：在每一层 MHSA 中，任意 patch 都会与全序列所有 $N+1$ 个 token（包括远处的 patch 和 CLS Token）计算注意力权重。这意味着从第 1 层开始，图像左上角与右下角的特征就能直接交换信息，打破了 CNN 必须靠堆叠卷积层才能逐步扩大感受野的局部约束。
2. **多头在视觉中的分工**：模型将特征维度拆分为 $d_{model} = h \times d_{head}$，使不同注意力头能在各自的子空间里并行关注不同的视觉关系。实验观察表明，即使在 ViT 较浅的层中，也会同时存在“偏重关注邻近局部区域”的头和“直接跨越全图捕获远距离语义对应”的头。
3. **计算代价的根源（$O(N^2)$）**：自注意力需要构造 $(N+1) \times (N+1)$ 的注意力权重矩阵，其计算量与显存开销随 patch 数量 $N$ 呈平方级增长。一旦输入图像分辨率提高或 patch 尺寸变小，$N$ 会迅速膨胀，代价随之急剧上升——这也是后续 Swin Transformer 引入局部窗口注意力的重要动因。

### 5.3 MLP Block、Pre-LN 与残差的配合

一个完整的 Encoder Block 把工作明确切分给两个子层，由 Pre-LN 与残差连接串联稳定：

- **MHSA 负责“跨 token 交互”**：在序列维度上做信息混合，解决每个位置应该从全图哪些区域收集信息的问题。
- **MLP Block 负责“逐 token 独立加工”**：在特征（通道）维度上做非线性变换。它对序列中的每个 token（包括 CLS Token）共享同一套参数，独立作用在最后一维上，彼此之间不再混合信息：

$$
\text{MLP}(X) = \text{GELU}(X W_1 + b_1) W_2 + b_2
$$

其中 $W_1 \in \mathbb{R}^{d_{model} \times d_{ff}}$、$W_2 \in \mathbb{R}^{d_{ff} \times d_{model}}$，先将特征投影到 $4\times$ 宽度的空间做非线性筛选，再压缩回 $d_{model}$，保持序列长度 $N+1$ 不变。

**Pre-LN 与残差连接**则负责让这套组合能够深层堆叠：Pre-LN 在进入 MHSA 和 MLP 前先稳定单个 token 的特征尺度，同时把残差主干保留成一条干净的恒等通路（具体反向传播与 LN/BN 对比见 [Transformer-3-Encoder结构解析](3-Transformer-3-Encoder%E7%BB%93%E6%9E%84%E8%A7%A3%E6%9E%90.md)）。而两个子层对外均保持输出形状为 $(B, N+1, d_{model})$，也正好保证了残差相加可以直接成立。

### 5.4 多层堆叠：各向同性主干与经典规格

把 $L$ 个上述 Encoder Block 串联起来，就构成了 ViT 的完整主干。与传统 CNN“空间分辨率逐层减半、通道数逐层翻倍”的金字塔结构不同，标准 ViT 采用了**各向同性（Isotropic）**的设计：**从第 1 层到第 $L$ 层，序列长度 $N+1$ 与特征维度 $d_{model}$ 全程保持不变**（这也为后续 Swin Transformer 和 MViT 重新引入层级多尺度结构留下了改进空间）。

原论文定义了三种经典规格的 ViT 主干：

| 模型规格 | 层数 $L$ | 隐藏维度 $d_{model}$ | MLP 维度 $d_{ff}$ | 注意力头数 $h$ | 参数量 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ViT-Base** | 12 | 768 | 3072 | 12 | ~86M |
| **ViT-Large** | 24 | 1024 | 4096 | 16 | ~307M |
| **ViT-Huge** | 32 | 1280 | 5120 | 16 | ~632M |

经过 $L$ 层全局交互与局部提炼，再通过末尾的 `LayerNorm` 后，模型只需取出第 0 位的最终表示 $h_{cls} \in \mathbb{R}^{d_{model}}$，送入 [ViT-3-CLSToken与分类输出](ViT-3-CLSToken%E4%B8%8E%E5%88%86%E7%B1%BB%E8%BE%93%E5%87%BA.md) 介绍的分类头输出类别，ViT 的前向架构至此闭环。下一篇 [ViT-6-训练、特点与局限](ViT-6-%E8%AE%AD%E7%BB%83%E3%80%81%E7%89%B9%E7%82%B9%E4%B8%8E%E5%B1%80%E9%99%90.md) 将进一步讨论：这种几乎不含卷积局部先验的通用主干，为什么在训练时更吃数据，以及它与 CNN 的本质差异。

---

[返回讲义索引](README.md) · [整理与核对说明](整理与核对说明.md) · 原论文：[An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
