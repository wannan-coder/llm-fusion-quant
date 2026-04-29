# UniQuant Lagrangian Solver 设计

> 待写：W9-W10 实现时填实际算法决策。
> 目标：给定 sensitivity 表 + 总位宽预算，输出 per-layer × per-component 最优配置。

---

## 顶层设计意图

把"三模态独立决策"升级为"一个联合优化问题"：

```
maximize    Σ_l Σ_c [- sensitivity_l_c(b_lc)]      # 最小化总质量损失
subject to  Σ_l Σ_c bits_used_l_c(b_lc) ≤ B        # 总位宽预算
            b_lc ∈ {2, 4, 8}                       # 离散位宽
```

**Phase 1 算法**：Lagrangian relaxation + greedy search。
**Phase 2 升级**：simulated annealing / dynamic programming。

---

## 关键文件

| 文件 | 内容 | 状态 |
|---|---|---|
| [`lagrangian_solver.py`](lagrangian_solver.py) | 核心 solver | W9-W10 |
| [`lagrangian_solver.md`](lagrangian_solver.md) | sibling 模块说明 | W9-W10 |
| [`test_solver.py`](test_solver.py) | 单元测试 | W9-W10 |
| [`utils.py`](utils.py) | tensor size 计算等 utility | W9 |

---

## 核心算法（伪代码）

```python
def solve(sensitivity, budget_avg_bits, eps_ppl,
          tensor_sizes, layers, components):
    """
    sensitivity: dict[layer][component][bit] = normalized MSE
    budget_avg_bits: float, 平均位宽预算（如 5.0）
    eps_ppl: float, PPL drop tolerance（如 0.02）
    tensor_sizes: dict[(layer, component)] = bytes of FP16 tensor
    layers: list of layer indices
    components: ["W", "A", "KV"]

    Returns: dict[(layer, component)] = bits ∈ {2, 4, 8}
    """
    # 1. 初始化全 8-bit
    config = {(l, c): 8 for l in layers for c in components}

    # 2. 列出所有降位宽 swap 候选
    candidates = []
    for l in layers:
        for c in components:
            candidates.append((l, c, 8, 4))
            candidates.append((l, c, 4, 2))

    # 3. 按 score 排序：单位 sensitivity 增加换多少 bit 节省
    def score(swap):
        l, c, b_old, b_new = swap
        bit_save = (b_old - b_new) * tensor_sizes[(l, c)]
        sens_increase = (sensitivity[l][c][b_new]
                       - sensitivity[l][c][b_old])
        return bit_save / max(sens_increase, 1e-6)

    candidates.sort(key=score, reverse=True)

    # 4. greedy apply
    for swap in candidates:
        l, c, b_old, b_new = swap
        if config[(l, c)] != b_old:
            continue   # 已经被前面的 swap 改过了
        new_config = config.copy()
        new_config[(l, c)] = b_new
        if effective_avg_bits(new_config, tensor_sizes) > budget_avg_bits:
            continue
        if predicted_ppl_drop(new_config, sensitivity) > eps_ppl:
            continue
        config = new_config

    return config
```

---

## 关键设计决策

### 1. PPL drop 预测函数

**Phase 1 用线性近似**：

```python
def predicted_ppl_drop(config, sensitivity):
    return sum(sensitivity[l][c][config[(l, c)]]
               for (l, c) in config)
```

线性可加是简化假设，实际上层间有 propagation。Phase 2 升级为 second-order 或学习一个小模型。

### 2. Effective bits 计算

```python
def effective_avg_bits(config, tensor_sizes):
    total = sum(config[(l, c)] * tensor_sizes[(l, c)]
                for (l, c) in config)
    full = sum(tensor_sizes[(l, c)] for (l, c) in config)
    return total / full
```

注意 tensor_sizes 是 **FP16 时的 size**（不是量化后），保证 effective bits 物理意义清晰。

### 3. Greedy 局部最优风险

Greedy 可能错过全局最优。**Phase 1 应对**：
- 加随机 restart（多次随机扰动初值，取最好）
- 不引入太复杂的 search（保持 v1 简单）

**Phase 2 升级**：
- Simulated annealing
- Dynamic programming（状态空间 = layer × bit, 但 components 维度高）
- ILP solver（精确但慢）

---

## 单元测试用例（W10 必写）

```python
# test_solver.py
def test_budget_16_returns_all_8bit():
    """budget=16 时退化为全 8-bit"""
    config = solve(mock_sens, budget_avg_bits=16, eps_ppl=1.0, ...)
    assert all(v == 8 for v in config.values())

def test_budget_2_returns_all_2bit():
    """budget=2 + 大 eps 退化为全 2-bit"""
    config = solve(mock_sens, budget_avg_bits=2, eps_ppl=10.0, ...)
    assert all(v == 2 for v in config.values())

def test_eps_zero_keeps_all_8bit():
    """eps=0 时无法降位宽"""
    config = solve(mock_sens, budget_avg_bits=4, eps_ppl=0.0, ...)
    assert all(v == 8 for v in config.values())

def test_critical_layer_keeps_higher_bits():
    """sensitivity 大的层应保留高位宽"""
    sens = {
        0: {"W": {2: 100, 4: 10, 8: 1}},   # very sensitive
        1: {"W": {2: 1, 4: 0.1, 8: 0.01}}, # not sensitive
    }
    config = solve(sens, budget_avg_bits=5, eps_ppl=2, ...)
    assert config[(0, "W")] >= config[(1, "W")]

def test_effective_bits_within_budget():
    """输出 config 的 effective bits 必须 ≤ budget"""
    config = solve(mock_sens, budget_avg_bits=5, eps_ppl=2, ...)
    assert effective_avg_bits(config, mock_sizes) <= 5.0
```

---

## 已知风险

| 风险 | 应对 |
|---|---|
| Greedy 局部最优 | 加 random restart，取多次结果最好的 |
| sensitivity 表稀疏（某 bit level 缺失）| solver 容忍缺失，跳过该 bit option |
| 线性 PPL 预测偏差大 | M3.2 端到端验证时记下偏差，Phase 2 升级 |
| Lagrangian 系数难调 | Phase 1 用预算硬约束 + greedy（不显式拉格朗日乘子）|

---

## 与 Phase 2 的衔接

Phase 2 需要做的扩展：
1. 替换 greedy 为 simulated annealing
2. PPL drop 预测换成学习模型（小 MLP）
3. 扩到 3 模型联合 calibration（不只是 Qwen2-7B）
4. 加 effective_bits 扫描的 Pareto 主图（论文核心 figure）
