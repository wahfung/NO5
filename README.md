# 非线性方程求解器 - Newton-Raphson算法实现

## 项目简介

本项目实现了一个用于求解非线性方程 f(x) = e^x - 5x = 0 的Python数学计算模块，重点关注算法的收敛性和鲁棒性。

## 核心功能

### 1. 求解算法
- **牛顿迭代法（Newton-Raphson）**：快速收敛的迭代方法，通常5-8次迭代即可达到1e-12精度
- **二分法（Bisection Method）**：作为牛顿法的后备方案，确保求解稳定性
- **智能切换机制**：当牛顿法遇到导数趋近于零或发散时，自动切换到二分法

### 2. 方程信息
- 目标函数：f(x) = e^x - 5x
- 一阶导数：f'(x) = e^x - 5
- 方程有两个实根：
  - 较小根：x₁ ≈ 0.259171
  - 较大根：x₂ ≈ 2.542641

## 项目结构

```
NO5/
├── equation_solver.py      # 主求解器模块
├── convergence_*.png       # 收敛曲线图（自动生成）
└── README.md               # 本文档
```

## 快速开始

### 环境依赖
- Python 3.8+
- NumPy 2.0+
- Matplotlib 3.9+

### 安装依赖
```bash
pip install numpy matplotlib --user
```

### 使用示例

```python
from equation_solver import EquationSolver

# 创建求解器实例
solver = EquationSolver(tolerance=1e-12, max_iterations=50)

# 求解方程
root, converged = solver.solve(x0=2.0, a=0.1, b=3.0)

if converged:
    print(f"找到根: x = {root:.12f}")
    # 打印迭代残差表
    solver.print_iteration_info()
    # 生成收敛曲线图
    solver.plot_convergence("convergence_plot.png")
```

### 直接运行演示
```bash
cd NO5
python equation_solver.py
```

## API 文档

### EquationSolver 类

#### 构造函数
```python
EquationSolver(tolerance: float = 1e-10, max_iterations: int = 100)
```
- `tolerance`: 收敛容差，默认1e-10
- `max_iterations`: 最大迭代次数，默认100

#### 主要方法

| 方法 | 说明 | 参数 | 返回值 |
|------|------|------|--------|
| `solve(x0, a, b)` | 主求解函数（先牛顿法，失败转二分法） | `x0`: 初始猜测值<br>`a`: 二分法区间左端点<br>`b`: 二分法区间右端点 | `(root, converged)` |
| `newton_raphson(x0)` | 牛顿迭代法 | `x0`: 初始猜测值 | `(root, converged)` |
| `bisection_method(a, b)` | 二分法 | `a`, `b`: 区间端点 | `(root, converged)` |
| `print_iteration_info()` | 打印迭代信息和残差表 | - | None |
| `plot_convergence(path)` | 生成收敛曲线图 | `path`: 图片保存路径 | None |

## 算法性能

### 牛顿迭代法收敛性

| 初始值 | 根 | 迭代次数 | 最终残差 |
|--------|----|----------|----------|
| 0.1 | 0.259171 | 5 | 2.22e-16 |
| 2.0 | 2.542641 | 7 | 3.38e-14 |
| 4.0 | 2.542641 | 8 | 1.78e-15 |

### 二分法收敛性
- 较小根：36次迭代，残差3.66e-14
- 较大根：40次迭代，残差5.97e-12

## 收敛曲线图示例

程序运行后会自动生成以下收敛曲线图片：

1. `convergence_x0_0.1.png` - 初始值0.1的牛顿法收敛曲线
2. `convergence_x0_2.0.png` - 初始值2.0的牛顿法收敛曲线  
3. `convergence_x0_4.0.png` - 初始值4.0的牛顿法收敛曲线
4. `convergence_critical_root1.png` - 临界点附近二分法求根1
5. `convergence_critical_root2.png` - 临界点附近二分法求根2

## 鲁棒性特性

1. **导数趋近于零处理**：在临界点x = ln(5) ≈ 1.6094附近自动降级
2. **发散检测**：检测迭代步长过大情况并切换算法
3. **最大迭代次数保护**：防止无限循环
4. **区间有效性验证**：二分法前检查函数值符号是否改变

## 运行演示

```
求解 f(x) = e^x - 5x = 0，初始值 x0 = 0.1
============================================================
尝试牛顿迭代法，初始值 x0 = 0.1
成功找到根: x = 0.259171101819
验证: f(x) = -2.22e-16

求解方法：牛顿迭代法
迭代次数：5
最终残差：2.22e-16

迭代残差表：
------------------------------
迭代次数       残差值                 
------------------------------
1          6.0517091808e-01    
2          1.4059350456e-02    
3          9.2860972167e-06    
4          4.0720760097e-12    
5          2.2204460493e-16    
------------------------------
```

## 许可证

MIT License
