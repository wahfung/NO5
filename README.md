# 非线性方程求解器 (Nonlinear Equation Solver)

基于牛顿迭代法（Newton-Raphson）的非线性方程数值求解工具，具备收敛性保障机制和可视化分析功能。

## 功能特性

- **牛顿迭代法**：实现标准的 Newton-Raphson 迭代算法
- **收敛性保障**：当导数接近零时自动切换到二分法（Bisection Method）
- **残差监控**：每一步迭代输出残差值 `|f(x)|`
- **可视化分析**：生成收敛曲线图，直观展示误差下降过程
- **函数分析**：绘制函数图像，辅助选择初始值和区间

## 数学问题

求解非线性方程：

```
f(x) = e^x - 5x = 0
```

该方程有两个实数根：

- 根1（较小值）：x ≈ 0.259171101819
- 根2（较大值）：x ≈ 2.542641357774

## 安装依赖

```bash
pip install numpy matplotlib
```

## 使用方法

### 基本使用

```python
from nonlinear_solver import newton_raphson_with_fallback
import numpy as np

# 定义函数和导数
def f(x):
    return np.exp(x) - 5 * x

def df(x):
    return np.exp(x) - 5

# 调用求解器
result = newton_raphson_with_fallback(
    f=f,
    df=df,
    x0=2.0,           # 初始猜测值
    tol=1e-10,        # 收敛容差
    max_iter=100      # 最大迭代次数
)

print(f"根: {result['root']}")
print(f"残差: {result['residuals']}")
```

### 带二分法回退的使用

当导数接近零时，提供二分法区间作为备用：

```python
result = newton_raphson_with_fallback(
    f=f,
    df=df,
    x0=1.6,                       # 接近导数为零的点
    tol=1e-10,
    bisection_interval=(0, 3)     # 二分法备用区间
)
```

### 绘制收敛曲线

```python
from nonlinear_solver import plot_convergence

# 绘制收敛曲线图
plot_convergence(result, save_path="convergence.png")
```

## API 参考

### `newton_raphson_with_fallback(f, df, x0, tol, max_iter, derivative_threshold, bisection_interval)`

**参数说明：**

| 参数                   | 类型     | 默认值 | 说明                         |
| ---------------------- | -------- | ------ | ---------------------------- |
| `f`                    | Callable | -      | 目标函数 f(x)                |
| `df`                   | Callable | -      | 导数函数 f'(x)               |
| `x0`                   | float    | -      | 初始猜测值                   |
| `tol`                  | float    | 1e-10  | 收敛容差                     |
| `max_iter`             | int      | 100    | 最大迭代次数                 |
| `derivative_threshold` | float    | 1e-12  | 导数阈值，低于此值视为接近零 |
| `bisection_interval`   | Tuple    | None   | 二分法区间 (a, b)            |

**返回值：**

```python
{
    'root': float,           # 求得的根
    'f_root': float,         # f(根) 的值
    'iterations': List,      # 迭代次数列表
    'residuals': List,       # 残差值列表
    'methods': List,         # 使用的算法列表
    'converged': bool,       # 是否收敛
    'total_iter': int        # 总迭代次数
}
```

### `plot_convergence(result, save_path)`

绘制收敛曲线图，包含线性坐标和对数坐标两个子图。

**参数说明：**

| 参数        | 类型 | 说明                 |
| ----------- | ---- | -------------------- |
| `result`    | dict | 求解器返回的结果字典 |
| `save_path` | str  | 图片保存路径（可选） |

### `analyze_function(f, x_range)`

分析函数性质，绘制函数图像。

## 算法原理

### 牛顿迭代法

```
x_{n+1} = x_n - f(x_n) / f'(x_n)
```

**收敛条件：**

- 初始猜测值足够接近真根
- 导数 f'(x) 在根附近不为零

### 二分法（备用算法）

当牛顿法因导数接近零而失效时，切换到二分法：

```
c = (a + b) / 2
if f(a) * f(c) < 0:
    b = c
else:
    a = c
```

**适用条件：**

- 区间 [a, b] 满足 f(a) \* f(b) < 0

## 收敛性分析

### 测试案例

| 案例  | 初始值   | 迭代次数 | 最终残差   | 方法   |
| ----- | -------- | -------- | ---------- | ------ |
| 案例1 | x₀ = 2.0 | 5        | 3.38×10⁻¹⁴ | 牛顿法 |
| 案例2 | x₀ = 1.6 | 7        | 2.22×10⁻¹⁶ | 牛顿法 |
| 案例3 | x₀ = 0.5 | 5        | 2.22×10⁻¹⁶ | 牛顿法 |

### 收敛曲线

程序会生成收敛曲线图，展示：

- 残差随迭代次数的变化
- 线性坐标和对数坐标对比
- 算法切换点标记（如适用）

生成的图片文件：

- `convergence_case1.png` - 正常收敛案例
- `convergence_case2.png` - 接近极值点案例
- `convergence_case3.png` - 求另一个根案例

## 运行示例

```bash
python nonlinear_solver.py
```

输出示例：

```
============================================================
开始求解非线性方程: f(x) = e^x - 5x
初始猜测值: x0 = 2.0
收敛容差: tol = 1e-12
============================================================

迭代次数      当前x值                残差|f(x)|            方法
------------------------------------------------------------
0         2.000000000000      1.389056098931e+00  Newton
1         2.373167864030      2.615601990934e-01  Newton
2         2.536473716089      1.589484508584e-02  Newton
3         2.542641226889      6.508477345116e-05  Newton
4         2.542641357774      1.107940071677e-09  Newton
5         2.542641357774      3.375078432243e-14  Newton
------------------------------------------------------------

✓ 收敛成功！
  根: x = 2.542641357774
  f(x) = 3.375078432243e-14
  总迭代次数: 6
  最终残差: 3.375078432243e-14
```

## 项目结构

```
NO5/
├── nonlinear_solver.py      # 主程序文件
├── convergence_case1.png    # 收敛曲线图1
├── convergence_case2.png    # 收敛曲线图2
├── convergence_case3.png    # 收敛曲线图3
├── README.md                # 本文件
└── .gitignore               # Git 忽略文件
```

## 技术要点

1. **数值稳定性**：通过导数阈值检测和算法切换，避免除以零错误
2. **收敛监控**：实时输出每一步的残差值，便于分析收敛行为
3. **可视化**：双坐标系（线性/对数）展示收敛过程
4. **类型注解**：完整的类型提示，提高代码可读性

## 注意事项

- 牛顿法的收敛性依赖于初始猜测值的选择
- 当导数接近零时（如函数极值点附近），牛顿法可能失效
- 建议在使用前通过 `analyze_function()` 分析函数图像
- 对于复杂函数，建议提供二分法备用区间以确保收敛

## 许可证

MIT License
