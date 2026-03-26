import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Tuple, List, Optional
import matplotlib
from matplotlib import font_manager

# 设置中文字体支持
def setup_chinese_font():
    """检测并设置系统中可用的中文字体"""
    # 常见的中文字体名称列表
    chinese_fonts = [
        'SimHei', 'SimSun', 'Microsoft YaHei', 'Arial Unicode MS',
        'Noto Sans CJK SC', 'Noto Sans CJK TC', 'Noto Sans CJK JP',
        'PingFang SC', 'PingFang TC', 'Heiti SC', 'Heiti TC',
        'STHeiti', 'STSong', 'WenQuanYi Micro Hei', 'WenQuanYi Zen Hei',
        'Source Han Sans SC', 'Source Han Sans TC'
    ]
    
    # 获取系统中所有可用字体
    available_fonts = set(f.name for f in font_manager.fontManager.ttflist)
    
    # 找到第一个可用的中文字体
    chinese_font = None
    for font in chinese_fonts:
        if font in available_fonts:
            chinese_font = font
            break
    
    if chinese_font:
        plt.rcParams['font.family'] = ['sans-serif']
        plt.rcParams['font.sans-serif'] = [chinese_font] + plt.rcParams['font.sans-serif']
        print(f"使用字体: {chinese_font}")
    else:
        # 如果没有找到中文字体，使用英文标签
        print("警告: 未找到中文字体，将使用英文标签")
        return False
    
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    return True

# 初始化字体设置
HAS_CHINESE_FONT = setup_chinese_font()

# 如果无中文字体，定义英文替代标签
LABELS = {
    'iteration': 'Iteration' if not HAS_CHINESE_FONT else '迭代次数',
    'residual': '|f(x)|' if not HAS_CHINESE_FONT else '残差 |f(x)|',
    'residual_log': '|f(x)| (log scale)' if not HAS_CHINESE_FONT else '残差 |f(x)| (对数尺度)',
    'linear_scale': 'Linear Scale' if not HAS_CHINESE_FONT else '线性坐标',
    'log_scale': 'Log Scale' if not HAS_CHINESE_FONT else '对数坐标',
    'residual_curve': 'Residual Curve' if not HAS_CHINESE_FONT else '残差曲线',
    'newton_method': 'Newton' if not HAS_CHINESE_FONT else '牛顿法',
    'bisection_method': 'Bisection' if not HAS_CHINESE_FONT else '二分法',
    'convergence_analysis': 'Convergence Analysis: f(x) = e^x - 5x' if not HAS_CHINESE_FONT else '非线性方程求解收敛分析: f(x) = e^x - 5x',
    'converged': 'Converged' if not HAS_CHINESE_FONT else '已收敛',
    'not_converged': 'Not Converged' if not HAS_CHINESE_FONT else '未收敛',
    'root_approx': 'Root ≈' if not HAS_CHINESE_FONT else '根 ≈',
    'function_plot': 'Function Plot: f(x) = e^x - 5x' if not HAS_CHINESE_FONT else '函数 f(x) = e^x - 5x 的图像',
    'switch_to_bisection': 'Switch to Bisection' if not HAS_CHINESE_FONT else '切换到二分法',
}


def newton_raphson_with_fallback(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    tol: float = 1e-10,
    max_iter: int = 100,
    derivative_threshold: float = 1e-12,
    bisection_interval: Optional[Tuple[float, float]] = None
) -> dict:
    """
    牛顿迭代法求解非线性方程，具备收敛性保障机制
    
    当导数趋近于零时，自动切换到二分法继续求解
    
    Parameters:
    -----------
    f : 目标函数 f(x)
    df : 导数函数 f'(x)
    x0 : 初始猜测值
    tol : 收敛容差
    max_iter : 最大迭代次数
    derivative_threshold : 导数阈值，低于此值视为接近零
    bisection_interval : 二分法区间 (a, b)，用于牛顿法失败时回退
    
    Returns:
    --------
    dict : 包含根、迭代历史、收敛曲线数据等
    """
    
    x = x0
    residuals = []  # 残差值列表
    iterations = []  # 迭代次数
    methods = []  # 记录使用的算法
    
    print(f"{'='*60}")
    print(f"开始求解非线性方程: f(x) = e^x - 5x")
    print(f"初始猜测值: x0 = {x0}")
    print(f"收敛容差: tol = {tol}")
    print(f"{'='*60}\n")
    
    print(f"{'迭代次数':<10}{'当前x值':<20}{'残差|f(x)|':<20}{'方法':<10}")
    print("-" * 60)
    
    current_method = "Newton"
    newton_failed = False
    
    for i in range(max_iter):
        fx = f(x)
        dfx = df(x)
        residual = abs(fx)
        
        residuals.append(residual)
        iterations.append(i)
        methods.append(current_method)
        
        print(f"{i:<10}{x:<20.12f}{residual:<20.12e}{current_method:<10}")
        
        # 检查收敛
        if residual < tol:
            print("-" * 60)
            print(f"\n✓ 收敛成功！")
            print(f"  根: x = {x:.12f}")
            print(f"  f(x) = {fx:.12e}")
            print(f"  总迭代次数: {i + 1}")
            print(f"  最终残差: {residual:.12e}")
            
            return {
                'root': x,
                'f_root': fx,
                'iterations': iterations,
                'residuals': residuals,
                'methods': methods,
                'converged': True,
                'total_iter': i + 1
            }
        
        # 牛顿迭代法
        if current_method == "Newton":
            if abs(dfx) < derivative_threshold:
                print(f"\n⚠ 警告: 导数接近零 (|f'({x:.6f})| = {abs(dfx):.2e})")
                print(f"  牛顿法可能不收敛，准备切换到二分法...")
                newton_failed = True
                
                # 切换到二分法
                if bisection_interval is not None:
                    current_method = "Bisection"
                    a, b = bisection_interval
                    # 确保区间有效
                    fa, fb = f(a), f(b)
                    if fa * fb > 0:
                        print(f"  错误: 二分法区间 [{a}, {b}] 不满足 f(a)*f(b) < 0")
                        print(f"  f({a}) = {fa:.6f}, f({b}) = {fb:.6f}")
                        return {
                            'root': x,
                            'f_root': fx,
                            'iterations': iterations,
                            'residuals': residuals,
                            'methods': methods,
                            'converged': False,
                            'total_iter': i + 1,
                            'error': '导数接近零且二分法区间无效'
                        }
                    x = (a + b) / 2
                    continue
                else:
                    print(f"  错误: 未提供二分法区间，无法继续")
                    return {
                        'root': x,
                        'f_root': fx,
                        'iterations': iterations,
                        'residuals': residuals,
                        'methods': methods,
                        'converged': False,
                        'total_iter': i + 1,
                        'error': '导数接近零且无备用二分法区间'
                    }
            
            # 牛顿迭代步
            x_new = x - fx / dfx
            x = x_new
            
        else:  # 二分法
            a, b = bisection_interval
            fa, fb = f(a), f(b)
            c = (a + b) / 2
            fc = f(c)
            
            if fa * fc < 0:
                bisection_interval = (a, c)
            else:
                bisection_interval = (c, b)
            
            x = c
    
    print("-" * 60)
    print(f"\n✗ 达到最大迭代次数，未收敛")
    print(f"  当前估计值: x = {x:.12f}")
    print(f"  f(x) = {f(x):.12e}")
    
    return {
        'root': x,
        'f_root': f(x),
        'iterations': iterations,
        'residuals': residuals,
        'methods': methods,
        'converged': False,
        'total_iter': max_iter,
        'error': '达到最大迭代次数'
    }


def plot_convergence(result: dict, save_path: Optional[str] = None):
    """
    绘制收敛曲线图
    
    Parameters:
    -----------
    result : newton_raphson_with_fallback 返回的结果字典
    save_path : 图片保存路径（可选）
    """
    iterations = result['iterations']
    residuals = result['residuals']
    methods = result['methods']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 图1: 残差随迭代次数的变化（线性坐标）
    ax1 = axes[0]
    colors = ['#2E86AB' if m == 'Newton' else '#A23B72' for m in methods]
    ax1.scatter(iterations, residuals, c=colors, s=80, zorder=3, edgecolors='white', linewidth=1.5)
    ax1.plot(iterations, residuals, 'k--', alpha=0.5, linewidth=1, zorder=2)
    
    # 标记方法切换点
    for i, (iter_num, method) in enumerate(zip(iterations, methods)):
        if i > 0 and methods[i] != methods[i-1]:
            ax1.axvline(x=iter_num, color='red', linestyle=':', alpha=0.7, linewidth=2, label='Method Switch')
            ax1.annotate(LABELS['switch_to_bisection'], xy=(iter_num, residuals[i]), 
                        xytext=(iter_num+1, residuals[i]*10),
                        fontsize=9, color='red',
                        arrowprops=dict(arrowstyle='->', color='red', alpha=0.7))
    
    ax1.set_xlabel(LABELS['iteration'], fontsize=12)
    ax1.set_ylabel(LABELS['residual'], fontsize=12)
    ax1.set_title(f"Convergence Curve ({LABELS['linear_scale']})" if not HAS_CHINESE_FONT else f"收敛曲线 ({LABELS['linear_scale']})", fontsize=14, fontweight='bold')
    ax1.set_yscale('linear')
    ax1.grid(True, alpha=0.3)
    ax1.legend([LABELS['residual_curve'], LABELS['newton_method'], LABELS['bisection_method']], loc='upper right')
    
    # 图2: 残差随迭代次数的变化（对数坐标）
    ax2 = axes[1]
    ax2.scatter(iterations, residuals, c=colors, s=80, zorder=3, edgecolors='white', linewidth=1.5)
    ax2.plot(iterations, residuals, 'k--', alpha=0.5, linewidth=1, zorder=2)
    
    # 标记方法切换点
    for i, (iter_num, method) in enumerate(zip(iterations, methods)):
        if i > 0 and methods[i] != methods[i-1]:
            ax2.axvline(x=iter_num, color='red', linestyle=':', alpha=0.7, linewidth=2)
            ax2.annotate(LABELS['switch_to_bisection'], xy=(iter_num, residuals[i]), 
                        xytext=(iter_num+1, residuals[i]*10),
                        fontsize=9, color='red',
                        arrowprops=dict(arrowstyle='->', color='red', alpha=0.7))
    
    ax2.set_xlabel(LABELS['iteration'], fontsize=12)
    ax2.set_ylabel(LABELS['residual_log'], fontsize=12)
    ax2.set_title(f"Convergence Curve ({LABELS['log_scale']})" if not HAS_CHINESE_FONT else f"收敛曲线 ({LABELS['log_scale']})", fontsize=14, fontweight='bold')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3, which='both')
    ax2.legend([LABELS['residual_curve'], LABELS['newton_method'], LABELS['bisection_method']], loc='upper right')
    
    # 添加收敛信息
    converged_text = f"✓ {LABELS['converged']}" if result['converged'] else f"✗ {LABELS['not_converged']}"
    title = f"{LABELS['convergence_analysis']}\n{converged_text}, {LABELS['root_approx']} {result['root']:.10f}"
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n收敛曲线图已保存至: {save_path}")
    
    plt.show()
    
    return fig, axes


def analyze_function(f: Callable[[float], float], x_range: Tuple[float, float] = (-2, 4)):
    """
    分析函数性质，帮助选择初始值和二分法区间
    """
    x = np.linspace(x_range[0], x_range[1], 1000)
    y = [f(xi) for xi in x]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, y, 'b-', linewidth=2, label='f(x) = e^x - 5x')
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
    ax.axvline(x=0, color='k', linestyle='-', linewidth=0.8)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('f(x)', fontsize=12)
    ax.set_title(LABELS['function_plot'], fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    
    # 标出根的大致位置
    roots_approx = [0.25, 2.5]  # 近似根位置
    for r in roots_approx:
        ax.axvline(x=r, color='r', linestyle='--', alpha=0.5)
        ax.annotate(f"{LABELS['root_approx']} {r}", xy=(r, 0), xytext=(r+0.2, 2 if r < 1 else -3),
                   fontsize=10, color='red')
    
    plt.tight_layout()
    plt.show()
    
    return fig, ax


def main():
    """主函数：求解 f(x) = e^x - 5x = 0"""
    
    # 定义函数和导数
    def f(x):
        return np.exp(x) - 5 * x
    
    def df(x):
        return np.exp(x) - 5
    
    print("=" * 70)
    print("非线性方程求解: f(x) = e^x - 5x = 0")
    print("=" * 70)
    
    # 首先分析函数图像
    print("\n【步骤1】函数图像分析...")
    analyze_function(f, x_range=(-1, 4))
    
    # 测试案例1: 正常收敛（初始值选择合适）
    print("\n" + "=" * 70)
    print("【测试案例1】牛顿法正常收敛")
    print("=" * 70)
    result1 = newton_raphson_with_fallback(
        f=f,
        df=df,
        x0=2.0,  # 初始猜测值
        tol=1e-12,
        max_iter=50
    )
    plot_convergence(result1, save_path="/Users/wahfung/Desktop/kimi/convergence_case1.png")
    
    # 测试案例2: 导数接近零的情况（需要切换到二分法）
    print("\n" + "=" * 70)
    print("【测试案例2】导数接近零，切换到二分法")
    print("=" * 70)
    print("注意: x = ln(5) ≈ 1.609 处导数为零（函数极小值点）")
    result2 = newton_raphson_with_fallback(
        f=f,
        df=df,
        x0=1.6,  # 接近导数为零的点
        tol=1e-10,
        max_iter=50,
        bisection_interval=(0, 3)  # 提供二分法备用区间
    )
    plot_convergence(result2, save_path="/Users/wahfung/Desktop/kimi/convergence_case2.png")
    
    # 测试案例3: 求另一个根
    print("\n" + "=" * 70)
    print("【测试案例3】求另一个根（较小值）")
    print("=" * 70)
    result3 = newton_raphson_with_fallback(
        f=f,
        df=df,
        x0=0.5,
        tol=1e-12,
        max_iter=50
    )
    plot_convergence(result3, save_path="/Users/wahfung/Desktop/kimi/convergence_case3.png")
    
    # 汇总结果
    print("\n" + "=" * 70)
    print("【结果汇总】")
    print("=" * 70)
    print(f"方程 f(x) = e^x - 5x = 0 有两个实数根:")
    print(f"  根1: x = {result1['root']:.12f} (较大值)")
    print(f"  根2: x = {result3['root']:.12f} (较小值)")
    print(f"\n验证:")
    print(f"  f({result1['root']:.12f}) = {f(result1['root']):.2e}")
    print(f"  f({result3['root']:.12f}) = {f(result3['root']):.2e}")
    print("=" * 70)


if __name__ == "__main__":
    main()
