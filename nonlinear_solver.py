import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Callable
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'Heiti TC', 'STHeiti', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False


class NonlinearSolver:
    """非线性方程求解器，支持牛顿迭代法和二分法"""
    
    def __init__(self, tolerance: float = 1e-10, max_iterations: int = 100):
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.residuals: List[float] = []
        self.iterations: List[int] = []
        self.method_used: str = ""
        
    def f(self, x: float) -> float:
        return np.exp(x) - 5 * x
    
    def df(self, x: float) -> float:
        return np.exp(x) - 5
    
    def newton_raphson(self, x0: float, verbose: bool = True) -> Tuple[float, bool, int]:
        """
        牛顿迭代法求解 f(x) = e^x - 5x = 0
        
        参数:
            x0: 初始猜测值
            verbose: 是否打印每步迭代信息
            
        返回:
            root: 求得的根
            converged: 是否收敛
            iterations: 迭代次数
        """
        self.residuals = []
        self.iterations = []
        self.method_used = "Newton-Raphson"
        
        x = x0
        
        if verbose:
            print("\n" + "="*60)
            print("牛顿迭代法 (Newton-Raphson Method)")
            print("="*60)
            print(f"{'迭代':<8} {'x值':<20} {'f(x)':<20} {'残差':<20}")
            print("-"*60)
        
        for i in range(self.max_iterations):
            fx = self.f(x)
            dfx = self.df(x)
            
            residual = abs(fx)
            self.residuals.append(residual)
            self.iterations.append(i + 1)
            
            if verbose:
                print(f"{i+1:<8} {x:<20.12f} {fx:<20.12e} {residual:<20.12e}")
            
            if residual < self.tolerance:
                if verbose:
                    print("-"*60)
                    print(f"收敛! 根 = {x:.12f}")
                    print(f"迭代次数: {i+1}")
                return x, True, i + 1
            
            if abs(dfx) < 1e-14:
                if verbose:
                    print("-"*60)
                    print(f"警告: 导数趋近于零 (df(x) = {dfx:.2e})")
                    print("牛顿迭代法可能不收敛，切换到二分法...")
                return x, False, i + 1
            
            x_new = x - fx / dfx
            
            if abs(x_new - x) < self.tolerance:
                if verbose:
                    print("-"*60)
                    print(f"收敛! 根 = {x_new:.12f}")
                    print(f"迭代次数: {i+1}")
                return x_new, True, i + 1
            
            x = x_new
        
        if verbose:
            print("-"*60)
            print(f"警告: 达到最大迭代次数 {self.max_iterations}")
        return x, False, self.max_iterations
    
    def bisection(self, a: float, b: float, verbose: bool = True) -> Tuple[float, bool, int]:
        """
        二分法求解 f(x) = e^x - 5x = 0
        
        参数:
            a: 区间左端点
            b: 区间右端点
            verbose: 是否打印每步迭代信息
            
        返回:
            root: 求得的根
            converged: 是否收敛
            iterations: 迭代次数
        """
        self.residuals = []
        self.iterations = []
        self.method_used = "Bisection"
        
        fa = self.f(a)
        fb = self.f(b)
        
        if fa * fb > 0:
            if verbose:
                print(f"错误: f({a}) = {fa:.6f} 和 f({b}) = {fb:.6f} 同号")
                print("区间内可能没有根或有偶数个根")
            return (a + b) / 2, False, 0
        
        if verbose:
            print("\n" + "="*60)
            print("二分法 (Bisection Method)")
            print("="*60)
            print(f"初始区间: [{a}, {b}]")
            print(f"f({a}) = {fa:.6e}, f({b}) = {fb:.6e}")
            print("-"*60)
            print(f"{'迭代':<8} {'区间中点':<20} {'f(x)':<20} {'残差':<20}")
            print("-"*60)
        
        for i in range(self.max_iterations):
            c = (a + b) / 2
            fc = self.f(c)
            residual = abs(fc)
            
            self.residuals.append(residual)
            self.iterations.append(i + 1)
            
            if verbose:
                print(f"{i+1:<8} {c:<20.12f} {fc:<20.12e} {residual:<20.12e}")
            
            if residual < self.tolerance:
                if verbose:
                    print("-"*60)
                    print(f"收敛! 根 = {c:.12f}")
                    print(f"迭代次数: {i+1}")
                return c, True, i + 1
            
            if (b - a) / 2 < self.tolerance:
                if verbose:
                    print("-"*60)
                    print(f"收敛! 根 = {c:.12f}")
                    print(f"迭代次数: {i+1}")
                return c, True, i + 1
            
            if fa * fc < 0:
                b = c
                fb = fc
            else:
                a = c
                fa = fc
        
        if verbose:
            print("-"*60)
            print(f"警告: 达到最大迭代次数 {self.max_iterations}")
        return (a + b) / 2, False, self.max_iterations
    
    def solve(self, x0: float = 0.5, a: float = 0, b: float = 3, 
              verbose: bool = True) -> Tuple[float, bool, str]:
        """
        智能求解：优先使用牛顿迭代法，若不收敛则切换到二分法
        
        参数:
            x0: 牛顿迭代法初始猜测值
            a: 二分法区间左端点（备用）
            b: 二分法区间右端点（备用）
            verbose: 是否打印详细信息
            
        返回:
            root: 求得的根
            converged: 是否收敛
            method: 使用的方法
        """
        if verbose:
            print("\n" + "#"*60)
            print("# 非线性方程求解: f(x) = e^x - 5x = 0")
            print("#"*60)
        
        root, converged, iters = self.newton_raphson(x0, verbose)
        
        if not converged:
            if verbose:
                print("\n切换到二分法...")
            root, converged, iters = self.bisection(a, b, verbose)
        
        return root, converged, self.method_used
    
    def find_all_roots(self, intervals: List[Tuple[float, float]], 
                       verbose: bool = True) -> List[Tuple[float, int]]:
        """
        查找所有根
        
        参数:
            intervals: 区间列表，每个区间可能包含一个根
            verbose: 是否打印详细信息
            
        返回:
            roots: 根列表，每个元素为 (根值, 迭代次数)
        """
        roots = []
        
        if verbose:
            print("\n" + "#"*60)
            print("# 查找方程 f(x) = e^x - 5x 的所有根")
            print("#"*60)
        
        for i, (a, b) in enumerate(intervals):
            if verbose:
                print(f"\n--- 区间 {i+1}: [{a}, {b}] ---")
            
            root, converged, iters = self.bisection(a, b, verbose)
            
            if converged:
                roots.append((root, iters))
        
        if verbose:
            print("\n" + "="*60)
            print("所有根汇总:")
            print("="*60)
            for i, (root, iters) in enumerate(roots):
                print(f"根 {i+1}: x = {root:.12f} (迭代 {iters} 次)")
        
        return roots
    
    def plot_convergence(self, save_path: Optional[str] = None, show: bool = True):
        """
        绘制收敛曲线图
        
        参数:
            save_path: 图片保存路径（可选）
            show: 是否显示图片
        """
        if not self.residuals:
            print("没有可用的收敛数据，请先运行求解器")
            return
        
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 1, 1)
        plt.semilogy(self.iterations, self.residuals, 'b-o', linewidth=2, markersize=6)
        plt.xlabel('迭代次数', fontsize=12)
        plt.ylabel('残差 |f(x)| (对数尺度)', fontsize=12)
        plt.title(f'收敛曲线 - {self.method_used} 方法', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.axhline(y=self.tolerance, color='r', linestyle='--', 
                   label=f'收敛阈值 ({self.tolerance:.0e})')
        plt.legend(fontsize=10)
        
        for i, (it, res) in enumerate(zip(self.iterations, self.residuals)):
            if i % max(1, len(self.iterations) // 10) == 0:
                plt.annotate(f'{res:.2e}', (it, res), textcoords="offset points",
                           xytext=(0, 10), ha='center', fontsize=8)
        
        plt.subplot(2, 1, 2)
        plt.plot(self.iterations, self.residuals, 'g-s', linewidth=2, markersize=6)
        plt.xlabel('迭代次数', fontsize=12)
        plt.ylabel('残差 |f(x)| (线性尺度)', fontsize=12)
        plt.title('残差变化 (线性尺度)', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.axhline(y=self.tolerance, color='r', linestyle='--',
                   label=f'收敛阈值 ({self.tolerance:.0e})')
        plt.legend(fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n收敛曲线图已保存至: {save_path}")
        
        if show:
            plt.show()
    
    def plot_function(self, x_range: Tuple[float, float] = (-2, 3), 
                      roots: Optional[List[float]] = None,
                      save_path: Optional[str] = None, show: bool = True):
        """
        绘制函数图像
        
        参数:
            x_range: x轴范围
            roots: 已知根列表（可选）
            save_path: 图片保存路径（可选）
            show: 是否显示图片
        """
        x = np.linspace(x_range[0], x_range[1], 500)
        y = [self.f(xi) for xi in x]
        
        plt.figure(figsize=(12, 6))
        plt.plot(x, y, 'b-', linewidth=2, label='f(x) = e^x - 5x')
        plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        plt.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
        
        if roots:
            for i, root in enumerate(roots):
                plt.plot(root, 0, 'ro', markersize=10, label=f'根 {i+1}: x={root:.4f}')
        
        plt.xlabel('x', fontsize=12)
        plt.ylabel('f(x)', fontsize=12)
        plt.title('函数图像: f(x) = e^x - 5x', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n函数图像已保存至: {save_path}")
        
        if show:
            plt.show()


def demo():
    """演示非线性方程求解"""
    
    solver = NonlinearSolver(tolerance=1e-10, max_iterations=100)
    
    print("\n" + "="*70)
    print(" 非线性方程求解演示")
    print(" 方程: f(x) = e^x - 5x = 0")
    print("="*70)
    
    print("\n【第一部分】使用牛顿迭代法求解")
    root1, conv1, method1 = solver.solve(x0=0.5, verbose=True)
    solver.plot_convergence(save_path='convergence_newton.png', show=False)
    
    print("\n【第二部分】查找所有根")
    intervals = [(-1, 1), (1, 3)]
    roots = solver.find_all_roots(intervals, verbose=True)
    
    all_roots = [r[0] for r in roots]
    solver.plot_function(x_range=(-2, 3), roots=all_roots, 
                        save_path='function_plot.png', show=False)
    
    print("\n【第三部分】测试导数趋近零的情况")
    solver2 = NonlinearSolver(tolerance=1e-10, max_iterations=100)
    root3, conv3, method3 = solver2.solve(x0=2.5, a=1, b=3, verbose=True)
    solver2.plot_convergence(save_path='convergence_fallback.png', show=False)
    
    print("\n" + "="*70)
    print(" 求解完成!")
    print("="*70)
    print(f"\n生成的图像文件:")
    print("  1. convergence_newton.png - 牛顿迭代法收敛曲线")
    print("  2. function_plot.png - 函数图像及根的位置")
    print("  3. convergence_fallback.png - 切换方法后的收敛曲线")
    
    return solver


if __name__ == "__main__":
    solver = demo()
