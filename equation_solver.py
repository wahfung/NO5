import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from typing import Tuple, List, Callable

class EquationSolver:
    """
    非线性方程求解器 - 牛顿迭代法与二分法切换
    针对方程 f(x) = e^x - 5x = 0
    """
    
    def __init__(self, tolerance: float = 1e-10, max_iterations: int = 100):
        """
        初始化求解器参数
        :param tolerance: 收敛容差
        :param max_iterations: 最大迭代次数
        """
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.residuals: List[float] = []
        self.iteration_count = 0
        self.method_used = ""
        
    @staticmethod
    def f(x: float) -> float:
        """目标函数 f(x) = e^x - 5x"""
        return np.exp(x) - 5 * x
    
    @staticmethod
    def f_prime(x: float) -> float:
        """目标函数的一阶导数 f'(x) = e^x - 5"""
        return np.exp(x) - 5
    
    def newton_raphson(self, x0: float) -> Tuple[float, bool]:
        """
        牛顿迭代法求解
        :param x0: 初始猜测值
        :return: (根, 是否收敛)
        """
        self.residuals = []
        self.iteration_count = 0
        x = x0
        
        for i in range(self.max_iterations):
            self.iteration_count = i + 1
            fx = self.f(x)
            residual = abs(fx)
            self.residuals.append(residual)
            
            # 检查收敛
            if residual < self.tolerance:
                self.method_used = "牛顿迭代法"
                return x, True
            
            # 计算导数
            fpx = self.f_prime(x)
            
            # 检查导数是否趋近于零，可能导致发散
            if abs(fpx) < 1e-6:
                print(f"警告：在第 {i+1} 次迭代时导数趋近于零 ({fpx:.6e})，切换到二分法")
                return x, False
            
            # 牛顿迭代更新
            x_new = x - fx / fpx
            
            # 检查是否发散
            if abs(x_new - x) > 1e10:
                print(f"警告：牛顿迭代法发散，切换到二分法")
                return x, False
            
            x = x_new
        
        return x, False
    
    def bisection_method(self, a: float, b: float) -> Tuple[float, bool]:
        """
        二分法求解（作为牛顿法的后备方案）
        :param a: 区间左端点
        :param b: 区间右端点
        :return: (根, 是否收敛)
        """
        self.residuals = []
        self.iteration_count = 0
        
        # 检查区间是否有效
        if self.f(a) * self.f(b) >= 0:
            print("错误：二分法区间端点函数值符号相同")
            return (a + b) / 2, False
        
        for i in range(self.max_iterations):
            self.iteration_count = i + 1
            c = (a + b) / 2
            fc = self.f(c)
            residual = abs(fc)
            self.residuals.append(residual)
            
            # 检查收敛
            if residual < self.tolerance or (b - a) / 2 < self.tolerance:
                self.method_used = "二分法"
                return c, True
            
            # 更新区间
            if self.f(a) * fc < 0:
                b = c
            else:
                a = c
        
        return (a + b) / 2, False
    
    def solve(self, x0: float, a: float = 0.1, b: float = 3.0) -> Tuple[float, bool]:
        """
        主求解函数：先尝试牛顿法，失败则切换到二分法
        :param x0: 牛顿法初始猜测值
        :param a: 二分法区间左端点
        :param b: 二分法区间右端点
        :return: (根, 是否收敛)
        """
        print(f"尝试牛顿迭代法，初始值 x0 = {x0}")
        root, converged = self.newton_raphson(x0)
        
        if not converged:
            print(f"牛顿法未收敛，尝试二分法，区间 [{a}, {b}]")
            root, converged = self.bisection_method(a, b)
        
        return root, converged
    
    def print_iteration_info(self) -> None:
        """打印迭代信息"""
        print(f"\n求解方法：{self.method_used}")
        print(f"迭代次数：{self.iteration_count}")
        print(f"最终残差：{self.residuals[-1]:.2e}" if self.residuals else "无残差数据")
        
        print("\n迭代残差表：")
        print("-" * 30)
        print(f"{'迭代次数':<10} {'残差值':<20}")
        print("-" * 30)
        for i, res in enumerate(self.residuals, 1):
            print(f"{i:<10} {res:<20.10e}")
        print("-" * 30)
    
    def plot_convergence(self, save_path: str = "convergence_plot.png") -> None:
        """
        绘制收敛曲线图
        :param save_path: 图片保存路径
        """
        if not self.residuals:
            print("无残差数据可绘图")
            return
        
        plt.figure(figsize=(10, 6))
        iterations = range(1, len(self.residuals) + 1)
        
        # 半对数坐标图
        plt.semilogy(iterations, self.residuals, 'b-o', linewidth=2, markersize=6)
        
        plt.grid(True, which="both", ls="-", alpha=0.3)
        plt.xlabel("迭代次数", fontsize=12)
        plt.ylabel("残差 |f(x)| (对数刻度)", fontsize=12)
        plt.title(f"收敛曲线 ({self.method_used})", fontsize=14, fontweight="bold")
        
        # 添加收敛容差线
        plt.axhline(y=self.tolerance, color='r', linestyle='--', alpha=0.7, 
                    label=f'容差 = {self.tolerance:.1e}')
        
        # 添加文本信息
        info_text = f"迭代次数: {self.iteration_count}\n最终残差: {self.residuals[-1]:.2e}"
        plt.text(0.02, 0.95, info_text, transform=plt.gca().transAxes, 
                 bbox=dict(facecolor='white', alpha=0.8), verticalalignment='top')
        
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"\n收敛曲线图已保存至: {save_path}")
        plt.close()  # 关闭图像释放资源


def demo_solver():
    """演示求解器的使用"""
    # 创建求解器实例
    solver = EquationSolver(tolerance=1e-12, max_iterations=50)
    
    # 尝试不同的初始值
    initial_guesses = [0.1, 2.0, 4.0]
    
    for x0 in initial_guesses:
        print(f"\n{'='*60}")
        print(f"求解 f(x) = e^x - 5x = 0，初始值 x0 = {x0}")
        print('='*60)
        
        root, converged = solver.solve(x0, a=0.1, b=3.0)
        
        if converged:
            print(f"成功找到根: x = {root:.12f}")
            print(f"验证: f(x) = {solver.f(root):.2e}")
            solver.print_iteration_info()
            solver.plot_convergence(f"convergence_x0_{x0}.png")
        else:
            print("求解失败")
    
    # 演示导数为零的情况（可能导致牛顿法失败）
    print(f"\n{'='*60}")
    print("演示：导数为零的特殊情况")
    print('='*60)
    critical_x = np.log(5)  # f'(x) = 0 的点
    print(f"导数 f'(x) = 0 的点: x = ln(5) = {critical_x:.6f}")
    print(f"在该点的函数值 f(x) = {solver.f(critical_x):.6f}")
    
    # 尝试在临界点附近求解（可能导致牛顿法遇到困难）
    x0_near_critical = critical_x + 0.01
    print(f"\n在临界点附近求解，x0 = {x0_near_critical:.6f}")
    # 使用两个不同区间来找到两个不同的根
    print("寻找较小的根 (区间 [0.1, 1.0]):")
    root, converged = solver.solve(x0_near_critical, a=0.1, b=1.0)
    if converged:
        print(f"成功找到根: x = {root:.12f}")
        print(f"验证: f(x) = {solver.f(root):.2e}")
        solver.print_iteration_info()
        solver.plot_convergence("convergence_critical_root1.png")
    
    print("\n寻找较大的根 (区间 [2.0, 3.0]):")
    root, converged = solver.solve(x0_near_critical, a=2.0, b=3.0)
    if converged:
        print(f"成功找到根: x = {root:.12f}")
        print(f"验证: f(x) = {solver.f(root):.2e}")
        solver.print_iteration_info()
        solver.plot_convergence("convergence_critical_root2.png")


if __name__ == "__main__":
    demo_solver()
