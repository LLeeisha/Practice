import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
from dataclasses import dataclass
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore') 


@dataclass
class DHParameter:
    """Параметры Денавита-Хартенберга"""
    alpha: float  # угол поворота вокруг оси X
    a: float      # расстояние по оси X
    d: float      # расстояние по оси Z
    theta: float  # угол поворота вокруг оси Z

class TransformMatrix:
    """Матрица преобразования"""
    
    @staticmethod
    def dh_transform(dh: DHParameter) -> np.ndarray:
        ct = np.cos(dh.theta)
        st = np.sin(dh.theta)
        ca = np.cos(dh.alpha)
        sa = np.sin(dh.alpha)
        
        return np.array([
            [ct, -st*ca,  st*sa, dh.a*ct],
            [st,  ct*ca, -ct*sa, dh.a*st],
            [0,      sa,     ca,     dh.d],
            [0,       0,      0,        1]
        ])

class RobotManipulator:
    
    def __init__(self):
        self.dh_params = [
            DHParameter(alpha=np.pi/2, a=0,    d=0.1,  theta=0),  # Joint 1
            DHParameter(alpha=0,       a=0.5,  d=0,    theta=0),  # Joint 2
            DHParameter(alpha=0,       a=0.4,  d=0,    theta=0),  # Joint 3
            DHParameter(alpha=np.pi/2, a=0,    d=0.1,  theta=0),  # Joint 4
            DHParameter(alpha=-np.pi/2,a=0,    d=0.1,  theta=0),  # Joint 5
            DHParameter(alpha=0,       a=0,    d=0.1,  theta=0)   # Joint 6
        ]
        
        # Ограничения суставов (в радианах)
        self.joint_limits = [
            (-np.pi, np.pi),           # Joint 1
            (-np.pi/2, np.pi/2),        # Joint 2
            (-np.pi/2, np.pi/2),        # Joint 3
            (-np.pi, np.pi),            # Joint 4
            (-np.pi/2, np.pi/2),        # Joint 5
            (-np.pi, np.pi)             # Joint 6
        ]
        
        self.max_joint_velocities = [2.0, 2.0, 2.0, 3.0, 3.0, 3.0]
        
    def forward_kinematics(self, joint_angles: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:

        if len(joint_angles) != len(self.dh_params):
            raise ValueError("Количество углов должно соответствовать количеству суставов")
        
        # Обновляем углы в параметрах DH
        transforms = []
        current_transform = np.eye(4)
        joint_transforms = [current_transform.copy()]
        
        for i, (dh, angle) in enumerate(zip(self.dh_params, joint_angles)):
            dh.theta = angle
            T = TransformMatrix.dh_transform(dh)
            current_transform = current_transform @ T
            joint_transforms.append(current_transform.copy())
            transforms.append(T)
        
        return current_transform, joint_transforms
    
    def get_joint_positions(self, joint_angles: np.ndarray) -> np.ndarray:
        """Получение позиций всех суставов для визуализации"""
        _, joint_transforms = self.forward_kinematics(joint_angles)
        positions = []
        for transform in joint_transforms:
            pos = transform[:3, 3]
            positions.append(pos)
        return np.array(positions)
    
    def inverse_kinematics(self, target_pos: np.ndarray, target_rot: Optional[np.ndarray] = None,
                          initial_guess: Optional[np.ndarray] = None, max_iterations=1000,
                          tolerance=1e-4) -> Optional[np.ndarray]:
        if initial_guess is None:
            current_angles = np.zeros(len(self.dh_params))
        else:
            current_angles = initial_guess.copy()
        
        if target_rot is None:
            target_rot = np.eye(3)
        
        best_error = float('inf')
        best_angles = current_angles.copy()
        
        for iteration in range(max_iterations):
            # Текущее положение и вращение
            current_transform, _ = self.forward_kinematics(current_angles)
            current_pos = current_transform[:3, 3]
            current_rot = current_transform[:3, :3]
            
            # Вычисление ошибки
            pos_error = target_pos - current_pos
            rot_error = self._orientation_error(current_rot, target_rot)
            
            error = np.concatenate([pos_error, rot_error])
            error_norm = np.linalg.norm(error)
            
            # Сохраняем лучшее решение
            if error_norm < best_error:
                best_error = error_norm
                best_angles = current_angles.copy()
            
            if error_norm < tolerance:
                return current_angles
            
            # Вычисление якобиана
            J = self._compute_jacobian(current_angles)
            J_inv = np.linalg.pinv(J, rcond=1e-3)
            
            # Обновление углов
            delta_theta = J_inv @ error * 0.5  # Уменьшаем шаг для стабильности
            current_angles = self._apply_joint_limits(current_angles + delta_theta)
        
        print(f"Обратная кинематика: достигнута ошибка {best_error:.6f}")
        return best_angles
    
    def _compute_jacobian(self, joint_angles: np.ndarray) -> np.ndarray:
        """Вычисление геометрического якобиана"""
        n = len(joint_angles)
        J = np.zeros((6, n))
        
        # Получаем преобразования для всех суставов
        _, joint_transforms = self.forward_kinematics(joint_angles)
        
        # Позиция концевика
        ee_pos = joint_transforms[-1][:3, 3]
        
        for i in range(n):
            # Ось вращения сустава i (ось Z в системе координат сустава)
            z_i = joint_transforms[i][:3, 2]
            
            # Позиция сустава i
            p_i = joint_transforms[i][:3, 3]
            
            # Линейная часть якобиана
            J_linear = np.cross(z_i, ee_pos - p_i)
            
            # Угловая часть якобиана
            J_angular = z_i
            
            J[:3, i] = J_linear
            J[3:, i] = J_angular
        
        return J
    
    def _orientation_error(self, R_current: np.ndarray, R_target: np.ndarray) -> np.ndarray:
        """Вычисление ошибки ориентации"""
        R_error = R_target @ R_current.T
        # Преобразование матрицы вращения в вектор угловой скорости
        trace = np.trace(R_error)
        if trace >= 3:
            return np.zeros(3)
        
        theta = np.arccos(np.clip((trace - 1) / 2, -1, 1))
        if theta < 1e-10:
            return np.zeros(3)
        
        skew = (R_error - R_error.T) / 2
        w = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
        w = w / np.linalg.norm(w) * theta
        
        return w
    
    def _apply_joint_limits(self, angles: np.ndarray) -> np.ndarray:
        """Применение ограничений суставов"""
        for i, (lower, upper) in enumerate(self.joint_limits):
            angles[i] = np.clip(angles[i], lower, upper)
        return angles


# ====================== ПИД-РЕГУЛЯТОР ======================

class PIDController:
    """ПИД-регулятор для управления суставами"""
    
    def __init__(self, kp: float, ki: float, kd: float, dt: float, output_limits: Optional[Tuple[float, float]] = None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.output_limits = output_limits
        
        self.reset()
    
    def reset(self):
        """Сброс состояния регулятора"""
        self.integral = 0
        self.previous_error = 0
        self.previous_output = 0
    
    def compute(self, setpoint: float, measurement: float) -> float:
        """Вычисление управляющего сигнала"""
        error = setpoint - measurement
        
        # Пропорциональная составляющая
        p_term = self.kp * error
        
        # Интегральная составляющая
        self.integral += error * self.dt
        i_term = self.ki * self.integral
        
        # Дифференциальная составляющая
        derivative = (error - self.previous_error) / self.dt
        d_term = self.kd * derivative
        
        # Суммарный выход
        output = p_term + i_term + d_term
        
        # Ограничение выхода
        if self.output_limits is not None:
            output = np.clip(output, self.output_limits[0], self.output_limits[1])
        
        self.previous_error = error
        self.previous_output = output
        
        return output


class JointPIDController:
    """Многоканальный ПИД-регулятор для всех суставов"""
    
    def __init__(self, n_joints: int, dt: float):
        self.n_joints = n_joints
        self.dt = dt
        
        # ПИД-параметры для каждого сустава
        self.pid_controllers = []
        for i in range(n_joints):
            pid = PIDController(kp=2.0, ki=0.1, kd=0.5, dt=dt, output_limits=(-2, 2))
            self.pid_controllers.append(pid)
    
    def reset(self):
        """Сброс всех регуляторов"""
        for pid in self.pid_controllers:
            pid.reset()
    
    def compute(self, setpoints: np.ndarray, measurements: np.ndarray) -> np.ndarray:
        """
        Вычисление управляющих сигналов для всех суставов
        """
        outputs = np.zeros(self.n_joints)
        for i in range(self.n_joints):
            outputs[i] = self.pid_controllers[i].compute(setpoints[i], measurements[i])
        return outputs


class RobotControlSystem:
    """Основная система управления манипулятором"""
    
    def __init__(self, robot: RobotManipulator, dt: float = 0.02):
        self.robot = robot
        self.dt = dt
        
        # ПИД-регулятор для суставов
        self.joint_controller = JointPIDController(len(robot.dh_params), dt)
        
        # Текущее состояние
        self.joint_angles = np.zeros(len(robot.dh_params))
        self.joint_velocities = np.zeros(len(robot.dh_params))
        
        # Желаемая траектория
        self.trajectory = []
        self.current_trajectory_index = 0
        
        # Логирование
        self.log = {
            'time': [],
            'joint_angles': [],
            'joint_velocities': [],
            'end_effector_pos': [],
            'desired_pos': [],
            'errors': []
        }
    
    def set_trajectory(self, trajectory: List[np.ndarray]):
        """Установка траектории движения"""
        self.trajectory = trajectory
        self.current_trajectory_index = 0
    
    def set_desired_pose(self, desired_angles: np.ndarray):
        """Установка желаемой позы"""
        self.trajectory = [desired_angles]
        self.current_trajectory_index = 0
    
    def update(self) -> bool:
        """
        Обновление состояния системы управления
        Возвращает: True если траектория завершена
        """
        if self.current_trajectory_index >= len(self.trajectory):
            return True
        
        # Текущее желаемое положение
        desired_angles = self.trajectory[self.current_trajectory_index]
        
        # Вычисление управляющего сигнала
        control_output = self.joint_controller.compute(desired_angles, self.joint_angles)
        
        # Обновление скоростей и углов
        self.joint_velocities += control_output * self.dt
        
        # Ограничение скорости
        for i in range(len(self.joint_velocities)):
            self.joint_velocities[i] = np.clip(
                self.joint_velocities[i],
                -self.robot.max_joint_velocities[i],
                self.robot.max_joint_velocities[i]
            )
        
        # Обновление углов
        self.joint_angles += self.joint_velocities * self.dt
        self.joint_angles = self.robot._apply_joint_limits(self.joint_angles)
        
        # Проверка достижения целевой точки
        error = np.linalg.norm(desired_angles - self.joint_angles)
        if error < 0.03:  # Порог 0.03 рад
            self.current_trajectory_index += 1
        
        # Логирование
        self._log_data(desired_angles, error)
        
        return False
    
    def _log_data(self, desired_angles: np.ndarray, error: float):
        """Логирование данных для анализа"""
        self.log['time'].append(len(self.log['time']) * self.dt)
        self.log['joint_angles'].append(self.joint_angles.copy())
        self.log['joint_velocities'].append(self.joint_velocities.copy())
        
        end_effector_pos, _ = self.robot.forward_kinematics(self.joint_angles)
        self.log['end_effector_pos'].append(end_effector_pos[:3, 3].copy())
        
        desired_transform, _ = self.robot.forward_kinematics(desired_angles)
        self.log['desired_pos'].append(desired_transform[:3, 3].copy())
        
        self.log['errors'].append(error)
    
    def run_complete_trajectory(self) -> dict:
        self.joint_controller.reset()
        self.log = {key: [] for key in self.log.keys()}
        
        steps = 0
        max_steps = 1000  # Предотвращаем бесконечный цикл
        
        while not self.update() and steps < max_steps:
            steps += 1
        
        return self.log
    
    def plot_results(self):
        fig = plt.figure(figsize=(16, 10))
        
        # Углы суставов
        ax1 = plt.subplot(2, 3, 1)
        time = self.log['time']
        joint_angles = np.array(self.log['joint_angles'])
        for i in range(joint_angles.shape[1]):
            ax1.plot(time, joint_angles[:, i], label=f'Joint {i+1}')
        ax1.set_xlabel('Время (с)')
        ax1.set_ylabel('Угол (рад)')
        ax1.set_title('Углы суставов')
        ax1.legend()
        ax1.grid(True)
        
        # Скорости суставов
        ax2 = plt.subplot(2, 3, 2)
        joint_vel = np.array(self.log['joint_velocities'])
        for i in range(joint_vel.shape[1]):
            ax2.plot(time, joint_vel[:, i], label=f'Joint {i+1}')
        ax2.set_xlabel('Время (с)')
        ax2.set_ylabel('Скорость (рад/с)')
        ax2.set_title('Скорости суставов')
        ax2.legend()
        ax2.grid(True)
        
        # Позиция концевика
        ax3 = plt.subplot(2, 3, 3)
        ee_pos = np.array(self.log['end_effector_pos'])
        desired_pos = np.array(self.log['desired_pos'])
        
        ax3.plot(time, ee_pos[:, 0], 'r-', label='X факт')
        ax3.plot(time, desired_pos[:, 0], 'r--', label='X желаемый')
        ax3.plot(time, ee_pos[:, 1], 'g-', label='Y факт')
        ax3.plot(time, desired_pos[:, 1], 'g--', label='Y желаемый')
        ax3.plot(time, ee_pos[:, 2], 'b-', label='Z факт')
        ax3.plot(time, desired_pos[:, 2], 'b--', label='Z желаемый')
        
        ax3.set_xlabel('Время (с)')
        ax3.set_ylabel('Позиция (м)')
        ax3.set_title('Позиция концевика')
        ax3.legend()
        ax3.grid(True)
        
        # Ошибка
        ax4 = plt.subplot(2, 3, 4)
        ax4.plot(time, self.log['errors'])
        ax4.set_xlabel('Время (с)')
        ax4.set_ylabel('Ошибка (рад)')
        ax4.set_title('Ошибка слежения')
        ax4.grid(True)
        
        # Траектория в 3D
        ax5 = fig.add_subplot(2, 3, 5, projection='3d')
        ee_pos = np.array(self.log['end_effector_pos'])
        desired_pos = np.array(self.log['desired_pos'])
        
        ax5.plot(ee_pos[:, 0], ee_pos[:, 1], ee_pos[:, 2], 'b-', linewidth=2, label='Фактическая')
        ax5.plot(desired_pos[:, 0], desired_pos[:, 1], desired_pos[:, 2], 'r--', linewidth=2, label='Желаемая')
        ax5.scatter(ee_pos[0, 0], ee_pos[0, 1], ee_pos[0, 2], c='g', s=100, marker='^', label='Старт')
        ax5.scatter(ee_pos[-1, 0], ee_pos[-1, 1], ee_pos[-1, 2], c='r', s=100, marker='v', label='Финиш')
        
        ax5.set_xlabel('X (м)')
        ax5.set_ylabel('Y (м)')
        ax5.set_zlabel('Z (м)')
        ax5.set_title('Траектория концевика')
        ax5.legend()
        
        # Ошибка позиции
        ax6 = plt.subplot(2, 3, 6)
        pos_error = np.linalg.norm(desired_pos - ee_pos, axis=1)
        ax6.plot(time, pos_error)
        ax6.set_xlabel('Время (с)')
        ax6.set_ylabel('Ошибка позиции (м)')
        ax6.set_title('Ошибка позиции концевика')
        ax6.grid(True)
        
        plt.tight_layout()
        plt.show()


class RobotVisualizer:
    
    def __init__(self, robot: RobotManipulator):
        self.robot = robot
        self.fig = plt.figure(figsize=(12, 10))
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        # Настройка графика
        self.ax.set_xlabel('X (м)')
        self.ax.set_ylabel('Y (м)')
        self.ax.set_zlabel('Z (м)')
        self.ax.set_title('Роботизированный манипулятор')
        
        # Установка пределов
        self.ax.set_xlim([-1, 1])
        self.ax.set_ylim([-1, 1])
        self.ax.set_zlim([0, 1.5])
        
        # Для анимации
        self.anim = None
    
    def update_plot(self, joint_angles: np.ndarray, trajectory: List[np.ndarray] = None):
        """Обновление графика"""
        self.ax.clear()
        
        # Получение позиций суставов
        positions = self.robot.get_joint_positions(joint_angles)
        
        # Отрисовка связей
        self.ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
                    'b-o', linewidth=3, markersize=8, label='Манипулятор')
        
        # Отрисовка суставов
        for i, pos in enumerate(positions):
            if i == 0:  # Основание
                color = 'black'
                size = 100
            elif i == len(positions) - 1:  # Концевик
                color = 'red'
                size = 80
            else:  # Промежуточные суставы
                color = 'blue'
                size = 50
            
            self.ax.scatter(pos[0], pos[1], pos[2], c=color, s=size, zorder=5)
        
        # Отрисовка траектории
        if trajectory is not None and len(trajectory) > 0:
            traj_positions = []
            for angles in trajectory:
                pos, _ = self.robot.forward_kinematics(angles)
                traj_positions.append(pos[:3, 3])
            
            traj_positions = np.array(traj_positions)
            self.ax.plot(traj_positions[:, 0], traj_positions[:, 1], traj_positions[:, 2], 
                        'g--', linewidth=2, label='Желаемая траектория')
            
            # Отметка старта и финиша
            if len(traj_positions) > 0:
                self.ax.scatter(traj_positions[0, 0], traj_positions[0, 1], traj_positions[0, 2], 
                              c='green', s=200, marker='^', label='Старт')
                self.ax.scatter(traj_positions[-1, 0], traj_positions[-1, 1], traj_positions[-1, 2], 
                              c='red', s=200, marker='v', label='Цель')
        
        # Настройка графика
        self.ax.set_xlabel('X (м)')
        self.ax.set_ylabel('Y (м)')
        self.ax.set_zlabel('Z (м)')
        self.ax.set_title('Роботизированный манипулятор')
        self.ax.set_xlim([-1, 1])
        self.ax.set_ylim([-1, 1])
        self.ax.set_zlim([0, 1.5])
        self.ax.legend()
    
    def animate(self, joint_angles_history: List[np.ndarray], 
                trajectory: List[np.ndarray] = None, interval=50):
        """Создание анимации"""
        def update(frame):
            self.update_plot(joint_angles_history[frame], trajectory)
            return []
        
        self.anim = animation.FuncAnimation(
            self.fig, update, frames=len(joint_angles_history),
            interval=interval, blit=False, repeat=True
        )
        plt.show()
        return self.anim



def generate_part1_report(robot, control_system, log_data, target_pos):
    
    print("\n" + "="*60)
    print("ОТЧЕТ: МОДЕЛИРОВАНИЕ И УПРАВЛЕНИЕ")
    print("="*60)
    
    # 1. Параметры DH
    print("\n1. ПАРАМЕТРЫ ДЕНАВИТА-ХАРТЕНБЕРГА")
    print("-" * 50)
    print(f"{'Сустав':<8} {'α (рад)':<12} {'a (м)':<10} {'d (м)':<10} {'θ (рад)':<10}")
    print("-" * 50)
    for i, dh in enumerate(robot.dh_params):
        print(f"Joint {i+1:<2} {dh.alpha:<12.2f} {dh.a:<10.2f} {dh.d:<10.2f} {dh.theta:<10.2f}")
    
    # 2. Прямая кинематика (пример)
    print("\n2. ПРЯМАЯ КИНЕМАТИКА (пример для нулевых углов)")
    print("-" * 50)
    angles_zero = np.zeros(6)
    transform, _ = robot.forward_kinematics(angles_zero)
    pos_zero = transform[:3, 3]
    print(f"Позиция концевика: X={pos_zero[0]:.3f}, Y={pos_zero[1]:.3f}, Z={pos_zero[2]:.3f} м")
    
    # 3. Обратная кинематика
    print("\n3. ОБРАТНАЯ КИНЕМАТИКА")
    print("-" * 50)
    print(f"Целевая точка: {target_pos}")
    print(f"Полученные углы: {np.round(control_system.trajectory[-1], 3)}")
    
    # Проверка
    transform_check, _ = robot.forward_kinematics(control_system.trajectory[-1])
    pos_check = transform_check[:3, 3]
    error_ik = np.linalg.norm(target_pos - pos_check)
    print(f"Проверка: достигнута точка {np.round(pos_check, 3)}")
    print(f"Ошибка обратной кинематики: {error_ik:.6f} м")
    
    # 4. ПИД-регулятор
    print("\n4. ПИД-РЕГУЛЯТОР")
    print("-" * 50)
    print(f"Коэффициенты: Kp=2.0, Ki=0.1, Kd=0.5")
    print(f"Шаг дискретизации: dt=0.02 с")
    print(f"Ограничения скорости: {robot.max_joint_velocities}")
    
    # 5. Результаты симуляции
    print("\n5. РЕЗУЛЬТАТЫ СИМУЛЯЦИИ")
    print("-" * 50)
    print(f"Количество шагов: {len(log_data['time'])}")
    print(f"Время симуляции: {log_data['time'][-1]:.2f} с")
    print(f"Начальная точка: {log_data['end_effector_pos'][0]}")
    print(f"Конечная точка: {log_data['end_effector_pos'][-1]}")
    print(f"Средняя ошибка: {np.mean(log_data['errors']):.4f} рад")
    print(f"Максимальная ошибка: {np.max(log_data['errors']):.4f} рад")
    print(f"Финальная ошибка: {log_data['errors'][-1]:.4f} рад")
    
    # 6. Сохранение отчета
    print("\nСохранение отчета...")
    with open('part1_report.txt', 'w', encoding='utf-8') as f:
        f.write("ОТЧЕТ: МОДЕЛИРОВАНИЕ МАНИПУЛЯТОРА\n")
        f.write("="*60 + "\n\n")
        f.write(f"Дата: {np.datetime64('now')}\n\n")
        f.write(f"Целевая точка: {target_pos}\n")
        f.write(f"Финальная ошибка: {log_data['errors'][-1]:.4f} рад\n")
        f.write(f"Время симуляции: {log_data['time'][-1]:.2f} с\n")
        f.write(f"Средняя ошибка: {np.mean(log_data['errors']):.4f} рад\n")
    
    print("Отчет сохранен в файл 'part1_report.txt'")


def part1_main():
    print("=" * 60)
    print("(Пункты 1-4: кинематика, ПИД-регулятор, базовая симуляция)\n")

    print("Инициализация робота-манипулятора...")
    robot = RobotManipulator()
    
    # 2. Определение начальной и конечной позиции
    print("Определение целевой траектории...")
    
    # Начальная конфигурация
    start_angles = np.array([0, 0.2, -0.3, 0, 0.1, 0])
    
    # Желаемая конечная позиция концевика
    target_pos = np.array([0.5, 0.3, 0.6])
    
    # Решение обратной кинематики
    print("   Решение обратной кинематики...")
    target_angles = robot.inverse_kinematics(target_pos, initial_guess=start_angles)
    
    if target_angles is None:
        print("   Не удалось найти решение обратной кинематики")
        return
    
    print(f"   Начальные углы: {np.round(start_angles, 3)}")
    print(f"   Целевые углы: {np.round(target_angles, 3)}")
    
    print("Планирование траектории движения...")
    
    n_points = 50
    trajectory = []
    for i in range(n_points + 1):
        t = i / n_points
        interp_angles = start_angles * (1 - t) + target_angles * t
        trajectory.append(interp_angles)
    
    print(f"   Создана траектория из {len(trajectory)} точек")
    
    print("Инициализация системы управления (ПИД-регулятор)...")
    control_system = RobotControlSystem(robot, dt=0.02)
    control_system.set_trajectory(trajectory)
    control_system.joint_angles = start_angles.copy()
    
    print("Запуск симуляции движения...")
    print("   Выполнение траектории...")
    
    log_data = control_system.run_complete_trajectory()
    
    print(f"   Симуляция завершена за {len(log_data['time'])} шагов")
    print(f"   Финальная ошибка: {log_data['errors'][-1]:.6f} рад")
    
    print("Генерация отчета...")
    generate_part1_report(robot, control_system, log_data, target_pos)

    print("Построение графиков...")
    control_system.plot_results()
    
    print("Создание анимации движения...")
    visualizer = RobotVisualizer(robot)
    joint_history = log_data['joint_angles']
    anim = visualizer.animate(joint_history[::2], trajectory, interval=30)
    

if __name__ == "__main__":
    part1_main()