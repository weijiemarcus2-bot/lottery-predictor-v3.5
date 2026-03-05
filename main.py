"""
彩票预测系统 - 机器学习版本 GUI
基于时序分析和概率模型
支持双色球 (6+1) 和大乐透 (5+2)
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import csv
import json
import os
from datetime import datetime
from ml_predictor import MLPredictor, AdvancedMLPredictor, create_predictor
from deep_predictor import DeepLearningPredictor, LSTMPredictor


class LotteryMLGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("📊 彩票预测系统 - 机器学习版")
        self.root.geometry("1000x750")
        
        # 数据
        self.history_data = []
        self.predictor = MLPredictor()
        self.results_cache = []
        self.lottery_type = 'ssq'  # 'ssq' 或 'dlt'
        
        # 创建界面
        self.create_menu()
        self.create_widgets()
        
    def create_menu(self):
        """创建菜单栏"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # 文件菜单
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="加载历史数据", command=self.load_data)
        file_menu.add_command(label="导出预测结果", command=self.export_results)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit)
        
        # 帮助菜单
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="关于", command=self.show_about)
        
    def create_widgets(self):
        """创建主界面组件"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(5, weight=1)
        
        # 1. 数据加载区域
        data_frame = ttk.LabelFrame(main_frame, text="📊 数据加载", padding="10")
        data_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        data_frame.columnconfigure(1, weight=1)
        
        ttk.Label(data_frame, text="数据文件:").grid(row=0, column=0, sticky=tk.W)
        self.file_path_var = tk.StringVar()
        self.file_path_entry = ttk.Entry(data_frame, textvariable=self.file_path_var, state='readonly')
        self.file_path_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(10, 10))
        
        ttk.Button(data_frame, text="选择文件", command=self.load_data).grid(row=0, column=2)
        
        self.data_status_label = ttk.Label(data_frame, text="未加载数据", foreground="gray")
        self.data_status_label.grid(row=1, column=0, columnspan=3, sticky=tk.W, pady=(5, 0))
        
        # 2. 彩种和模型选择区域
        model_frame = ttk.LabelFrame(main_frame, text="🤖 彩种与模型", padding="10")
        model_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        model_frame.columnconfigure(0, weight=1)
        
        # 彩种选择
        ttk.Label(model_frame, text="彩种:").grid(row=0, column=0, sticky=tk.W)
        self.lottery_type_var = tk.StringVar(value='auto')
        lottery_combo = ttk.Combobox(model_frame, textvariable=self.lottery_type_var, state='readonly', width=25)
        lottery_combo['values'] = [
            ('auto', '🔍 自动检测'),
            ('ssq', '双色球 (6+1)'),
            ('dlt', '大乐透 (5+2)')
        ]
        lottery_combo.grid(row=0, column=1, sticky=tk.W, padx=(10, 10))
        
        # 模型选择
        ttk.Label(model_frame, text="模型:").grid(row=0, column=2, sticky=tk.W)
        self.model_var = tk.StringVar(value='ml')
        model_combo = ttk.Combobox(model_frame, textvariable=self.model_var, state='readonly', width=35)
        model_combo['values'] = [
            ('ml', '📈 基础 ML 模型'),
            ('advanced', '🧠 高级 ML 模型 (需 50+ 期)'),
            ('deep', '🧬 深度学习模型 (LSTM/NN)'),
            ('lstm', '🔮 LSTM 时序模型 (需 30+ 期)')
        ]
        model_combo.grid(row=0, column=3, sticky=tk.W, padx=(10, 10))
        
        self.model_desc_label = ttk.Label(model_frame, text="", wraplength=700, foreground="blue")
        self.model_desc_label.grid(row=1, column=0, columnspan=4, sticky=tk.W, pady=(5, 0))
        
        # 模型描述映射
        self.model_descriptions = {
            'ml': "📈 基础 ML 模型：综合频率/遗漏/趋势/冷热号分析，权重评分 + 分层随机选择",
            'advanced': "🧠 高级 ML 模型：使用随机森林，需要 50+ 期数据，特征工程 + 集成学习",
            'deep': "🧬 深度学习模型：神经网络 + 时序分析，自动学习号码模式，需要 20+ 期",
            'lstm': "🔮 LSTM 时序模型：长短期记忆网络，擅长捕捉时序依赖，需要 30+ 期"
        }
        
        def on_model_change(event):
            model = self.model_var.get()
            desc = self.model_descriptions.get(model, "")
            self.model_desc_label.config(text=desc)
        
        model_combo.bind('<<ComboboxSelected>>', on_model_change)
        self.model_desc_label.config(text=self.model_descriptions['ml'])
        
        # 3. 统计信息区域
        stats_frame = ttk.LabelFrame(main_frame, text="📋 数据统计", padding="10")
        stats_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        stats_frame.columnconfigure(0, weight=1)
        
        self.stats_text = scrolledtext.ScrolledText(stats_frame, height=4, font=('Consolas', 9))
        self.stats_text.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # 4. 预测控制区域
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Label(control_frame, text="预测注数:").grid(row=0, column=0, sticky=tk.W)
        self.num_predictions_var = tk.StringVar(value="5")
        ttk.Spinbox(control_frame, from_=1, to=20, width=5, textvariable=self.num_predictions_var).grid(row=0, column=1, padx=(10, 20))
        
        ttk.Button(control_frame, text="🎯 开始预测", command=self.run_prediction).grid(row=0, column=2, padx=(0, 10))
        ttk.Button(control_frame, text="清空结果", command=self.clear_results).grid(row=0, column=3)
        
        # 5. 结果显示区域
        result_frame = ttk.LabelFrame(main_frame, text="📋 预测结果", padding="10")
        result_frame.grid(row=4, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(0, weight=1)
        
        self.result_text = scrolledtext.ScrolledText(result_frame, height=15, font=('Consolas', 10))
        self.result_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 6. 状态栏
        status_frame = ttk.Frame(main_frame)
        status_frame.grid(row=5, column=0, sticky=(tk.W, tk.E))
        
        self.status_var = tk.StringVar(value="就绪")
        status_label = ttk.Label(status_frame, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_label.pack(fill=tk.X)
        
    def load_data(self):
        """加载历史数据"""
        file_path = filedialog.askopenfilename(
            title="选择历史数据文件",
            filetypes=[
                ("CSV 文件", "*.csv"),
                ("JSON 文件", "*.json"),
                ("所有文件", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        try:
            self.history_data = []
            
            if file_path.endswith('.csv'):
                self.history_data = self.load_csv(file_path)
            elif file_path.endswith('.json'):
                self.history_data = self.load_json(file_path)
            else:
                try:
                    self.history_data = self.load_json(file_path)
                except:
                    self.history_data = self.load_csv(file_path)
            
            self.file_path_var.set(file_path)
            
            # 自动检测彩种
            self.detect_lottery_type()
            
            self.data_status_label.config(
                text=f"✅ 已加载 {len(self.history_data)} 期数据 ({self.lottery_type_display()})",
                foreground="green"
            )
            
            # 训练模型
            self.predictor = create_predictor(self.lottery_type, self.model_var.get())
            self.predictor.load_data(self.history_data)
            self.update_statistics()
            
            self.status_var.set(f"数据加载成功：{len(self.history_data)} 期，{self.lottery_type_display()}，模型已训练")
            
        except Exception as e:
            messagebox.showerror("错误", f"加载数据失败：{str(e)}")
            self.status_var.set("数据加载失败")
    
    def detect_lottery_type(self):
        """根据数据自动检测彩种"""
        if not self.history_data:
            self.lottery_type = 'ssq'
            return
        
        # 检查第一期数据
        first = self.history_data[0]
        red_count = len(first.get('red_balls', []))
        blue_count = len(first.get('blue_balls', []))
        
        if self.lottery_type_var.get() == 'auto':
            if red_count == 5 and blue_count == 2:
                self.lottery_type = 'dlt'
            elif red_count == 6 and blue_count >= 1:
                self.lottery_type = 'ssq'
            else:
                self.lottery_type = 'ssq'  # 默认
        else:
            self.lottery_type = self.lottery_type_var.get()
    
    def lottery_type_display(self) -> str:
        """返回彩种显示名称"""
        if self.lottery_type == 'dlt':
            return '大乐透 5+2'
        else:
            return '双色球 6+1'
    
    def load_csv(self, file_path):
        """加载 CSV 格式数据 - 支持多种格式和编码"""
        data = []
        
        # 尝试不同编码读取文件
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
        content = None
        
        for enc in encodings:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except:
                continue
        
        if not content:
            raise ValueError("无法读取文件，请检查编码格式")
        
        lines = content.strip().split('\n')
        first_line = lines[0].strip()
        
        # 检测分隔符
        delimiter = '\t' if '\t' in first_line else ','
        
        # --- 优化后的解析逻辑：根据表头关键词精准定位 ---
        if any(keyword in first_line for keyword in ['期号', '红', '蓝', '前区', '后区']):
            headers = first_line.split(delimiter)
            red_indices = []
            blue_indices = []
            
            # 智能探测列索引
            for i, h in enumerate(headers):
                h_strip = h.strip()
                if '红' in h_strip or '前区' in h_strip:
                    red_indices.append(i)
                elif '蓝' in h_strip or '后区' in h_strip:
                    blue_indices.append(i)

            for line in lines[1:]:
                if not line.strip(): continue
                parts = line.strip().split(delimiter)
                try:
                    # 动态解析每一行的球号
                    red_balls = sorted([int(parts[i].strip()) for i in red_indices])
                    blue_balls = sorted([int(parts[i].strip()) for i in blue_indices])
                    
                    if red_balls:
                        data.append({
                            'red_balls': red_balls,
                            'blue_balls': blue_balls
                        })
                except Exception:
                    continue
        # --- 兼容其他旧有格式 ---
        elif 'red' in first_line.lower():
            # 格式：issue,red1-red6,blue1-blue2
            reader = csv.DictReader(content.splitlines(), delimiter=delimiter)
            for row in reader:
                try:
                    red_balls = []
                    for i in range(1, 7):
                        key = f'red{i}'
                        if key in row and row[key]:
                            red_balls.append(int(row[key]))
                        else:
                            break
                    
                    blue_balls = []
                    for i in range(1, 3):
                        key = f'blue{i}'
                        if key in row and row[key]:
                            blue_balls.append(int(row[key]))
                        else:
                            break
                    
                    if red_balls:
                        data.append({
                            'red_balls': sorted(red_balls),
                            'blue_balls': sorted(blue_balls)
                        })
                except:
                    continue
        else:
            # 标准 DictReader 格式
            reader = csv.DictReader(content.splitlines(), delimiter=delimiter)
            for row in reader:
                try:
                    red_balls = []
                    blue_balls = []
                    
                    for key in ['red_balls', 'red', 'redBalls', '红球']:
                        if key in row and row[key]:
                            red_balls = sorted([int(x) for x in str(row[key]).replace(',', ' ').replace('+', ' ').split()])
                            break
                    
                    for key in ['blue_balls', 'blue', 'blueBalls', '蓝球']:
                        if key in row and row[key]:
                            blue_balls = sorted([int(x) for x in str(row[key]).replace(',', ' ').split()])
                            break
                    
                    if red_balls:
                        data.append({
                            'red_balls': red_balls,
                            'blue_balls': blue_balls if blue_balls else [0]
                        })
                except:
                    continue
        
        if not data:
            raise ValueError("未能解析出有效数据，请检查 CSV 格式")
        
        return data
    
    def load_json(self, file_path):
        """加载 JSON 格式数据"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, dict):
            if 'dlt' in data:
                return data['dlt']
            elif 'ssq' in data:
                return data['ssq']
            elif 'history' in data:
                return data['history']
        
        return data if isinstance(data, list) else []
    
    def update_statistics(self):
        """更新统计信息显示"""
        stats = self.predictor.get_statistics()
        
        stats_text = f"""
数据量：{stats['total_draws']} 期
热号（近期高频）：{', '.join(map(str, stats['hot_numbers'])) if stats['hot_numbers'] else '数据不足'}
冷号（近期低频）：{', '.join(map(str, stats['cold_numbers'])) if stats['cold_numbers'] else '数据不足'}
上升趋势：{', '.join(f"{n}({s:.2f})" for n, s in stats['top_trend']) if stats['top_trend'] else '数据不足'}
        """.strip()
        
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(tk.END, stats_text)
    
    def run_prediction(self):
        """执行预测"""
        if not self.history_data:
            messagebox.showwarning("警告", "请先加载历史数据！")
            return
        
        try:
            num_predictions = int(self.num_predictions_var.get())
            model_type = self.model_var.get()
            
            # 创建预测器
            self.predictor = create_predictor(self.lottery_type, model_type)
            
            # 高级模型检查
            if model_type == 'advanced' and len(self.history_data) < 50:
                messagebox.showwarning("警告", f"高级模型需要至少 50 期数据！当前只有 {len(self.history_data)} 期，使用基础模型。")
                self.predictor = create_predictor(self.lottery_type, 'ml')
            
            self.predictor.load_data(self.history_data)
            
            self.result_text.delete(1.0, tk.END)
            self.status_var.set("正在预测...")
            self.root.update()
            
            results = self.predictor.predict(num_predictions)
            self.results_cache = results
            
            # 显示结果
            for i, prediction in enumerate(results):
                red_str = ' '.join(f"{n:02d}" for n in prediction['red_balls'])
                blue_str = ' '.join(f"{n:02d}" for n in prediction['blue_balls'])
                
                if self.lottery_type == 'dlt':
                    self.result_text.insert(tk.END, f"第 {i+1:02d} 注：前区 {red_str}  后区 {blue_str}\n")
                else:
                    self.result_text.insert(tk.END, f"第 {i+1:02d} 注：红球 {red_str}  蓝球 {blue_str}\n")
            
            self.status_var.set(f"预测完成：生成 {num_predictions} 注号码（{self.lottery_type_display()}, {model_type} 模型）")
            
        except Exception as e:
            messagebox.showerror("错误", f"预测失败：{str(e)}")
            self.status_var.set("预测失败")
    
    def clear_results(self):
        """清空结果"""
        self.result_text.delete(1.0, tk.END)
        self.status_var.set("结果已空")
    
    def export_results(self):
        """导出预测结果"""
        if not self.results_cache:
            messagebox.showwarning("警告", "没有可导出的预测结果！")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="保存预测结果",
            defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv"), ("文本文件", "*.txt")]
        )
        
        if not file_path:
            return
        
        try:
            with open(file_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['期数', '红球/前区', '蓝球/后区', '预测时间', '彩种 - 模型'])
                
                for i, result in enumerate(self.results_cache):
                    red_str = ' '.join(f"{n:02d}" for n in result['red_balls'])
                    blue_str = ' '.join(f"{n:02d}" for n in result['blue_balls'])
                    
                    if self.lottery_type == 'dlt':
                        writer.writerow([
                            i+1, 
                            red_str, 
                            blue_str, 
                            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                            f'大乐透-{self.model_var.get()}'
                        ])
                    else:
                        writer.writerow([
                            i+1, 
                            red_str, 
                            blue_str, 
                            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                            f'双色球-{self.model_var.get()}'
                        ])
            
            messagebox.showinfo("成功", f"结果已保存到：{file_path}")
            self.status_var.set("结果导出成功")
            
        except Exception as e:
            messagebox.showerror("错误", f"导出失败：{str(e)}")
    
    def show_about(self):
        """显示关于"""
        about_text = f"""
📊 彩票预测系统 v2.2 - 修复版

基于时序分析和概率模型的预测工具

支持彩种:
• 双色球 (6 红球 1-33 + 1 蓝球 1-16)
• 大乐透 (5 红球 1-35 + 2 蓝球 1-12)

⚠️ 重要提示:
彩票是随机游戏，本预测仅供学习参考。
请理性购彩，量力而行！
        """
        messagebox.showinfo("关于", about_text)


def main():
    root = tk.Tk()
    app = LotteryMLGUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()