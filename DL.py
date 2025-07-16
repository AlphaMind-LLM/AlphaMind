
import logging

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Dict, Tuple, Optional, Union, Callable
import warnings
from tqdm import tqdm
import json
from datetime import datetime
import os

import random


from operators import *

logger = logging.getLogger(__name__)

CODES_10 = [ "MSFT", "AAPL", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "AVGO", "TSLA", "NFLX" ]
INDUSTRY_MAP_10={
    # 科技 - Technology
    "MSFT": "Technology",  # 微软 - 软件/云服务
    "AAPL": "Technology",  # 苹果 - 消费电子/软件
    "AMZN": "Technology",  # 亚马逊 - 云服务/电商平台
    "GOOGL": "Technology",  # Alphabet A类股 - 互联网/搜索
    "GOOG": "Technology",  # Alphabet C类股 - 互联网/搜索
    "META": "Technology",  # Meta - 社交媒体/VR
    "NFLX": "Technology",  # Netflix - 流媒体/内容

    # 半导体 - Semiconductor
    "NVDA": "Semiconductor",  # 英伟达 - GPU/AI芯片
    "AVGO": "Semiconductor",  # 博通 - 半导体/通信芯片

    # 消费者自主品牌 - Discretionary
    "TSLA": "Discretionary"  # 特斯拉 - 电动汽车/清洁能源
}
class FactorOperator:
    """因子操作符基类"""

    def __init__(self, name: str, func: Callable, n_inputs: int,
                 has_params: bool = False, param_ranges: Dict = None):
        self.name = name
        self.func = func
        self.n_inputs = n_inputs
        self.has_params = has_params
        self.param_ranges = param_ranges or {}

    def __repr__(self):
        return f"FactorOperator({self.name})"


# 定义所有可用的操作符
OPERATORS = {
    # 一元操作符
    'log': FactorOperator('log', log, 1),
    'sqrt': FactorOperator('sqrt', sqrt, 1),
    'abs': FactorOperator('abs', abs, 1),
    'sign': FactorOperator('sign', sign, 1),
    'exp': FactorOperator('exp', exp, 1),
    'sigmoid': FactorOperator('sigmoid', sigmoid, 1),
    'tanh': FactorOperator('tanh', tanh, 1),
    'reverse': FactorOperator('reverse', reverse, 1),
    'inverse': FactorOperator('inverse', inverse, 1),
    's_log_1p': FactorOperator('s_log_1p', s_log_1p, 1),
    'arc_sin': FactorOperator('arc_sin', arc_sin, 1),
    'arc_cos': FactorOperator('arc_cos', arc_cos, 1),
    'arc_tan': FactorOperator('arc_tan', arc_tan, 1),

    # 二元操作符
    'add': FactorOperator('add', add, 2),
    'subtract': FactorOperator('subtract', subtract, 2),
    'multiply': FactorOperator('multiply', multiply, 2),
    'divide': FactorOperator('divide', divide, 2),
    'signed_power': FactorOperator('signed_power', signed_power, 2),
    'min': FactorOperator('min', min, 2),
    'max': FactorOperator('max', max, 2),

    # 时序操作符（带参数）
    'ts_delay': FactorOperator('ts_delay', ts_delay, 1, True, {'d': (1, 20)}),
    'ts_delta': FactorOperator('ts_delta', ts_delta, 1, True, {'d': (1, 20)}),
    'ts_sum': FactorOperator('ts_sum', ts_sum, 1, True, {'d': (2, 30)}),
    'ts_min': FactorOperator('ts_min', ts_min, 1, True, {'d': (2, 30)}),
    'ts_max': FactorOperator('ts_max', ts_max, 1, True, {'d': (2, 30)}),
    'ts_std_dev': FactorOperator('ts_std_dev', ts_std_dev, 1, True, {'d': (2, 30)}),
    'ts_rank': FactorOperator('ts_rank', ts_rank, 1, True, {'d': (2, 30)}),
    'ts_scale': FactorOperator('ts_scale', ts_scale, 1, True, {'d': (2, 30)}),
    'ts_arg_max': FactorOperator('ts_arg_max', ts_arg_max, 1, True, {'d': (2, 30)}),
    'ts_arg_min': FactorOperator('ts_arg_min', ts_arg_min, 1, True, {'d': (2, 30)}),
    'ts_decay_linear': FactorOperator('ts_decay_linear', ts_decay_linear, 1, True, {'d': (2, 30)}),
    'ts_product': FactorOperator('ts_product', ts_product, 1, True, {'d': (2, 30)}),
    'adv': FactorOperator('adv', adv, 1, True, {'d': (2, 30)}),

    # 时序二元操作符
    'ts_corr': FactorOperator('ts_corr', ts_corr, 2, True, {'d': (5, 30)}),
    'ts_covariance': FactorOperator('ts_covariance', ts_covariance, 2, True, {'d': (5, 30)}),

    # 特殊操作符
    'rank': FactorOperator('rank', rank, 1, True, {'rate': (0, 2)}),
    'round_down': FactorOperator('round_down', round_down, 1, True, {'f': (0.1, 10)}),
    'indneutralize': FactorOperator('indneutralize', indneutralize, 2),
}



class ExistingFactorLibrary:
    """已有因子库管理器"""

    def __init__(self, factor_formulas: List[str] = None):
        self.factor_formulas = factor_formulas or []
        self.factor_values = {}
        self.factor_evaluations = {}

        # 可用的数据列
        self.data_columns = [
            'open',
            'low',
            'close',
            'pre_close',
            'returns',
            'vol',
            'amount',
            'vwap',
            'turnover_ratio',
            'free_share',
            'total_share',
            'free_mv',
            'total_mv']

        # 注册所有操作符函数
        self.operators = {
            # 基础运算
            'log': log, 'sqrt': sqrt, 'abs': abs, 'sign': sign,
            'exp': exp, 'sigmoid': sigmoid, 'tanh': tanh,
            'reverse': reverse, 'inverse': inverse,
            's_log_1p': s_log_1p, 'arc_sin': arc_sin,
            'arc_cos': arc_cos, 'arc_tan': arc_tan,

            # 二元运算
            'add': add, 'subtract': subtract, 'multiply': multiply,
            'divide': divide, 'signed_power': signed_power,
            'min': min, 'max': max,

            # 时序操作
            'ts_delay': ts_delay, 'ts_delta': ts_delta,
            'ts_sum': ts_sum, 'ts_min': ts_min, 'ts_max': ts_max,
            'ts_std_dev': ts_std_dev, 'ts_rank': ts_rank,
            'ts_scale': ts_scale, 'ts_arg_max': ts_arg_max,
            'ts_arg_min': ts_arg_min, 'ts_decay_linear': ts_decay_linear,
            'ts_product': ts_product, 'ts_corr': ts_corr,
            'ts_covariance': ts_covariance, 'adv': adv,

            # 其他操作
            'rank': rank, 'round_down': round_down,
            'indneutralize': indneutralize,
        }

    def add_factors(self, factor_formulas: List[str]):
        """添加因子公式"""
        self.factor_formulas.extend(factor_formulas)

    def compute_factor(self, formula: str, data: pd.DataFrame) -> pd.Series:
        """计算单个因子"""
        # 创建执行环境
        env = {
            # 数据列
            **{col: data[col] if col in data.columns else None
               for col in self.data_columns},
            # 操作符
            **self.operators,
            # 基础数学函数
            'np': np,
            'pd': pd,
        }

        try:
            # 执行公式
            result = eval(formula, {"__builtins__": {}}, env)

            # 确保返回Series
            if isinstance(result, pd.Series):
                return result
            elif isinstance(result, pd.DataFrame):
                return result.iloc[:, 0]
            else:
                # 如果是标量，扩展为Series
                return pd.Series(result, index=data.index)

        except Exception as e:
            print(f"Error evaluating formula: {formula}")
            print(f"Error: {e}")
            # 返回NaN序列
            return pd.Series(np.nan, index=data.index)

    def compute_all_factors(self, data: pd.DataFrame, progress: bool = True) -> pd.DataFrame:
        """计算所有因子"""
        results = {}

        factor_list = list(enumerate(self.factor_formulas))
        if progress:
            from tqdm import tqdm
            factor_list = tqdm(factor_list, desc="Computing existing factors")

        for i, formula in factor_list:
            factor_name = f"existing_factor_{i:04d}"
            try:
                results[factor_name] = self.compute_factor(formula, data)
                results[factor_name] = results[factor_name].replace([np.inf,-np.inf], np.nan)
                results[factor_name].fillna(0,inplace=True)
                self.factor_values[factor_name] = {
                    'formula': formula,
                    'values': results[factor_name]
                }
            except Exception as e:
                print(f"Error computing factor {i}: {e}")
                results[factor_name] = pd.Series(np.nan, index=data.index)

        return pd.DataFrame(results)

    def get_factor_values_list(self) -> List[pd.Series]:
        """获取所有因子值的列表"""
        return [info['values'] for info in self.factor_values.values()]



class FactorEvaluator:
    """因子评估器"""

    def __init__(self):
        self.metrics = {}


    def calculate_ic(self, factor: pd.Series, returns: pd.Series,
       method: str = 'pearson', **kwargs) -> float:

        dt_col = kwargs.pop("dt_col", "dt")

        # 对齐数据
        aligned_factor = factor.reindex(returns.index)

        # 创建DataFrame用于groupby
        df = pd.DataFrame({
            'factor': aligned_factor,
            'returns': returns
        })

        tqdm.pandas(desc="计算IC值")

        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)

            # 按时间计算IC
            s = df.groupby(dt_col).progress_apply(
                lambda row: row['factor'].corr(row['returns'], method=method)
            )

        df_ic = pd.DataFrame(s, columns=["ic"]).reset_index()

        if df_ic.empty or len(df_ic) == 0:
            return 0

        # 计算统计量
        df_ic = df_ic[~df_ic["ic"].isnull()].copy()
        ic_avg = df_ic["ic"].mean()

        return ic_avg

    def calculate_factor_stats(self, factor: pd.Series) -> Dict:
        """计算因子统计量"""
        return {
            'mean': factor.mean(),
            'std': factor.std(),
            'skew': factor.skew(),
            'kurt': factor.kurtosis(),
            'min': factor.min(),
            'max': factor.max(),
            'na_ratio': factor.isna().sum() / len(factor)
        }

    def check_correlation(self, new_factor: pd.Series,
                          existing_factors: List[pd.Series],
                          threshold: float = 0.7) -> Dict:
        """检查与现有因子的相关性"""
        correlations = {}
        for i, existing in enumerate(existing_factors):
            corr = new_factor.corr(existing)
            correlations[f'factor_{i}'] = corr

        # 检查是否过度相关
        max_corr = max(abs(c) for c in correlations.values()) if correlations else 0
        is_redundant = max_corr > threshold

        return {
            'correlations': correlations,
            'max_correlation': max_corr,
            'is_redundant': is_redundant
        }

    def evaluate_factor(self, factor: pd.Series, close: pd.Series,
                        existing_factors: List[pd.Series] = None) -> Dict:
        """综合评估因子"""
        returns=close.shift(-1) / close -1
        results = {
            'ic': self.calculate_ic(factor, returns),
            'stats': self.calculate_factor_stats(factor),
            'timestamp': datetime.now().isoformat()
        }

        if existing_factors:
            results['correlation_check'] = self.check_correlation(
                factor, existing_factors
            )

        return results





class FactorNode:
    """因子树节点 - 支持复杂嵌套结构"""

    def __init__(self, operator: str, inputs: List = None, params: Dict = None):
        self.operator = operator
        self.inputs = inputs or []
        self.params = params or {}
        self._value = None
        self.depth = 0  # 节点深度

    def calculate_depth(self):
        """计算节点深度"""
        if not self.inputs:
            self.depth = 0
        else:
            max_child_depth = 0
            for inp in self.inputs:
                if isinstance(inp, FactorNode):
                    inp.calculate_depth()
                    max_child_depth = max(max_child_depth, inp.depth)
            self.depth = max_child_depth + 1
        return self.depth

    def evaluate(self, data: pd.DataFrame) -> pd.Series:
        """计算节点值"""
        if self.operator in data.columns:
            return data[self.operator]

        op = OPERATORS.get(self.operator)
        if not op:
            raise ValueError(f"Unknown operator: {self.operator}")

        # 计算输入值
        input_values = []
        for inp in self.inputs:
            if isinstance(inp, FactorNode):
                input_values.append(inp.evaluate(data))
            elif isinstance(inp, str) and inp in data.columns:
                input_values.append(data[inp])
            elif isinstance(inp, (int, float)):
                input_values.append(inp)
            else:
                input_values.append(inp)

        # 应用操作符
        try:
            if self.params:
                result = op.func(*input_values, **self.params)
            else:
                result = op.func(*input_values)

            # 处理结果
            if isinstance(result, pd.Series):
                return result
            elif isinstance(result, pd.DataFrame):
                return result.iloc[:, 0]
            else:
                return pd.Series(result, index=data.index)

        except Exception as e:
            print(f"Error in {self.operator} with inputs {[str(i)[:20] for i in self.inputs]}: {e}")
            return pd.Series(np.nan, index=data.index)

    def to_formula(self) -> str:
        """转换为公式字符串"""
        if self.operator in ['open', 'low', 'close', 'high', 'vol',
                             'vwap', 'amount', 'returns', 'turnover_ratio',
                             'free_share', 'total_share', 'free_mv', 'total_mv']:
            return self.operator

        # 处理常数
        if isinstance(self.operator, (int, float)):
            return str(self.operator)

        # 处理输入
        input_strs = []
        for inp in self.inputs:
            if isinstance(inp, FactorNode):
                input_strs.append(inp.to_formula())
            elif isinstance(inp, (int, float)):
                input_strs.append(str(inp))
            else:
                input_strs.append(str(inp))

        # 处理参数
        if self.params:
            # 特殊处理某些操作符的参数格式
            if self.operator in ['ts_delay', 'ts_delta', 'ts_sum', 'ts_min',
                                 'ts_max', 'ts_std_dev', 'ts_rank', 'ts_corr',
                                 'ts_covariance', 'ts_arg_max', 'ts_arg_min']:
                # 这些操作符的参数直接作为位置参数
                param_values = [str(v) for v in self.params.values()]
                return f"{self.operator}({', '.join(input_strs + param_values)})"
            else:
                param_str = ", " + ", ".join([f"{k}={v}" for k, v in self.params.items()])
                return f"{self.operator}({', '.join(input_strs)}{param_str})"
        else:
            return f"{self.operator}({', '.join(input_strs)})"


class ComplexFactorGenerator:
    """复杂因子生成器 - 生成嵌套的因子表达式"""

    def __init__(self, base_features: List[str], max_depth: int = 4):
        self.base_features = base_features
        self.max_depth = max_depth

        # 将操作符按类型分组
        self.unary_ops = ['log', 'sqrt', 'abs', 'sign', 'exp', 'sigmoid',
                          'tanh', 'reverse', 'inverse', 's_log_1p', 'rank']

        self.binary_ops = ['add', 'subtract', 'multiply', 'divide',
                           'signed_power', 'min', 'max']

        self.ts_unary_ops = ['ts_delay', 'ts_delta', 'ts_sum', 'ts_min',
                             'ts_max', 'ts_std_dev', 'ts_rank', 'ts_scale',
                             'ts_arg_max', 'ts_arg_min', 'ts_decay_linear',
                             'ts_product']

        self.ts_binary_ops = ['ts_corr', 'ts_covariance']

        # 常用的组合模式
        self.patterns = [
            'momentum',  # 动量类
            'mean_reversion',  # 均值回归类
            'vol_price',  # 量价关系类
            'volatility',  # 波动率类
            'correlation',  # 相关性类
            'ranking'  # 排序类
        ]

    def generate_random_feature(self) -> str:
        """随机选择一个基础特征"""
        # 增加某些重要特征的权重
        weights = {
            'close': 3.0, 'open': 2.0, 'high': 1.5, 'low': 1.5,
            'vol': 2.5, 'vwap': 2.0, 'returns': 2.0,
            'amount': 1.0, 'turnover_ratio': 1.0
        }

        features = []
        probs = []
        for feat in self.base_features:
            if feat in weights:
                features.append(feat)
                probs.append(weights.get(feat, 1.0))

        if not features:
            return random.choice(self.base_features)

        # 归一化概率
        total = sum(probs)
        probs = [p / total for p in probs]

        return np.random.choice(features, p=probs)

    def generate_random_window(self, op_type: str) -> int:
        """生成合理的窗口大小"""
        if op_type in ['ts_corr', 'ts_covariance']:
            return random.randint(5, 20)
        elif op_type in ['ts_delay', 'ts_delta']:
            return random.randint(1, 5)
        else:
            return random.randint(5, 20)

    def generate_pattern_based_factor(self, pattern: str, depth: int = 0) -> FactorNode:
        """基于模式生成因子"""
        if depth >= self.max_depth:
            return FactorNode(self.generate_random_feature())

        if pattern == 'momentum':
            # 动量模式：价格变化、趋势等
            templates = [
                # ts_delta(close, d)
                lambda: FactorNode('ts_delta',
                                   [FactorNode('close')],
                                   {'d': self.generate_random_window('ts_delta')}),

                # rank(ts_delta(log(vol), d))
                lambda: FactorNode('rank', [
                    FactorNode('ts_delta', [
                        FactorNode('log', [FactorNode('vol')])
                    ], {'d': self.generate_random_window('ts_delta')})
                ]),

                # (close - ts_delay(close, d)) / ts_delay(close, d)
                lambda: FactorNode('divide', [
                    FactorNode('subtract', [
                        FactorNode('close'),
                        FactorNode('ts_delay', [FactorNode('close')],
                                   {'d': self.generate_random_window('ts_delay')})
                    ]),
                    FactorNode('ts_delay', [FactorNode('close')],
                               {'d': self.generate_random_window('ts_delay')})
                ])
            ]

        elif pattern == 'mean_reversion':
            # 均值回归模式
            templates = [
                # (close - ts_mean(close, d)) / ts_std_dev(close, d)
                lambda: FactorNode('divide', [
                    FactorNode('subtract', [
                        FactorNode('close'),
                        FactorNode('ts_sum', [FactorNode('close')],
                                   {'d': self.generate_random_window('ts_sum')})
                    ]),
                    FactorNode('ts_std_dev', [FactorNode('close')],
                               {'d': self.generate_random_window('ts_std_dev')})
                ]),

                # rank(open - (ts_sum(vwap, 10) / 10))
                lambda: FactorNode('rank', [
                    FactorNode('subtract', [
                        FactorNode('open'),
                        FactorNode('divide', [
                            FactorNode('ts_sum', [FactorNode('vwap')], {'d': 10}),
                            FactorNode(10)
                        ])
                    ])
                ])
            ]

        elif pattern == 'vol_price':
            # 量价关系模式
            templates = [
                # ts_corr(rank(close), rank(vol), d)
                lambda: FactorNode('ts_corr', [
                    FactorNode('rank', [FactorNode('close')]),
                    FactorNode('rank', [FactorNode('vol')])
                ], {'d': self.generate_random_window('ts_corr')}),

                # -1 * ts_corr(rank(open), rank(vol), d)
                lambda: FactorNode('multiply', [
                    FactorNode(-1),
                    FactorNode('ts_corr', [
                        FactorNode('rank', [FactorNode('open')]),
                        FactorNode('rank', [FactorNode('vol')])
                    ], {'d': self.generate_random_window('ts_corr')})
                ])
            ]

        elif pattern == 'volatility':
            # 波动率模式
            templates = [
                # ts_std_dev(returns, d)
                lambda: FactorNode('ts_std_dev',
                                   [FactorNode('returns')],
                                   {'d': self.generate_random_window('ts_std_dev')}),

                # ts_std_dev(log(close/open), d)
                lambda: FactorNode('ts_std_dev', [
                    FactorNode('log', [
                        FactorNode('divide', [
                            FactorNode('close'),
                            FactorNode('open')
                        ])
                    ])
                ], {'d': self.generate_random_window('ts_std_dev')})
            ]

        elif pattern == 'correlation':
            # 相关性模式
            templates = [
                # ts_corr(high-low, vol, d)
                lambda: FactorNode('ts_corr', [
                    FactorNode('subtract', [
                        FactorNode('high'),
                        FactorNode('low')
                    ]),
                    FactorNode('vol')
                ], {'d': self.generate_random_window('ts_corr')}),

                # -1 * ts_corr(rank(ts_delta(log(vol), 2)), rank((close-open)/open), 6)
                lambda: FactorNode('multiply', [
                    FactorNode(-1),
                    FactorNode('ts_corr', [
                        FactorNode('rank', [
                            FactorNode('ts_delta', [
                                FactorNode('log', [FactorNode('vol')])
                            ], {'d': 2})
                        ]),
                        FactorNode('rank', [
                            FactorNode('divide', [
                                FactorNode('subtract', [
                                    FactorNode('close'),
                                    FactorNode('open')
                                ]),
                                FactorNode('open')
                            ])
                        ])
                    ], {'d': 6})
                ])
            ]

        else:  # ranking
            # 排序模式
            templates = [
                # -1 * ts_rank(rank(low), d)
                lambda: FactorNode('multiply', [
                    FactorNode(-1),
                    FactorNode('ts_rank', [
                        FactorNode('rank', [FactorNode('low')])
                    ], {'d': self.generate_random_window('ts_rank')})
                ]),

                # rank(close) * rank(vol)
                lambda: FactorNode('multiply', [
                    FactorNode('rank', [FactorNode('close')]),
                    FactorNode('rank', [FactorNode('vol')])
                ])
            ]

        # 随机选择一个模板
        template = random.choice(templates)
        return template()

    def generate_random_factor(self, depth: int = 0) -> FactorNode:
        """生成随机因子"""
        if depth >= self.max_depth or (depth > 1 and random.random() < 0.3):
            # 到达最大深度或概率性停止，返回基础特征
            return FactorNode(self.generate_random_feature())

        # 选择生成方式
        if random.random() < 0.7:  # 70%的概率使用模式
            pattern = random.choice(self.patterns)
            return self.generate_pattern_based_factor(pattern, depth)

        # 30%的概率随机组合
        op_type = random.choice(['unary', 'binary', 'ts_unary', 'ts_binary'])

        if op_type == 'unary':
            op = random.choice(self.unary_ops)
            input_node = self.generate_random_factor(depth + 1)
            return FactorNode(op, [input_node])

        elif op_type == 'binary':
            op = random.choice(self.binary_ops)
            left = self.generate_random_factor(depth + 1)
            right = self.generate_random_factor(depth + 1)
            return FactorNode(op, [left, right])

        elif op_type == 'ts_unary':
            op = random.choice(self.ts_unary_ops)
            input_node = self.generate_random_factor(depth + 1)
            params = {'d': self.generate_random_window(op)}
            return FactorNode(op, [input_node], params)

        else:  # ts_binary
            op = random.choice(self.ts_binary_ops)
            left = self.generate_random_factor(depth + 1)
            right = self.generate_random_factor(depth + 1)
            params = {'d': self.generate_random_window(op)}
            return FactorNode(op, [left, right], params)


class ImprovedSymbolicLayer(nn.Module):
    """改进的符号化层 - 生成复杂因子"""

    def __init__(self, input_dim: int, hidden_dim: int = 256, max_depth: int = 4):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.max_depth = max_depth

        # 模式选择网络
        self.pattern_selector = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 6)  # 6种模式
        )

        # 复杂度控制网络
        self.complexity_controller = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        # 随机性控制
        self.randomness = nn.Parameter(torch.tensor(0.3))

    def forward(self, x: torch.Tensor, available_features: List[str]) -> List[FactorNode]:
        """前向传播"""
        batch_size = x.size(0)
        generator = ComplexFactorGenerator(available_features, self.max_depth)
        factors = []

        # 获取模式概率
        pattern_logits = self.pattern_selector(x)
        pattern_probs = torch.softmax(pattern_logits, dim=-1)

        # 获取复杂度
        complexity = self.complexity_controller(x)

        for i in range(batch_size):
            # 选择模式
            if random.random() < self.randomness.item():
                # 随机选择
                pattern_idx = random.randint(0, 5)
            else:
                # 根据网络输出选择
                pattern_idx = torch.argmax(pattern_probs[i]).item()

            pattern = generator.patterns[pattern_idx]

            # 根据复杂度调整最大深度
            adjusted_depth = int(2 + complexity[i].item() * (self.max_depth - 2))
            generator.max_depth = adjusted_depth

            # 生成因子
            factor = generator.generate_pattern_based_factor(pattern)
            factors.append(factor)

        return factors


class ImprovedFactorMiningNet(nn.Module):
    """改进的因子挖掘网络"""

    def __init__(self, input_dim: int, hidden_dim: int = 256,
                 num_layers: int = 3, max_depth: int = 4,
                 num_existing_factors: int = 0):
        super().__init__()

        # 增强输入维度
        enhanced_input_dim = input_dim + num_existing_factors

        # 特征提取器 - 更深的网络
        self.feature_extractor = nn.Sequential(
            nn.Linear(enhanced_input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.1),

            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.Dropout(0.1),

            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim)
        )

        # LSTM用于捕获时序模式
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=0.1, bidirectional=True)

        # 注意力机制 (输入维度是双向LSTM的输出维度)
        self.attention = nn.MultiheadAttention(hidden_dim * 2, num_heads=8)

        # 聚合后的维度是 1024 (hidden_dim * 2 * 2)
        aggregated_dim = hidden_dim * 4

        # 符号化层 (修复输入维度)
        self.symbolic_layer = ImprovedSymbolicLayer(aggregated_dim, hidden_dim, max_depth)

        # 预测层 (修复输入维度)
        self.predictor = nn.Sequential(
            nn.Linear(aggregated_dim, hidden_dim),  # <--- 从 hidden_dim * 2 修改为 aggregated_dim
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor, available_features: List[str] = None):
        # 特征提取
        if len(x.shape) == 3:  # [batch, seq_len, features]
            batch_size, seq_len, _ = x.shape
            # 展平处理
            x_flat = x.reshape(batch_size * seq_len, -1)
            features = self.feature_extractor(x_flat)
            features = features.reshape(batch_size, seq_len, -1)
        else:  # [batch, features]
            features = self.feature_extractor(x)
            features = features.unsqueeze(1)  # 添加序列维度

        # LSTM处理
        lstm_out, (h_n, c_n) = self.lstm(features)

        # 注意力机制
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)

        # 聚合特征
        aggregated = torch.cat([
            attn_out.mean(dim=1),
            attn_out.max(dim=1)[0]
        ], dim=-1)

        if available_features:
            factors = self.symbolic_layer(aggregated, available_features)
        else:
            factors = None

        predictions = self.predictor(aggregated)

        return predictions, factors


# 修改 FactorMiningProject 类中的相关方法
class FactorMiningProject:
    """因子挖掘项目主类"""

    def __init__(self, project_name: str, data_path: str = None,
                 output_dir: str = './factor_output',
                 existing_factors: List[str] = None):
        self.project_name = project_name
        self.data_path = data_path
        self.output_dir = output_dir
        self.data = None
        self.model = None
        self.evaluator = FactorEvaluator()
        self.discovered_factors = []

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 定义可用的基础特征
        self.base_features = [
            'open', 'low', 'close', 'high', 'vol',
            'pre_close', 'returns', 'amount', 'vwap',
            'turnover_ratio', 'free_share', 'total_share',
            'free_mv', 'total_mv'
        ]

        # 初始化已有因子库
        self.existing_factor_library = ExistingFactorLibrary(existing_factors)
        self.existing_factor_values = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

    def train_model(self, epochs: int = 100, batch_size: int = 32,
                    learning_rate: float = 0.001, use_existing_factors: bool = True):
        """训练改进的模型"""
        # 准备数据
        X, y = self.prepare_training_data(use_existing_factors=use_existing_factors)

        # 划分训练集和验证集
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        # 创建数据加载器
        train_dataset = TensorDataset(torch.FloatTensor(X_train),
                                      torch.FloatTensor(y_train))
        val_dataset = TensorDataset(torch.FloatTensor(X_val),
                                    torch.FloatTensor(y_val))

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)

        # 初始化改进的模型
        input_dim = len(self.base_features)
        num_existing_factors = len(self.existing_factor_library.factor_formulas) if use_existing_factors else 0

        # self.model = ImprovedFactorMiningNet(
        #     input_dim=input_dim,
        #     num_existing_factors=num_existing_factors,
        #     max_depth=4  # 允许更深的因子结构
        # )
        self.model = ImprovedFactorMiningNet(input_dim=input_dim,
            num_existing_factors=num_existing_factors,
            max_depth=4 ).to(self.device)

        # 优化器
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        criterion = nn.MSELoss()

        # 训练循环
        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)  # 将数据也移到GPU
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                predictions, _ = self.model(batch_X)
                loss = criterion(predictions.squeeze(), batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()

            # 验证阶段
            self.model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    predictions, _ = self.model(batch_X)
                    loss = criterion(predictions.squeeze(), batch_y)
                    val_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)

            # 学习率调整
            scheduler.step(avg_val_loss)

            # 早停
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # 保存最佳模型
                model_path = os.path.join(self.output_dir, f"{self.project_name}_best_model.pth")
                torch.save(self.model.state_dict(), model_path)
            else:
                patience_counter += 1
                if patience_counter >= 10:
                    print(f"Early stopping at epoch {epoch}")
                    break

            if (epoch + 1) % 1 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, "
                      f"Train Loss: {avg_train_loss:.4f}, "
                      f"Val Loss: {avg_val_loss:.4f}")

        # 加载最佳模型
        self.model.load_state_dict(torch.load(model_path))
        print(f"训练完成，最佳模型已保存")

        return avg_train_loss, avg_val_loss

    def generate_factors(self, num_factors: int = 10,
                         min_ic: float = 0.02,
                         diversity_attempts: int = 5) -> List[Dict]:
        """生成多样化的复杂因子"""
        if self.model is None:
            # 尝试加载已保存的模型
            model_path = os.path.join(self.output_dir, f"{self.project_name}_best_model.pth")
            if not os.path.exists(model_path):
                model_path = os.path.join(self.output_dir, f"{self.project_name}_model.pth")

            if os.path.exists(model_path):
                print(f"加载模型: {model_path}")
                input_dim = len(self.base_features)
                num_existing_factors = len(
                    self.existing_factor_library.factor_formulas) if self.existing_factor_library else 0

                self.model = ImprovedFactorMiningNet(
                    input_dim=input_dim,
                    num_existing_factors=num_existing_factors,
                    max_depth=4
                )
                self.model.load_state_dict(torch.load(model_path))
                self.model.eval()
            else:
                raise ValueError(f"没有找到已训练的模型")

        self.model.eval()
        generated_factors = []
        seen_formulas = set()  # 避免重复

        # 准备数据
        X, _ = self.prepare_training_data()

        # 获取所有已有因子值
        all_existing_factors = self.existing_factor_library.get_factor_values_list() if self.existing_factor_library else []

        # 生成因子
        attempts = 0
        pbar = tqdm(total=num_factors, desc="生成因子")

        while len(generated_factors) < num_factors and attempts < num_factors * diversity_attempts * 10:
            attempts += 1

            # 随机选择批次样本
            batch_size = min(32, len(X))
            indices = np.random.choice(len(X), batch_size, replace=False)
            x_batch = torch.FloatTensor(X[indices]).to(self.device)

            # 添加噪声增加多样性
            noise_level = 0.1 * (1 + attempts // 100)  # 逐渐增加噪声
            x_batch = x_batch + torch.randn_like(x_batch) * noise_level

            with torch.no_grad():
                _, factors = self.model(x_batch, self.base_features)

            # 评估每个生成的因子
            for factor_node in factors:
                try:
                    # 计算因子深度
                    factor_node.calculate_depth()

                    # 跳过太简单的因子
                    if factor_node.depth < 2:
                        continue

                    # 获取因子公式
                    formula = factor_node.to_formula()

                    # 检查是否重复
                    if formula in seen_formulas:
                        continue

                    seen_formulas.add(formula)

                    # 计算因子值
                    factor_values = factor_node.evaluate(self.data)

                    # 检查有效性
                    if factor_values.isna().sum() > len(factor_values) * 0.5:
                        continue

                    # 评估因子
                    if 'close' in self.data.columns:
                        existing_for_check = all_existing_factors + [
                            f['values'] for f in generated_factors
                        ]

                        eval_results = self.evaluator.evaluate_factor(
                            factor_values,
                            self.data['close'],
                            existing_for_check
                        )

                        # 检查IC和相关性
                        ic = eval_results['ic']
                        is_redundant = eval_results.get('correlation_check', {}).get('is_redundant', False)

                        if abs(ic) >= min_ic and not is_redundant:
                            factor_info = {
                                'formula': formula,
                                'ic': ic,
                                'stats': eval_results['stats'],
                                'values': factor_values,
                                'depth': factor_node.depth,
                                'timestamp': eval_results['timestamp']
                            }

                            generated_factors.append(factor_info)
                            self.discovered_factors.append(factor_info)

                            pbar.update(1)
                            pbar.set_description(f"生成因子 (最新IC: {ic:.4f})")

                            print(f"\n发现因子: {formula}")
                            print(f"IC: {ic:.4f}, 深度: {factor_node.depth}")

                except Exception as e:
                    # print(f"因子计算失败: {e}")
                    continue

        pbar.close()

        # 按IC排序
        generated_factors.sort(key=lambda x: abs(x['ic']), reverse=True)

        # 保存因子
        self._save_factors(generated_factors)

        print(f"\n成功生成 {len(generated_factors)} 个因子")
        return generated_factors

    # 其他方法保持不变...
    def load_data(self, df: pd.DataFrame = None) -> pd.DataFrame:
        """加载数据"""
        if df is not None:
            self.data = df
        elif self.data_path:
            self.data = pd.read_pickle(self.data_path)
        else:
            raise ValueError("必须提供数据DataFrame或数据路径")

        # 确保数据按日期和股票代码排序
        self.data = self.data.sort_values(['symbol', 'dt']).reset_index()

        # 设置多重索引
        if not isinstance(self.data.index, pd.MultiIndex):
            self.data = self.data.set_index(['symbol', 'dt'])

        print(f"数据加载完成: {len(self.data)} 条记录")
        print(
            f"时间范围: {self.data.index.get_level_values('dt').min()} 到 {self.data.index.get_level_values('dt').max()}")
        print(f"股票数量: {self.data.index.get_level_values('symbol').nunique()}")

        # 计算已有因子
        if self.existing_factor_library.factor_formulas:
            print(f"\n计算 {len(self.existing_factor_library.factor_formulas)} 个已有因子...")
            self.existing_factor_values = self.existing_factor_library.compute_all_factors(self.data)
            print("已有因子计算完成")

            # 评估已有因子
            self._evaluate_existing_factors()

        return self.data

    def _evaluate_existing_factors(self):
        """评估已有因子"""
        print("\n评估已有因子...")

        evaluation_results = []
        for factor_name, factor_info in self.existing_factor_library.factor_values.items():
            if 'close' in self.data.columns:
                eval_result = self.evaluator.evaluate_factor(
                    factor_info['values'],
                    self.data['close']
                )
                eval_result['name'] = factor_name
                eval_result['formula'] = factor_info['formula']
                evaluation_results.append(eval_result)

                # 保存评估结果
                self.existing_factor_library.factor_evaluations[factor_name] = eval_result

        # 保存评估结果到文件
        eval_df = pd.DataFrame(evaluation_results)
        eval_df = eval_df.sort_values('ic', ascending=False)

        eval_path = os.path.join(self.output_dir,
                                 f"{self.project_name}_existing_factors_evaluation.csv")
        eval_df.to_csv(eval_path, index=False)

        print(f"已有因子评估完成，结果保存到: {eval_path}")
        print(f"平均IC: {eval_df['ic'].mean():.4f}")
        print(f"最佳因子IC: {eval_df['ic'].max():.4f}")

    def prepare_training_data(self, lookback: int = 20,
                              forecast_horizon: int = 5,
                              target_type: str = 'return',
                              use_existing_factors: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """准备训练数据"""
        # 确保有未来收益数据
        if 'close' not in self.data.columns:
            raise ValueError("数据中必须包含'close'列（未来一期收益）")

        # 选择特征列
        feature_cols = [col for col in self.base_features if col in self.data.columns]

        # 获取原始K线数据（不标准化）
        raw_features = self.data[feature_cols].copy()

        # 只为神经网络训练准备标准化数据
        nn_features = raw_features.values
        nn_features = (nn_features - np.nanmean(nn_features, axis=0)) / (np.nanstd(nn_features, axis=0) + 1e-8)

        # 如果使用已有因子
        if use_existing_factors and self.existing_factor_values is not None:
            existing_features = self.existing_factor_values.values
            existing_features = (existing_features - np.nanmean(existing_features, axis=0)) / (
                    np.nanstd(existing_features, axis=0) + 1e-8
            )
            nn_features = np.concatenate([nn_features, existing_features], axis=1)
            print(f"使用 {existing_features.shape[1]} 个已有因子作为额外特征")

        # 保存原始特征用于因子计算
        self.raw_features_for_factor_calc = raw_features

        # 创建时序样本
        X, y = [], []

        # 按股票分组处理
        for symbol in self.data.index.get_level_values('symbol').unique():
            symbol_mask = self.data.index.get_level_values('symbol') == symbol
            symbol_nn_data = nn_features[symbol_mask]
            symbol_data = self.data[symbol_mask].sort_index()

            # 获取该股票的未来收益
            symbol_n1b = symbol_data['close'].shift(-1) / symbol_data['close'] -1

            # 创建样本
            for i in range(lookback, len(symbol_nn_data) - 1):  # -1是因为需要n1b
                # X是标准化后的数据（用于神经网络）
                X.append(symbol_nn_data[i - lookback:i])

                # y是未来收益
                if target_type == 'return':
                    # 直接使用n1b作为目标
                    y_value = symbol_n1b[i]
                elif target_type == 'direction':
                    # 预测涨跌方向
                    y_value = 1 if symbol_n1b[i] > 0 else 0
                elif target_type == 'rank':
                    # 暂时存储n1b，后续转换为排名
                    y_value = symbol_n1b[i]
                else:
                    y_value = symbol_n1b[i]

                # 只添加有效的y值
                if not np.isnan(y_value):
                    y.append(y_value)
                else:
                    X.pop()  # 如果y无效，移除对应的X

        X, y = np.array(X), np.array(y)

        # 移除包含nan的样本
        valid_mask = ~np.isnan(y)
        X = X[valid_mask]
        y = y[valid_mask]

        print(f"准备了 {len(X)} 个训练样本")
        print(f"目标类型: {target_type}, 均值: {np.mean(y):.4f}, 标准差: {np.std(y):.4f}")

        return X, y

    def _save_factors(self, factors: List[Dict]):
        """保存因子"""
        # 保存因子公式
        formulas = [{'formula': f['formula'], 'ic': f['ic']} for f in factors]

        formula_path = os.path.join(self.output_dir,
                                    f"{self.project_name}_generated_factors.json")
        with open(formula_path, 'w') as f:
            json.dump(formulas, f, indent=2)

        # 保存因子值
        factor_values = pd.DataFrame({
            f"generated_factor_{i}": f['values']
            for i, f in enumerate(factors)
        })

        values_path = os.path.join(self.output_dir,
                                   f"{self.project_name}_generated_factor_values.pkl")
        factor_values.to_pickle(values_path)

        print(f"生成的因子已保存到: {self.output_dir}")

    def generate_report(self):
        """生成因子挖掘报告"""
        report = {
            'project_name': self.project_name,
            'timestamp': datetime.now().isoformat(),
            'data_info': {
                'total_records': len(self.data),
                'date_range': [
                    str(self.data.index.get_level_values('dt').min()),
                    str(self.data.index.get_level_values('dt').max())
                ],
                'num_symbols': self.data.index.get_level_values('symbol').nunique()
            },
            'existing_factors': {
                'count': len(self.existing_factor_library.factor_formulas),
                'average_ic': np.mean([
                    eval_result.get('ic', 0)
                    for eval_result in self.existing_factor_library.factor_evaluations.values()
                ]) if self.existing_factor_library.factor_evaluations else 0,
                'best_factors': sorted([
                    {
                        'formula': info['formula'],
                        'ic': eval_result.get('ic', 0)
                    }
                    for name, info in self.existing_factor_library.factor_values.items()
                    if name in self.existing_factor_library.factor_evaluations
                    for eval_result in [self.existing_factor_library.factor_evaluations[name]]
                ], key=lambda x: x['ic'], reverse=True)[:5]
            },
            'discovered_factors': {
                'count': len(self.discovered_factors),
                'details': [
                    {
                        'formula': f['formula'],
                        'ic': f['ic'],
                        'stats': f['stats']
                    }
                    for f in self.discovered_factors
                ]
            }
        }

        report_path = os.path.join(self.output_dir,
                                   f"{self.project_name}_complete_report.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"完整报告已生成: {report_path}")

        return report



def get_stock_data(
        symbol: str,
        sdt: str = "20150101",
        edt: str = "20220101",
        data_dir: str = "/Users/honglin/PycharmProjects/factor_mining/nasdaq_stocks_data_top20",
) -> pd.DataFrame:
    """
    获取股票数据

    Args:
        symbol: 股票代码，例如 'AAPL'
        sdt: 起始日期，格式为 'YYYYMMDD'
        edt: 结束日期，格式为 'YYYYMMDD'
        data_dir: 数据目录

    Returns:
        DataFrame: 股票数据
    """
    try:
        # 构建文件路径
        file_path = os.path.join(data_dir, f"{symbol}.feather")

        # 检查文件是否存在
        if not os.path.exists(file_path):
            logger.warning(f"找不到股票数据文件: {file_path}")
            return pd.DataFrame()

        # 读取CSV文件


        df = pd.read_feather(file_path)
        df = df.sort_values(['symbol', 'dt'])
        df['returns'] = df['close'].pct_change(1)
        df['vwap'] = df['vwap'].fillna((df['close'] + df['open']) / 2)
        df['vol'] = df['vol'].fillna(0)
        df['amount'] = df['amount'].fillna((df['vwap'] * df['vol']) / 2)
        df['price']=df['close']
        # share_cols = ['total_share', 'free_share']
        # for col in share_cols:
        #     df[col] = df.groupby('symbol')[col].transform(
        #         lambda x: x.ffill().bfill()
        #     )
        df['total_share'] = df['total_share'].fillna(0).astype('float64')
        df['free_share'] = df['free_share'].fillna(0)
        mask_no_shares = df['total_share'].isna() & df['total_mv'].notna()
        df.loc[mask_no_shares, 'total_share'] = (
                df.loc[mask_no_shares, 'close'] * df.loc[mask_no_shares, 'total_share']
        ).astype('float64')
        df['free_share'] = df['free_share'].fillna(df['total_share'] * 0.8)
        df['total_mv'] = df['total_mv'].fillna(df['close'] * df['total_share'])
        df['free_mv'] = df['free_mv'].fillna(df['close'] * df['free_share'])
        df['turnover_ratio'] = df['turnover_ratio'].fillna(
            pd.Series(
                np.where(df['free_share'] > 0,
                         df['vol'] / df['free_share'] * 100,
                         0),
                index=df.index
            )
        )
        df['turnover_ratio'] = df['turnover_ratio'].clip(0, 100)

        # 6.2 市值必须为正
        df['total_mv'] = df['total_mv'].clip(lower=0)
        df['free_mv'] = df['free_mv'].clip(lower=0)

        # 6.3 流通股本不能大于总股本
        df['free_share'] = np.minimum(df['free_share'], df['total_share'])
        df.fillna(0, inplace=True)
        # 确保所有必需的列都存在
        required_columns = [
            "dt", "symbol", "close", "open", "high", "low", "pre_close", "returns",
            "vol", "amount", "vwap", "turnover_ratio", "free_share", "total_share",
            "free_mv", "total_mv"
        ]

        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            logger.error(f"数据缺少必需列: {missing_cols}")
            return pd.DataFrame()

        # 转换日期格式
        df["dt"] = pd.to_datetime(df["dt"])

        df["industry"] = df["symbol"].apply(lambda x: INDUSTRY_MAP_10.get(x, "Other"))
        # 筛选日期范围
        start_date = pd.to_datetime(sdt)
        end_date = pd.to_datetime(edt)
        mask = (df["dt"] >= start_date) & (df["dt"] < end_date)
        df = df[mask].copy()

        # 按日期排序
        df = df.sort_values("dt").reset_index(drop=True)

        return df

    except Exception as e:
        logger.exception(f"读取股票数据失败: {symbol}")
        return pd.DataFrame()
# 使用示例
if __name__ == "__main__":
    # 定义已有因子


    # 创建项目，传入已有因子
    project = FactorMiningProject(
        project_name="alpha_factor_mining"
    )

    rows = []
    for symbol in tqdm(CODES_10, desc="计算因子", unit="只"):
        try:
            # 获取股票数据，训练集
            df = get_stock_data(
                symbol,
                sdt='2015-01-01',
                edt='2025-06-01',
            )

            # 检查数据量
            if len(df) < 300:
                logger.warning(f"{symbol} 数据量不足")
                continue

            rows.append(df)

        except Exception as e:
            logger.exception(f"读取数据失败：{symbol}: {e}")

    df = pd.concat(rows)
    df = df.set_index(['symbol','dt']).sort_index()

    project.load_data(df)

    # 训练模型（使用已有因子作为额外特征）
    # print("\n开始训练模型...")
    train_losses, val_losses = project.train_model(epochs=50, use_existing_factors=True)

    # 生成新因子
    print("\n开始生成新因子...")
    new_factors = project.generate_factors(num_factors=10, min_ic=0.01)

    # 生成报告
    print("\n生成完整报告...")
    report = project.generate_report()

    print("\n因子挖掘完成!")
    print(f"生成新因子数量: {len(new_factors)}")
