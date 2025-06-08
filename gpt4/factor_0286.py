import inspect
import numpy as np
from operators import signed_power, subtract, multiply, ts_corr, divide, rank, add, ts_std_dev, ts_decay_linear

def factor_0286(data, **kwargs):
    """
    数学表达式: divide(rank(multiply(signed_power(subtract(close, open), 3), ts_corr(high, vol, 5))), rank(add(ts_std_dev(returns, 10), ts_decay_linear(ts_std_dev(open, 8), 5))))
    中文描述: VolatilityWeightedPriceVolumeMomentum因子旨在捕捉价格日内动能与量价关系的协同效应，并结合市场波动性和开盘价稳定性进行加权。创新的地方在于分子结合了日内开收盘价差异的三次方（放大日内强劲动能）和最高价与成交量的相关性（验证量价配合），而分母则整合了长期收益率波动和开盘价波动率的线性衰减（衡量市场整体不稳定性和开盘价的风险敏感度）。

    - **分子（价格-量价动能）**: `rank(multiply(signed_power(subtract(close, open), 3), ts_corr(high, vol, 5)))` 这部分强调了强劲的日内多空博弈结果（通过收盘价与开盘价的差异放大）与最高价和成交量的协同效应（如果高价伴随放量，表明趋势得到市场确认）。使用`signed_power`可以同时捕捉上涨和下跌的强劲动能。分子值越大（排名越靠前），表示日内动能越强且量价配合越积极。
    - **分母（波动性加权）**: `rank(add(ts_std_dev(returns, 10), ts_decay_linear(ts_std_dev(open, 8), 5)))` 这部分作为波动性调整项。`ts_std_dev(returns, 10)` 衡量了过去10天收益率的整体波动性，代表了市场的不确定性。`ts_decay_linear(ts_std_dev(open, 8), 5)` 则关注近期开盘价的波动率，它能反映市场情绪在开盘时的敏感度和稳定性，尤其强调近期数据的影响。分母值越大（排名越靠前），表示市场整体波动性越高或开盘价稳定性越差，因子对其的权重调整越大。

    **因子逻辑**: 该因子通过将经过量价配合验证的日内价格动能，除以受整体市场和开盘不确定性影响的“波动权重”，力图在不同市场环境下标准化动能信号。因子值越小，可能预示着在相对稳定的市场环境下，股票展现出较强的日内动能和积极的量价互动，暗示未来的上涨潜力；反之，因子值越大，可能意味着动能信号不明确或者市场环境动荡，风险较高。

    **应用场景**:
    1.  **短期趋势跟踪**: 因子值较小（负向或接近0）时，可能表明股票具有较强的上涨趋势，适合进行短线买入或趋势跟踪策略。
    2.  **反转信号**: 当因子值从一个极端迅速反向变化时，可能预示着股价短期趋势的反转。
    3.  **波动率环境下的动量评估**: 能够识别在不同市场波动率情境下，哪些股票的动能信号更为“纯粹”和可靠，可用于调整持仓或作为风险控制的参考。
    4.  **机器学习特征**: 可作为预测股票收益率的机器学习模型的输入特征，捕捉多维度市场行为的复杂关系。
    """

    # 分子部分：价格-量价动能
    # 计算 (close - open) 并取三次方，保留符号
    close_minus_open_cubed = signed_power(subtract(data['close'], data['open']), 3)
    
    # 计算 high 和 vol 在过去5天内的相关性
    corr_high_vol_5 = ts_corr(data['high'], data['vol'], d=5)
    
    # 将两者相乘
    price_volume_momentum = multiply(close_minus_open_cubed, corr_high_vol_5)
    
    # 对分子部分进行排序
    ranked_numerator = rank(price_volume_momentum, rate=2)

    # 分母部分：波动性加权
    # 计算 returns 在过去10天内的标准差
    std_dev_returns_10 = ts_std_dev(data['returns'], d=10)
    
    # 计算 open 在过去8天内的标准差，并进行5天线性衰减
    std_dev_open_8 = ts_std_dev(data['open'], d=8)
    decayed_std_dev_open = ts_decay_linear(std_dev_open_8, d=5)
    
    # 将波动性指标相加
    volatility_components_sum = add(std_dev_returns_10, decayed_std_dev_open)
    
    # 对分母部分进行排序
    ranked_denominator = rank(volatility_components_sum, rate=2)

    # 计算最终因子
    factor = divide(ranked_numerator, ranked_denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
