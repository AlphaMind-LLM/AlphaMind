import inspect
from operators import rank, ts_corr, ts_delta, ts_decay_linear, ts_max, adv, ts_std_dev, ts_scale, add, arc_tan, multiply
import numpy as np
import pandas as pd

def factor_0223(data, **kwargs):
    # 借鉴Factor_0010和Factor_0202，关注VWAP与成交量的关系，并引入衰减相关性
    # 1. 计算 ts_max(vwap, 5) - 短期VWAP最大值
    vwap_max_5 = ts_max(data['vwap'], d=5)
    # 2. 对短期VWAP最大值进行排名
    rank_vwap_max_5 = rank(vwap_max_5)

    # 3. 计算 adv(vol, 60) - 长期平均成交量
    adv_60 = adv(data['vol'], d=60)
    # 4. 对长期平均成交量进行排名
    rank_adv_60 = rank(adv_60)

    # 5. 计算 ts_corr(rank_vwap_max_5, rank_adv_60, 10) - 短期vwap高点排名与长期成交量排名相关性
    # 调整d参数为整数，符合算子要求
    corr_momentum_liquidity = ts_corr(rank_vwap_max_5, rank_adv_60, d=10)

    # 6. 计算 ts_decay_linear(corr_momentum_liquidity, 20) - 衰减相关性
    # 调整d参数为整数，符合算子要求
    decay_corr = ts_decay_linear(corr_momentum_liquidity, d=20)
    # 7. 对衰减后的相关性进行排名
    term1 = rank(decay_corr)

    # 借鉴Factor_0100，但创新性地使用(close + open)的变化，并用arc_tan平滑处理
    # 8. 计算 add(close, open) - 收盘价与开盘价之和
    close_plus_open = add(data['close'], data['open'])
    # 9. 计算 ts_delta(close_plus_open, 3) - 短期(close+open)的变化量
    # 调整d参数为整数，符合算子要求
    delta_price_sum = ts_delta(close_plus_open, d=3)
    # 10. 对变化量取反正切，平滑处理极端值，并使其分布更均匀
    term2 = arc_tan(delta_price_sum)

    # 11. 计算 ts_std_dev(returns, 10) - 过去10天收益率的标准差
    std_dev_returns = ts_std_dev(data['returns'], d=10)
    # 12. 计算 ts_scale(std_dev_returns, 5) - 标准化波动率
    scaled_volatility = ts_scale(std_dev_returns, d=5)

    # 组合因子: ((term1 + term2) * scaled_volatility)
    # 将衰减相关性排名与经过平滑处理的日内价格变化相加，强调两者的协同作用
    # 乘以标准化波动率，使得因子在市场波动较大时权重更高。
    base_factor = add(term1, term2)
    factor = multiply(base_factor, scaled_volatility)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()