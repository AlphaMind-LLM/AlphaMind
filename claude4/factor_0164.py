import inspect
import numpy as np
from operators import rank, ts_delay, sign, ts_sum, abs, subtract, divide, multiply, ts_decay_linear, ts_corr

def factor_0164(data, **kwargs):
    """
    数学表达式: (rank(ts_decay_linear(ts_corr(close, ts_delay(close, 1), 5), 3)) * ts_sum(abs(sign(close - ts_delay(close, 1))), 5) / (ts_sum(volume, 20) + 1e-6)) - rank(ts_corr(vwap, ts_sum(volume, 10), 5))
    中文描述: 这是一个创新性的量价趋势动量因子，它结合了短期价格趋势的反转强度、成交量加权以及VWAP与成交量之间的相关性。首先，它计算过去5天收盘价与前一日收盘价相关性的线性衰减排名，并乘以过去5天每日收盘价变化方向的绝对值总和，再除以过去20天总成交量（为避免除以零，分母加了一个很小的数），这部分衡量带有趋势反转信号的短期量价配合强度。接着，从这部分数值中减去VWAP与过去10天成交量总和在过去5天里的相关性排名。VWAP与成交量的相关性旨在捕捉资金流入流出对价格的影响。最终的因子值综合反映了短期趋势反转的强度，以及支持或反对这一反转的资金流向。正值可能表示短期内存在伴随成交量活跃和VWAP与成交量积极相关性的反转机会；负值则可能指示相反的情况。应用场景：1. 短期反转与动量结合策略：寻找因子值从负转正（或低位向高位变化）且VWAP与成交量关系积极的股票，捕捉潜在的短期上涨机会。2. 量价行为分析：评估价格趋势与成交量变化、资金流向的一致性或背离，尤其是在市场情绪波动时。3. 风险管理辅助：极端因子值可能提示市场短期过热或过度悲观，作为调整交易仓位的参考。
    """

    # 参考 factor_0029 和 factor_0032, 新增了VWAP和volume的互动，并对相关性进行线性衰减

    # 第一部分：短期趋势反转强度与成交量加权
    # 计算 ts_delay(close, 1)
    ts_delay_close_1 = ts_delay(data['close'], 1)

    # 计算 ts_corr(close, ts_delay(close, 1), 5)
    corr_close_delay = ts_corr(data['close'], ts_delay_close_1, d=5)

    # 计算 ts_decay_linear(ts_corr(close, ts_delay(close, 1), 5), 3)
    decayed_corr = ts_decay_linear(corr_close_delay, d=3)

    # 计算 rank(ts_decay_linear(ts_corr(close, ts_delay(close, 1), 5), 3))
    rank_decayed_corr = rank(decayed_corr)

    # 计算 sign(close - ts_delay(close, 1))
    sign_close_diff = sign(subtract(data['close'], ts_delay_close_1))

    # 计算 abs(sign(close - ts_delay(close, 1)))
    abs_sign_close_diff = abs(sign_close_diff)

    # 计算 ts_sum(abs(sign(close - ts_delay(close, 1))), 5)
    ts_sum_abs_sign = ts_sum(abs_sign_close_diff, d=5)

    # 计算 ts_sum(volume, 20)
    ts_sum_volume_20 = ts_sum(data['vol'], d=20)

    # 计算第一部分的最终结果
    # 加上一个很小的数，避免除以零
    part1 = divide(multiply(rank_decayed_corr, ts_sum_abs_sign), (ts_sum_volume_20 + 1e-6))

    # 第二部分：VWAP与成交量相关性
    # 计算 ts_sum(volume, 10)
    ts_sum_volume_10 = ts_sum(data['vol'], d=10)

    # 计算 ts_corr(vwap, ts_sum(volume, 10), 5)
    vwap_vol_corr = ts_corr(data['vwap'], ts_sum_volume_10, d=5)

    # 计算 rank(ts_corr(vwap, ts_sum(volume, 10), 5))
    rank_vwap_vol_corr = rank(vwap_vol_corr)

    # 最终因子值
    factor = subtract(part1, rank_vwap_vol_corr)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
