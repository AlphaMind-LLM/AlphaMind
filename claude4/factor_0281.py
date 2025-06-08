import inspect
import os
import sys
paren_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(paren_dir)
from operators import ts_scale, ts_sum, divide, ts_delta, ts_delay, multiply, ts_corr, rank, subtract, add, signed_power, ts_decay_linear
import numpy as np

def factor_0281(data, **kwargs):
    """
    数学表达式: subtract(multiply(ts_scale(ts_sum(divide(ts_delta(close, 1), ts_delay(close, 1)), 7)), ts_corr(rank(vol), rank(vwap), 5)), ts_scale(ts_decay_linear(signed_power(rank(subtract(add(low, open), multiply(2, vwap))), 2), 10)))
    中文描述: 该因子旨在捕捉短期动量、量价背离和价格极端波动的综合影响，并尝试通过量价关系的动态变化来提升因子有效性。第一部分通过计算过去7天收益率之和的标准化值，捕捉短期价格动量，并将其与过去5天成交量和成交均价相关性（排秩后）相乘，以识别动量是否得到成交量的有效确认。第二部分计算了（最低价+开盘价-两倍VWAP）的排秩、平方后，再进行10天线性衰减加权，并标准化，用于衡量价格偏离均衡状态的极端程度。最后，将第一部分与第二部分相减。该因子值越高，可能表示股票在短期内具有较强的、得到成交量确认的上涨动量，并且价格偏离程度相对较小，这可能预示着未来股价的持续上涨。反之，因子值越低，可能预示着上涨动量不足、量价背离严重或价格处于过度波动状态，可能面临调整或反转。
    应用场景：
    1. 趋势跟踪策略：选择因子值持续上升的股票，预期其价格将持续上涨。
    2. 反转策略：识别因子值达到极值后可能出现的趋势反转机会。
    3. 结合其他指标：与其他基本面或技术指标结合使用，提高选股模型的准确性和鲁棒性。
    """

    # 第一部分：短期动量与量价确认
    # 1. 计算日收益率：ts_delta(close, 1) / ts_delay(close, 1)
    daily_returns = divide(ts_delta(data['close'], 1), ts_delay(data['close'], 1))
    # 2. 计算过去7天日收益率之和：ts_sum(daily_returns, 7)
    sum_returns_7d = ts_sum(daily_returns, 7)
    # 3. 对部分结果进行标准化：ts_scale(sum_returns_7d)
    scaled_sum_returns = ts_scale(sum_returns_7d)

    # 4. 计算成交量和成交均价排秩后的相关性：ts_corr(rank(vol), rank(vwap), 5)
    rank_vol = rank(data['vol'])
    rank_vwap = rank(data['vwap'])
    corr_vol_vwap = ts_corr(rank_vol, rank_vwap, 5)

    # 5. 第一部分结果相乘
    part1 = multiply(scaled_sum_returns, corr_vol_vwap)

    # 第二部分：价格极端偏离
    # 1. 计算 (low + open) - (2 * vwap)
    price_diff = subtract(add(data['low'], data['open']), multiply(2, data['vwap']))
    # 2. 对结果进行排秩：rank(price_diff)
    rank_price_diff = rank(price_diff)
    # 3. 对排秩结果进行平方并保持符号：signed_power(rank_price_diff, 2)
    signed_power_rank_price_diff = signed_power(rank_price_diff, 2)
    # 4. 线性衰减加权：ts_decay_linear(signed_power_rank_price_diff, 10)
    decay_linear_price_diff = ts_decay_linear(signed_power_rank_price_diff, 10)
    # 5. 对部分结果进行标准化：ts_scale(...)
    part2 = ts_scale(decay_linear_price_diff)

    # 最终因子：第一部分减去第二部分
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
