import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_min, ts_rank, ts_corr, multiply, add, divide, subtract,adv,ts_decay_linear, ts_delta, ts_delay, ts_sum, signed_power, sqrt

def factor_0101(data, **kwargs):
    """
    数学表达式: ((rank(ts_decay_linear(ts_corr(vwap, ts_delta(high, 1), 5.64), 20.04)) * ts_rank(ts_corr(ts_rank(close, 19.62), adv20, 18.09), 2.70)) / (ts_sum(signed_power((ts_delta(close, 1) / ts_delay(close, 1)), 2), 250) + 1)) * -1
    中文描述: 本因子旨在捕捉市场价格趋势、波动性以及成交量之间的多维度关系。它结合了多个参考因子的核心思想，通过创新的组合方式，试图在趋势追踪、反转识别和波动率考量之间找到平衡点。

    具体而言，因子计算包含以下主要部分：
    1.  **价格趋势与高点波动的线性衰减相关性排序**：首先，计算vwap与最高价一日变化量的5日相关性，并对该相关性进行20日线性衰减处理，最后进行排序。这一部分借鉴了因子(factor_0076)和(factor_0093)中对价格和波动性进行衰减和排序的思路，旨在捕捉近期价格动量与短期大幅波动的关系。
    2.  **收盘价排名与成交量相关性的时序排名**：计算20日收盘价排名与20日平均成交额的18日相关性，并对该相关性进行3日时序排名。这部分融合了因子(factor_0093)中对价格和成交量之间关系的时序考量，以及因子(factor_0047)和(factor_0076)中对成交量的关注，以捕捉量价之间的共振效应。
    3.  **长期波动率调整**：使用因子(factor_0047)中计算的长期（250天）收盘价变化率平方和作为分母进行调整。这一部分旨在通过考虑股票本身的长期波动率来规范化因子值，避免因单纯的价格波动引起的误判，并增加因子的鲁棒性。

    **组合逻辑创新**：
    -   将价格趋势与短期波动（高点变化）的相关性与收盘价和成交量的长期相关性进行乘积运算，以综合考量不同周期和维度的量价关系。
    -   引入长期波动率作为分母进行调整，使得因子在判断短期动量和趋势时，能够兼顾股票本身的风险特征，避免高波动性股票对因子值的过度影响。分母加1是为了防止除以0的情况发生。
    -   最后乘上-1，使得因子值与预期表现方向保持一致。如果因子值较高（负值绝对值大），可能预示着积极的趋势和量价配合；反之，可能预示着负面信号。

    **应用场景**：
    -   **动量与反转策略**：因子值高（负值绝对值大）可能表明股票处于较强的上升趋势且量价配合良好，可用于动量策略；若因子值持续较低（负值绝对值小，甚至转正）可能预示趋势反转或动能衰竭。
    -   **风险管理**：结合长期波动率的调整，有助于识别那些短期表现强劲但长期波动相对可控的股票，辅助风险平价组合的构建。
    -   **增强因子组合**：该因子可作为多因子模型中的一个组成部分，与其他类型的因子（如价值、成长）结合使用，以提高整体模型的预测能力和收益稳定性。
    """

    # 部分1: 价格趋势与高点波动的线性衰减相关性排序
    # ts_delta(high, 1)
    delta_high = ts_delta(data['high'], 1)
    # ts_corr(vwap, ts_delta(high, 1), 5.64)
    corr_vwap_delta_high = ts_corr(data['vwap'], delta_high, d=5.64)
    # ts_decay_linear(ts_corr(vwap, ts_delta(high, 1), 5.64), 20.04)
    decay_linear_corr_price_high = ts_decay_linear(corr_vwap_delta_high, d=20.04)
    # rank(ts_decay_linear(ts_corr(vwap, ts_delta(high, 1), 5.64), 20.04))
    rank_decay_corr = rank(decay_linear_corr_price_high)

    # 部分2: 收盘价排名与成交量相关性的时序排名
    # ts_rank(close, 19.62)
    ts_rank_close = ts_rank(data['close'], d=19.62)
    # adv20 (近似adv60, d=4.02992, 但这里用20日平均成交量作为adv)
    adv20 = adv(data['vol'], d=20)
    # ts_corr(ts_rank(close, 19.62), adv20, 18.09)
    corr_rank_close_adv = ts_corr(ts_rank_close, adv20, d=18.09)
    # ts_rank(ts_corr(ts_rank(close, 19.62), adv20, 18.09), 2.70)
    ts_rank_corr_volume = ts_rank(corr_rank_close_adv, d=2.70)

    # 部分3: 长期波动率调整
    # ts_delta(close, 1)
    delta_close = ts_delta(data['close'], 1)
    # ts_delay(close, 1)
    delay_close = ts_delay(data['close'], 1)
    # (ts_delta(close, 1) / ts_delay(close, 1))
    divide_delta_delay = divide(delta_close, delay_close)
    # signed_power((ts_delta(close, 1) / ts_delay(close, 1)), 2)
    power_divide_delta_delay = signed_power(divide_delta_delay, 2)
    # ts_sum(signed_power((ts_delta(close, 1) / ts_delay(close, 1)), 2), 250)
    sum_power_volatility = ts_sum(power_divide_delta_delay, d=250)

    # 组合计算
    # numerator = (rank(ts_decay_linear(ts_corr(vwap, ts_delta(high, 1), 5.64), 20.04)) * ts_rank(ts_corr(ts_rank(close, 19.62), adv20, 18.09), 2.70))
    numerator = multiply(rank_decay_corr, ts_rank_corr_volume)

    # denominator = (ts_sum(signed_power((ts_delta(close, 1) / ts_delay(close, 1)), 2), 250) + 1)
    denominator = add(sum_power_volatility, 1)

    # Factor = (numerator / denominator) * -1
    factor = multiply(divide(numerator, denominator), -1)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
