import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_sum, ts_decay_linear, add, subtract, signed_power

def factor_0196(data, **kwargs):
    """
    数学表达式: subtract(rank(ts_decay_linear(ts_corr(ts_delta(close, 1), ts_sum(vwap, 20), 10), 5)), rank(ts_decay_linear(signed_power(ts_delta(add(open, close), 1), 3), 15)))
    中文描述: 本因子旨在捕捉市场价格动量、交易强度与价格分布偏度的综合信息。其核心思想是结合短期价格变化与长期Vwap累积形成的趋势，并引入价格日内变化的偏度来识别异常波动。因子由两个主要部分构成：第一部分是收盘价日变化与20日vwap之和在10天内的相关性经过5天线性衰减后的排名，这部分旨在衡量价格动量与长期交易强度的一致性，通过线性衰减赋予近期数据更高权重。第二部分是开盘价与收盘价之和的日变化的三次方，经过15天线性衰减后的排名，这部分旨在捕捉日内价格变化的偏度或异常波动，三次方操作可以放大尾部风险或机会。最终的因子值通过两个排名之差来体现，可以识别那些在动量和交易强度上表现积极，但在日内价格走势上又相对稳定或具有特定偏度的股票。因子值越高，可能预示着股票动能强劲且日内波动结构良好，适合趋势跟踪；因子值较低可能提示潜在的风险或趋势的减弱。
    应用场景：
    1. 趋势增强策略：筛选因子值较高的股票，结合其强劲的动量和健康的波动结构，进行趋势跟踪。
    2. 风险规避：因子值出现异常下降，可能意味着价格行为的偏离或市场的不稳定性增加。
    3. 多因子组合：与其他基本面或估值因子结合使用，构建更稳健的投资组合，提升选股能力。
    """

    # 第一部分：价格动量与长期交易强度一致性
    # 1. 计算 ts_delta(close, 1)
    delta_close = ts_delta(data['close'], 1)
    # 2. 计算 ts_sum(vwap, 20)
    sum_vwap_20 = ts_sum(data['vwap'], 20)
    # 3. 计算 ts_corr(ts_delta(close, 1), ts_sum(vwap, 20), 10)
    corr_delta_close_sum_vwap = ts_corr(delta_close, sum_vwap_20, 10)
    # 4. 计算 ts_decay_linear(corr_delta_close_sum_vwap, 5)
    decay_corr_part1 = ts_decay_linear(corr_delta_close_sum_vwap, 5)
    # 5. 计算 rank(decay_corr_part1)
    rank_part1 = rank(decay_corr_part1, rate=2)

    # 第二部分：日内价格变化偏度
    # 1. 计算 add(open, close)
    open_plus_close = add(data['open'], data['close'])
    # 2. 计算 ts_delta(open_plus_close, 1)
    delta_open_plus_close = ts_delta(open_plus_close, 1)
    # 3. 计算 signed_power(delta_open_plus_close, 3)
    signed_power_delta = signed_power(delta_open_plus_close, 3)
    # 4. 计算 ts_decay_linear(signed_power_delta, 15)
    decay_signed_power_part2 = ts_decay_linear(signed_power_delta, 15)
    # 5. 计算 rank(decay_signed_power_part2)
    rank_part2 = rank(decay_signed_power_part2, rate=2)

    # 最终因子表达式
    factor = subtract(rank_part1, rank_part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()