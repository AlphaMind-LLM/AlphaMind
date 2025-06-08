import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_delta, ts_std_dev, ts_corr, sign, add, subtract, multiply, ts_rank, abs, ts_delay

def factor_0278(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_decay_linear(ts_delta(vwap - close, 8), 8), ts_std_dev(volume, 30)))) + (sign(ts_corr(ts_rank(high, 10), ts_delta(low, 7), 15))) * ts_rank(abs(close - ts_delay(close, 20)), 20)
    描述: VolPriceMomentumReversal旨在通过结合价格重心偏离、成交量波动性、高低点相对排名以及价格长周期变动幅度，来识别潜在的短期动量反转机会。该因子由三大部分构成：

    第一部分（-1 * rank(add(ts_decay_linear(ts_delta(vwap - close, 8), 8), ts_std_dev(volume, 30))))：
    - `ts_delta(vwap - close, 8)`: 计算VWAP与收盘价之差的8日差分，衡量短期价格重心偏离收盘价的程度。VWAP代表了当天交易的平均成本。
    - `ts_decay_linear(..., 8)`: 对上述差分进行8日线性衰减，赋予近期数据更大的权重，捕捉短期价格偏离的强度和持续性。
    - `ts_std_dev(volume, 30)`: 计算30日成交量标准差，衡量成交量的波动性或异常活跃度。高波动性可能预示着市场情绪的剧烈变化。
    - `add(...)`: 将价格偏离的线性衰减值与成交量标准差相加，综合考量价格异动和成交量配合。
    - `rank(...)`: 对综合值进行排名，识别那些价格重心出现显著偏离且伴随高成交量波动的股票。
    - `-1 * ...`: 对排名取负，使得因子值较高时，表示价格重心向下偏离或成交量异常活跃，暗示可能存在超卖情况，潜在反转。

    第二部分（sign(ts_corr(ts_rank(high, 10), ts_delta(low, 7), 15)))：
    - `ts_rank(high, 10)`: 计算10日最高价的相对排名，反映最高价在短期内的强势程度。
    - `ts_delta(low, 7)`: 计算7日最低价的差分，衡量短期最低价的变化趋势。
    - `ts_corr(..., 15)`: 计算最高价排名与最低价变化之间的15日相关性。正相关可能意味着高低点同向运动，趋势延续；负相关则可能暗示高点抗拒低点变化，有反转迹象。
    - `sign(...)`: 取相关性的符号，判断高低点联动关系的方向。

    第三部分（ts_rank(abs(close - ts_delay(close, 20)), 20)）：
    - `ts_delay(close, 20)`: 获取20日前的收盘价。
    - `abs(close - ts_delay(close, 20))`: 计算当前收盘价与20日收盘价的绝对差值，衡量20日内的价格变动幅度，反映中长期波动的强度。
    - `ts_rank(..., 20)`: 对上述价格变动幅度进行20日排名，识别近期有较大绝对价格变动的股票。

    最终，因子通过第一部分的负排名捕捉潜在的超卖/超买导致的短期反转信号，结合第二部分的符号修正（判断高低点联动强化反转信号），并乘以第三部分的价格波动率排名。这意味着我们不仅关注短期的量价背离，还考虑了市场结构和中长期价格波动程度。高因子值可能预示着在经历一定幅度价格波动后，短期量价关系出现有利于反转的信号。

    应用场景:
    1. 短期反转交易：因子值较高可能预示着股票因短期超卖或超买而即将反转，提供买入（对冲超卖）或卖出（对冲超买）信号。
    2. 结合量价分析：该因子综合考虑了VWAP、收盘价、成交量、最高价和最低价，对量价关系的判断更为全面，有助于识别健康的市场趋势和潜在的背离。
    3. 动量反转结合波动性：适用于识别那些在经历了一定波动并显示出短期动能减弱或反转迹象的股票，为捕捉超跌反弹或顶部反转提供依据。
    4. 辅助风控：异常高的因子值可能提示市场情绪过于极端，需关注潜在风险。
    """

    # 第一部分：价格重心偏离和成交量波动性反转信号
    vwap_minus_close_delta = ts_delta(subtract(data['vwap'], data['close']), d=8)
    decayed_vwap_close_delta = ts_decay_linear(vwap_minus_close_delta, d=8)
    vol_std_dev = ts_std_dev(data['vol'], d=30)
    combined_part1_raw = add(decayed_vwap_close_delta, vol_std_dev)
    rank_part1 = rank(combined_part1_raw)
    neg_rank_part1 = -1 * rank_part1

    # 第二部分：高低点联动关系
    high_rank = ts_rank(data['high'], d=10)
    low_delta = ts_delta(data['low'], d=7)
    corr_high_rank_low_delta = ts_corr(high_rank, low_delta, d=15)
    sign_part2 = sign(corr_high_rank_low_delta)

    # 第三部分：长周期价格波动幅度
    abs_close_delta_20 = abs(subtract(data['close'], ts_delay(data['close'], d=20)))
    rank_abs_close_delta_20 = ts_rank(abs_close_delta_20, d=20)

    # 最终因子表达式
    factor = add(neg_rank_part1, multiply(sign_part2, rank_abs_close_delta_20))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
