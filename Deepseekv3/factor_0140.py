import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import rank, ts_decay_linear, ts_corr, ts_rank, ts_min, adv, add, ts_delta, abs, subtract, divide, multiply

def factor_0140(data, **kwargs):
    """
    数学表达式: subtract(rank(ts_decay_linear(ts_corr(ts_rank(vwap, 7.3), ts_rank(adv(vol, 10), 25.1), 9.6), 7.5)), ts_min(rank(ts_decay_linear(abs(ts_delta(add(open, close), 2)), 7.5)), 10)) * divide(ts_delta(close, 1), add(abs(ts_delta(high, 1)), abs(ts_delta(low, 1))))
    中文描述: 本因子旨在捕捉市场短期动量反转和量价关系的综合效应，并结合日内波动信息进行自适应调整。它融合了参考因子 factor_0087 和 factor_0133 的结构与元素，并创新性地引入了日内波动作为调整项。

    因子计算分为两大部分的差值，再乘以一个波动率调整项：

    **核心计算部分（基于 factor_0133 改造）：**
    1. **左半部分（量价共振动量）：**
        - 计算过去10天平均成交量 `adv(vol, 10)`。
        - 分别计算 `vwap` 在7.3个周期内的排名 `ts_rank(vwap, 7.3)` 和 `adv10` 在25.1个周期内的排名 `ts_rank(adv(vol, 10), 25.1)`。
        - 计算这两个排名在9.6个周期内的相关性 `ts_corr(...)`，衡量成交量加权平均价与成交额的同步性。
        - 对该相关性进行7.5个周期的线性衰减 `ts_decay_linear(...)`，以强调近期趋势。
        - 对衰减后的结果进行排名 `rank(...)`，该部分捕捉量价共振下的价格动量。
    2. **右半部分（开收盘价变动反转）：**
        - 计算开盘价与收盘价之和 `add(open, close)`。
        - 计算开收盘价之和在2个周期前的差值 `ts_delta(..., 2)`，表示近两日的累计变动。
        - 取该差值的绝对值 `abs(...)`，并进行7.5个周期的线性衰减 `ts_decay_linear(...)`，以衡量变动的持续性。
        - 对衰减后的结果进行排名 `rank(...)`。
        - 取该排名的过去10个周期的最小值 `ts_min(...)`，用于识别开收盘价变动的潜在反转。
        - 将左半部分减去右半部分，得到一个衡量量价共振趋势与开收盘价变动反转的综合指标。

    **创新性调整部分（日内波动自适应调节）：**
    - 计算当日收盘价相比昨日收盘价的变化量 `ts_delta(close, 1)`。
    - 计算最高价与昨日最高价、最低价与昨日最低价的变化量绝对值之和 `add(abs(ts_delta(high, 1)), abs(ts_delta(low, 1)))`，这代表了日内波动的强度。
    - 将收盘价变化量除以日内波动强度作为调整系数。当价格变化剧烈且日内波动较小时（突破），该系数可能较大；当价格变化平缓但日内波动剧烈时（震荡），该系数可能较小。
    - 最终因子值是核心计算部分与该调整系数的乘积，使得因子对市场波动性做出自适应调整。

    因子应用场景：
    1. 捕捉高质量趋势反转：结合量价共振和价格变动反转，同时考虑日内波动，寻找有效突破或反转。
    2. 量价波动率分析：因子创新性地结合了每日价格变化和日内波动率，可以在不同市场状态下（趋势市或震荡市）提供更精细的信号。
    3. 风险控制与仓位管理：调整项可以指示市场情绪的剧烈程度，有助于调整策略的风险暴露。
    4. 多因子模型输入：作为融合了更多维度信息的综合因子，可以提供更强的预测能力。
    
    参数说明：
    - `adv` (成交量均值) 周期：10。
    - `ts_rank` (vwap 和 adv) 周期：7.3, 25.1。
    - `ts_corr` (相关性) 周期：9.6。
    - `ts_decay_linear` (线性衰减) 周期：7.5 (两次)。
    - `ts_delta` (开收盘价和日高低价变化) 周期：2, 1。
    - `ts_min` (排名最小值) 周期：10。
    - `abs` (绝对值): 用于确保变动方向不影响其幅度。
    - `add`, `subtract`, `multiply`, `divide`: 基本运算。
    """

    # 核心计算部分 (factor_0133 的改造)
    # 1. 左半部分：量价共振动量
    adv10 = adv(data['vol'], d=10)
    ts_rank_vwap = ts_rank(data['vwap'], d=7.3)
    ts_rank_adv10 = ts_rank(adv10, d=25.1)
    ts_corr_vwap_adv = ts_corr(ts_rank_vwap, ts_rank_adv10, d=9.6)
    decay_corr_vwap_adv = ts_decay_linear(ts_corr_vwap_adv, d=7.5)
    rank_decay_corr_vwap_adv = rank(decay_corr_vwap_adv)

    # 2. 右半部分：开收盘价变动反转
    open_close_sum = add(data['open'], data['close'])
    delta_open_close_sum = ts_delta(open_close_sum, d=2)
    abs_delta_open_close_sum = abs(delta_open_close_sum)
    decay_abs_delta_open_close_sum = ts_decay_linear(abs_delta_open_close_sum, d=7.5)
    rank_decay_abs_delta_open_close_sum = rank(decay_abs_delta_open_close_sum)
    ts_min_rank_decay_abs_delta = ts_min(rank_decay_abs_delta_open_close_sum, d=10)
    
    # 计算核心部分差值
    core_factor_part = subtract(rank_decay_corr_vwap_adv, ts_min_rank_decay_abs_delta)

    # 创新性调整部分（日内波动自适应调节）
    # 当日收盘价变化量
    delta_close = ts_delta(data['close'], 1)
    
    # 日内波动强度
    daily_high_diff_abs = abs(ts_delta(data['high'], 1))
    daily_low_diff_abs = abs(ts_delta(data['low'], 1))
    daily_volatility_strength = add(daily_high_diff_abs, daily_low_diff_abs)
    
    # 避免除以零
    # 这里可以添加一个小的epsilon避免分母为0，或者替换为0，或者更复杂的逻辑
    # 考虑到算子库中没有单独的np.where，且这里的场景通常daily_volatility_strength不会是0（除非高低开收都和前一日完全相同）
    # 我们假设在实际数据中daily_volatility_strength不会为零或会进行合理的处理
    # 为了符合算子调用要求，这里直接使用divide
    
    # 由于divide操作可能产生NaN如果分母为0，这里为了避免NaN传播，可以给分母加一个很小的数，或者在operator内部处理
    # 假设operator的divide会处理分母为0的情况，返回NaN或者inf
    
    # 使用一个很小的常数处理分母为0的情况，确保计算的鲁棒性
    epsilon = 1e-9 # 可以根据数据特性调整
    adjustment_term = divide(delta_close, add(daily_volatility_strength, epsilon))

    # 最终因子
    factor = multiply(core_factor_part, adjustment_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
