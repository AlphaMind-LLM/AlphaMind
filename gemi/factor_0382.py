import inspect
import numpy as np
import pandas as pd
from operators import rank, ts_corr, ts_sum, ts_delta, ts_rank, adv, ts_decay_linear, abs, ts_std_dev, add, divide, subtract, log, multiply, ts_delay, sigmoid

def factor_0382(data, **kwargs):
    """
    数学表达式: multiply(subtract(rank(divide(add(ts_decay_linear(ts_corr(close, adv(vol, 60), 20), 10), ts_rank(ts_std_dev(vwap, 10), 5)), ts_delta(high, 1))), ts_rank(log(ts_sum(abs(ts_delta(amount, 5)), 20)), 15)), sigmoid(ts_corr(vwap, ts_delay(vol, 1), 30)))
    中文描述: 这是一个综合性的多维度因子，旨在捕捉市场情绪、价格动量和波动性之间的动态关系。其核心逻辑分为两个主要部分，并通过一个Sigmoid函数调节的VWAP与滞后成交量的相关性进行加权，以增强因子的鲁棒性。

    核心逻辑：
    1.  情绪/动量部分（左侧减数）：
        *   计算收盘价与60日平均成交量的20日相关性，并进行10日线性衰减（`ts_decay_linear(ts_corr(close, adv(vol, 60), 20), 10)`）。这部分旨在衡量价格变动与长期成交量活跃度之间的关系，并给予近期数据更大的权重。
        *   计算VWAP的10日标准差，并取其5日时序排名（`ts_rank(ts_std_dev(vwap, 10), 5)`）。这反映了VWAP的短期波动性和活跃度在历史上的相对水平。
        *   将上述两项相加，得到一个综合了价格-成交量情绪和VWAP波动性指标的数值。
        *   然后，将这个综合指标除以当日最高价的1日差分（`ts_delta(high, 1)`），这引入了一个相对短期价格上涨速度的调整，高价差分越大，说明短期涨幅越快。
        *   最后，对这个结果进行排名（`rank(...)`）。

    2.  市场活跃度/波动性部分（右侧减数）：
        *   计算5日成交额日变化绝对值的20日和（`ts_sum(abs(ts_delta(amount, 5)), 20)`）。这反映了近期市场总成交额变动的剧烈程度，通常与市场活跃度正相关。
        *   对上述结果取自然对数（`log(...)`），以平滑其分布，减少极端值的影响。
        *   计算对数后的结果在过去15天内的时序排名（`ts_rank(..., 15)`）。

    创新点及金融意义：

    *   多维度融合与动态权重： 该因子结合了因子0086（价格与量）、0344（动量与活跃度）、0363（VWAP波动性）和0085（价格与量背离）的思路，不仅仅是简单相加，而是通过**Sigmoid函数调节的VWAP与滞后成交量的相关性** (`sigmoid(ts_corr(vwap, ts_delay(vol, 1), 30))`) 作为乘数进行加权。这个乘数扮演了动态权色的角色：
        *   `ts_corr(vwap, ts_delay(vol, 1), 30)`：计算VWAP与1日滞后成交量在30天内的相关性。VWAP代表了市场平均成交成本，滞后成交量可以看作是前一日或之前一段时间的市场交易力度。该相关性能够反映量价配合的稳定性和持续性。如果VWAP在放量后持续上涨，相关性可能为正；如果放量后VWAP下跌，则可能为负。
        *   `sigmoid(...)`：将相关性值映射到0到1之间，作为整体因子的一个动态调节系数。当VWAP与滞后成交量正相关性越强，Sigmoid函数值越接近1，因子原始值将被保留；当负相关性越强或相关性不显著，Sigmoid函数值越小，因子值将被压缩，降低其影响力。这使得因子能够关注那些量价关系“健康”的交易信号，过滤掉异常或不稳定的市场环境。
    *   短期波动性与长周期情绪的平衡： 因子内部通过线性衰减、时序排名和跨周期（例如60日平均成交量、10日VWAP标准差）的组合，试图在捕捉短期价格脉冲的同时，兼顾长期量价趋势和市场整体活跃度的影响。
    *   分母引入短期价格加速度： 在左侧减数的分子中引入`ts_delta(high, 1)`作为分母，使得因子能够更敏感地捕捉短期价格爆发或回调的强度，从而筛选出在关键时刻具有较高“弹性”的股票。通过排名处理，进一步平滑了绝对数值可能带来的噪声。

    参数解释:
    - `data`: 包含股票市场数据的DataFrame，至少包括'open', 'high', 'close', 'vol', 'amount', 'vwap'等字段。
    """

    # ---- 左侧减数部分 ----
    # 1. 计算 adv(vol, 60)：60日平均成交量
    adv_vol_60 = adv(data['vol'], d=60)

    # 2. 计算 ts_corr(close, adv_vol_60, 20)：收盘价与60日平均成交量在20日内的相关性
    corr_close_adv_vol = ts_corr(data['close'], adv_vol_60, d=20)

    # 3. 计算 ts_decay_linear(corr_close_adv_vol, 10)：相关性的10日线性衰减
    decay_corr_close_adv_vol = ts_decay_linear(corr_close_adv_vol, d=10)

    # 4. 计算 ts_std_dev(vwap, 10)：VWAP的10日标准差
    std_dev_vwap = ts_std_dev(data['vwap'], d=10)

    # 5. 计算 ts_rank(std_dev_vwap, 5)：VWAP标准差的5日时序排名
    rank_std_dev_vwap = ts_rank(std_dev_vwap, d=5)

    # 6. 计算 add(decay_corr_close_adv_vol, rank_std_dev_vwap)：两部分相加
    numerator_left = add(decay_corr_close_adv_vol, rank_std_dev_vwap)

    # 7. 计算 ts_delta(high, 1)：最高价的1日差分，加入一个很小的常数防止除以0，并处理负值
    delta_high_1 = ts_delta(data['high'], d=1)
    # 确保分母不会为0，或者处理极其接近0的情况，这里引入一个小的“噪声”或阈值
    # 注意：ts_delta可能返回负值，如果最高价下跌。这里可以根据金融含义决定是否取绝对值
    # 考虑到“短期价格上涨速度”，负值delta_high_1应该导致更大的分母绝对值或更小的因子值。
    # 为了避免除以0，取绝对值并加上一个很小的常数作为分母。如果期望区分上涨和下跌，则需要更复杂的逻辑
    # 这里我们认为其代表“价格变动强度”，所以取绝对值
    denominator_left = abs(delta_high_1) + 1e-6 # 避免除以零

    # 8. 计算 divide(numerator_left, denominator_left)：相加结果除以最高价差分
    divided_left = divide(numerator_left, denominator_left)

    # 9. 计算 rank(divided_left)：左侧部分的最终排名
    left_component = rank(divided_left)

    # ---- 右侧减数部分 ----
    # 1. 计算 ts_delta(amount, 5)：成交额的5日差分
    delta_amount_5 = ts_delta(data['amount'], d=5)

    # 2. 计算 abs(delta_amount_5)：成交额5日差分的绝对值
    abs_delta_amount_5 = abs(delta_amount_5)

    # 3. 计算 ts_sum(abs_delta_amount_5, 20)：绝对值差分的20日和
    sum_abs_delta_amount = ts_sum(abs_delta_amount_5, d=20)

    # 4. 计算 log(sum_abs_delta_amount)：对和取自然对数，避免log(0)需谨慎
    # 对数输入不能为负或0，sum_abs_delta_amount是和，一般不会为负，但可能为0
    # 加上一个很小的正数，防止log(0)或log(负数)
    log_sum_abs_delta_amount = log(sum_abs_delta_amount + 1e-9)

    # 5. 计算 ts_rank(log_sum_abs_delta_amount, 15)：20日和的自然对数在15日内的时序排名
    right_component = ts_rank(log_sum_abs_delta_amount, d=15)

    # ---- 原始因子值（两部分相减） ----
    mid_factor = subtract(left_component, right_component)

    # ---- 动态权重部分 ----
    # 1. 计算 ts_delay(vol, 1)：成交量1日滞后
    delay_vol_1 = ts_delay(data['vol'], d=1)

    # 2. 计算 ts_corr(vwap, delay_vol_1, 30)：VWAP与滞后成交量30日相关性
    corr_vwap_delay_vol = ts_corr(data['vwap'], delay_vol_1, d=30)

    # 3. 计算 sigmoid(corr_vwap_delay_vol)：相关性的Sigmoid函数值作为权重
    dynamic_weight = sigmoid(corr_vwap_delay_vol)

    # ---- 最终因子 ----
    # 将原始因子值与动态权重相乘
    factor = multiply(mid_factor, dynamic_weight)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()