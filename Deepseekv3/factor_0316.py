import inspect
from Deepseekv3.operators import rank, subtract, ts_scale, ts_corr, ts_rank, ts_decay_linear, adv, sign, ts_delta, ts_delay, multiply

def factor_0316(data, **kwargs):
    """
    数学表达式: rank(subtract(multiply(ts_scale(ts_corr(ts_rank(ts_decay_linear(subtract(high, low), 7), 5), ts_rank(adv(vol, 15), 5), 10)), sign(ts_delta(close, 1))), ts_scale(ts_corr(vwap, ts_delay(close, 2), 20))))
    中文描述: 本因子旨在捕捉市场中自适应的动量效率和潜在反转信号，结合了短期价格波动性、成交量行为以及VWAP与滞后收盘价的关系。它在参考因子基础上引入了动量方向的考量，并优化了窗口期和参数。具体而言：

    1. **自适应波动率与成交量协同性 (Adaptive Volatility-Volume Synergy)**: 
       - 首先，计算高低价差（subtract(high, low)），对其进行7天线性衰减处理（ts_decay_linear），更强调近期日内波动。然后，对其进行5天排名（ts_rank）以捕捉短期波动性的相对强度。
       - 同时，计算过去15天平均成交量（adv(vol, 15)）在5天内的排名（ts_rank），以衡量短期成交活跃度。
       - 接着，计算这两者在10天内的相关系数（ts_corr），衡量短期价格波动与成交量的协同性，并进行时间序列标准化（ts_scale）。
       - **创新点**：将上述标准化结果乘以收盘价1天动量（ts_delta(close, 1)）的'sign'函数（sign()）。这意味着，如果当前价格是上涨的，协同性价值被正向加强；如果价格是下跌的，则协同性价值被负向加强。这增加了因子的动量敏感性，使其能够根据市场趋势自适应地调整对协同性的评估。

    2. **VWAP与滞后价格偏差 (VWAP-Lagged Price Deviation)**: 这一部分旨在衡量成交量加权平均价（VWAP）与2天前收盘价（ts_delay(close, 2)）在20天内的相关性（ts_corr），并进行标准化（ts_scale）。VWAP代表了市场平均交易成本，与滞后收盘价的相关性可以反映价格是否偏离了近期平均交易水平，可能预示着均值回归或趋势延续。

    3. **综合评估与排序**: 最后，将带有动量方向偏好的“自适应波动率与成交量协同性”减去“VWAP与滞后价格偏差”，并对最终结果进行全局排序（rank）。

    **因子逻辑**：
    该因子通过以下几点实现创新和改进：
    - **引入动量方向**：通过乘以`sign(ts_delta(close, 1))`，因子能够区分价格上涨时的量价协同和价格下跌时的量价协同，使得因子的解释力更强，能够自适应于市场趋势。
    - **优化窗口期**：对波动率衰减和成交量排名窗口进行了微调，旨在捕捉更灵敏的短期市场变化。
    - **VWAP作为价值中枢**：VWAP被视为比单纯收盘价更具代表性的短期价值中枢，通过其与滞后收盘价的相关性，可以更好评估价格的有效性和偏离。
    这个综合因子倾向于识别那些短期内量价配合良好（协同性高），且这种协同性与当前动量方向一致，同时其价格与近期平均交易成本存在特定关系的股票。因子值越高，可能预示着股票具有更强的自适应趋势和效率。

    **应用场景**:
    1. **自适应趋势跟踪/反转策略**：因子能够根据市场短期的涨跌方向，自适应地评估量价协同的有效性，适用于捕捉短期趋势的延续或反转机会。
    2. **市场效率与流动性分析**：结合波动率和成交量信息，评估市场交易的有效性，尤其在考虑了动量方向后，更能反映资金流动的质量。
    3. **多因子模型组合**：作为一种创新的量价行为因子，可与其他基本面、情绪、情绪类因子结合，提升投资组合的风险调整收益。
    """

    # 1. 自适应波动率与成交量协同性
    # 计算日内高低价差
    price_range = subtract(data['high'], data['low'])
    # 对高低价差进行7天线性衰减
    decayed_price_range = ts_decay_linear(price_range, d=7)
    # 对衰减后的波动率进行5天排名
    ranked_decayed_price_range = ts_rank(decayed_price_range, d=5)

    # 计算过去15天平均成交量
    adv15 = adv(data['vol'], d=15)
    # 对平均成交量进行5天排名
    ranked_adv15 = ts_rank(adv15, d=5)

    # 计算波动率排名与成交量排名的10天相关性
    corr_vol_vol_synergy = ts_corr(ranked_decayed_price_range, ranked_adv15, d=10)
    # 对协同性结果进行时间序列标准化
    scaled_corr_vol_vol_synergy = ts_scale(corr_vol_vol_synergy)

    # 引入动量方向：收盘价1天动量的符号
    momentum_direction = sign(ts_delta(data['close'], 1))
    # 将协同性与动量方向结合
    adaptive_synergy = multiply(scaled_corr_vol_vol_synergy, momentum_direction)

    # 2. VWAP与滞后价格偏差
    # 2天前收盘价
    delay_close_2 = ts_delay(data['close'], 2)
    # 计算VWAP与2天前收盘价的20天相关性
    corr_vwap_delay_close = ts_corr(data['vwap'], delay_close_2, 20)
    # 对相关性结果进行标准化
    scaled_corr_vwap_delay_close = ts_scale(corr_vwap_delay_close)

    # 3. 综合评估与排序
    # 将两部分相减
    combined_strength = subtract(adaptive_synergy, scaled_corr_vwap_delay_close)
    # 对最终结果进行全局排序
    factor = rank(combined_strength)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()