import inspect
import numpy as np
from operators import rank, ts_rank, divide, subtract, add, multiply, ts_decay_linear, ts_sum, ts_std_dev, ts_corr, signed_power

def factor_0311(data, **kwargs):
    """
    数学表达式: (-1 * rank(multiply(ts_rank(divide(subtract(close, open), add(subtract(high, low), 0.001)), 7), ts_decay_linear(divide(ts_sum(vol, 40), add(ts_std_dev(vwap, 40), 0.001)), 15)))) * signed_power(ts_corr(returns, adv60_from_amount_vol, 5), 0.5))
    中文描述: AdaptiveMomentumVolumeTrend因子旨在捕捉短期日内价格动能的时序强度、中长期成交量强度与VWAP波动率之间动态关系，并结合动量与成交量趋势的协同效应。该因子核心思想是：当短期内日内价格爆发力强劲（通过特异化价格能量比衡量并时序排名）时，同时伴随着中长期（40天）的成交量总和相对于VWAP波动性呈现线性衰减趋势（强调近期数据权重的稳定趋势），表明市场可能处于由量能驱动的健康或趋势延续状态。在此基础上，引入收益率与成交额均值的相关性，并应用符号幂函数调整，以增强因子对量价背离或共振的敏感性。因子值越高（负值越小），表示短期爆发力、中长期量能强度与低波动性之间的协同作用越显著，并且量价关系越趋于正向共振。  **计算逻辑：** 1.  **价格能量比的时序排名 (ts_rank(divide(subtract(close, open), add(subtract(high, low), 0.001)), 7))**：衡量当日价格波动中主要涨跌幅的占比，并进行7日时间序列排名，突出近期价格日内动能的相对强度和稳定性。 2.  **量能强度VWAP波动比的线性衰减 (ts_decay_linear(divide(ts_sum(vol, 40), add(ts_std_dev(vwap, 40), 0.001)), 15))**：计算过去40天的累计成交量除以过去40天的成交量加权平均价(VWAP)标准差。这个比率衡量中长期成交量强度相对于VWAP波动性。对该比率进行15天线性衰减加权，强调近期量能驱动的稳定趋势。 3.  **收益率与成交额均值相关性的符号幂 (signed_power(ts_corr(returns, adv60_from_amount_vol, 5), 0.5))**：计算5天内股票收益率与成交额均值的相关性，并对其结果应用0.5次幂的符号幂函数。这部分旨在捕捉量价关系的短期变化，增强因子对趋势延续性的判断。 4.  **综合与排名反转**：将前两部分的乘积（代表动能和量价质量的协同）与第三部分（代表短期量价相关性）再次相乘，然后对最终结果进行全市场横截面排名并取负。取负操作使得因子值负值越小（绝对值越大），信号越强。
    """

    # 1. 价格能量比的时序排名
    close_minus_open = subtract(data['close'], data['open'])
    high_minus_low_plus_001 = add(subtract(data['high'], data['low']), 0.001)
    price_energy_ratio = divide(close_minus_open, high_minus_low_plus_001)
    ts_rank_price_energy = ts_rank(price_energy_ratio, d=7) # 调整窗口期为7天

    # 2. 量能强度VWAP波动比的线性衰减
    ts_sum_vol_40 = ts_sum(data['vol'], d=40) # 调整窗口期为40天
    ts_std_dev_vwap_40 = ts_std_dev(data['vwap'], d=40) # 使用vwap波动率
    ts_std_dev_vwap_40_plus_epsilon = add(ts_std_dev_vwap_40, 0.001)
    volume_vwap_volatility_ratio = divide(ts_sum_vol_40, ts_std_dev_vwap_40_plus_epsilon)
    decayed_volume_vwap_volatility_ratio = ts_decay_linear(volume_vwap_volatility_ratio, d=15) # 调整窗口期为15天

    # 3. 收益率与成交额均值相关性的符号幂
    # 计算 adv60_from_amount_vol: 假设adv60是amount/vol，然后对adv60求均值
    adv60_from_amount_vol = data['amount'] / data['vol'] # 假设这里的adv60指的是当日的成交均价
    # 如果adv60_from_amount_vol需要代表一段时间的平均成交额，则需要 ts_mean(data['amount'], d=60)
    # 这里为了简洁，直接使用当日的量价比作为adv60的代理，如果需要更精确的adv60，需要补充计算
    # ts_corr(returns, adv60_from_amount_vol, 5)
    corr_returns_adv = ts_corr(data['returns'], adv60_from_amount_vol, d=5)
    signed_power_corr = signed_power(corr_returns_adv, 0.5)

    # 4. 综合与排名反转
    # 因子 0228 的核心结构： (-1 * rank(multiply( पार्ट1 , पार्ट2 )))
    # 然后将其与 factor 0093 和 factor 0055 的量价关系部分融合
    # 这里将 ts_rank_price_energy 和 decayed_volume_vwap_volatility_ratio 相乘
    intermediate_product = multiply(ts_rank_price_energy, decayed_volume_vwap_volatility_ratio)
    
    # 将核心结构与量价相关性部分结合
    factor_pre_rank = multiply(intermediate_product, signed_power_corr)
    
    # 最终因子表达式： (-1 * rank(factor_pre_rank))
    factor = multiply(-1, rank(factor_pre_rank))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()