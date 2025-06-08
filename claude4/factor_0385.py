import inspect
import numpy as np
from operators import rank, ts_corr, ts_delay, ts_delta, ts_rank, ts_decay_linear, ts_std_dev, ts_sum, signed_power, subtract, add, multiply

def factor_0385(data, **kwargs):
    """
    数学表达式: (rank(ts_corr(vwap, ts_delay(ts_delta(close, 1), 3), 7)) + ts_rank(ts_decay_linear(ts_std_dev(returns, 15), 5), 10)) - (rank(ts_corr(rank(amount), ts_sum(vol, 10), 8)) * ts_decay_linear(ts_sum(signed_power(high - low, 0.5), 5), 7))
    中文描述: 该因子旨在捕捉多维度的市场信息，包括短期价格动量与成交量加权平均价的关系、市场波动性、成交额与成交量的动态以及日内价格波动的持续性，以识别潜在的市场趋势和反转信号。其核心逻辑在于融合短期盈利能力、波动风险、资金流向和价格行为模式。具体计算逻辑包括：
    1. 短期动量与VWAP相关性：计算VWAP（成交量加权平均价）与延迟3个周期的收盘价日度变化（表示短期动量）在过去7个周期内的相关性，并进行横截面排序。这部分旨在衡量主力资金对短期价格变动的响应。
    2. 波动率时序排名与线性衰减：计算过去15日收益率的标准差，并进行5个周期的线性衰减，再对其在过去10个周期内进行时序排名。这部分反映了股票价格的近期波动性及其持续性，高波动性可能预示风险或机会。
    3. 成交额与成交量累积相关性与排序：计算成交额的横截面排序与过去10日成交量总和之间的8日相关性，并对其进行横截面排序。这部分旨在捕捉资金流入和市场活跃度。
    4. 日内振幅幂次和的线性衰减：计算最高价减最低价差值的0.5次幂（平滑振幅指标），再计算其过去5日总和，并进行7个周期的线性衰减。这部分旨在衡量日内价格波动的强度及其衰减，反映短期情绪和筹码稳定性。
    5. 最终整合：将第一部分与第二部分相加，作为主要的价格和波动信号。然后，将第三部分与第四部分相乘，作为量价和振幅的结构信号。最后，从第一二部分之和中减去第三四部分的乘积，以综合评估股票的短期动量、风险、资金流入以及价格行为模式。这种组合方式旨在寻找动量与风险平衡、同时兼顾资金流向和日内交易行为的股票。
    
    应用场景：
    - 短线趋势识别与反转策略：因子结合了短期的价格动量和日内波动性，较高的因子值可能预示着强劲的上升趋势，而其突然掉头或极端值则可能指示潜在的反转机会。
    - 流动性与风险管理：因子纳入了成交额和成交量信息，可以辅助判断股票的流动性状况。同时，波动率的考量也有助于风险管理，规避高风险股票。
    - 量化选股：可作为核心或辅助因子加入多因子选股模型，与其他基本面、估值、质量因子结合，筛选出具有特定量价特征和市场行为模式的股票。
    - 事件驱动辅助：在关键事件发生后，因子值的变化可以作为市场对事件响应的衡量指标。
    """

    # 1. 短期动量与VWAP相关性 (参考 factor_0046, factor_0069, factor_0077, factor_0090)
    # 使用 ts_delta(close, 1) 获取日度变化，再 ts_delay 延迟，然后与 vwap 进行 ts_corr
    delay_ts_delta_close = ts_delay(ts_delta(data['close'], 1), d=3)
    term1_corr = ts_corr(data['vwap'], delay_ts_delta_close, d=7)
    term1_rank = rank(term1_corr)

    # 2. 波动率时序排名与线性衰减 (参考 factor_0090 中 ts_std_dev, ts_decay_linear, ts_rank)
    # 使用 returns 的标准差作为波动率，进行线性衰减后ts_rank
    std_dev_returns = ts_std_dev(data['returns'], d=15)
    decay_std_dev_returns = ts_decay_linear(std_dev_returns, d=5)
    term2_ts_rank = ts_rank(decay_std_dev_returns, d=10)

    # 3. 成交额与成交量累积相关性与排序 (参考 factor_0077 中 rank(volume), ts_corr, ts_sum, 及 factor_0090 中 rank(amount)的概念)
    # 对 amount 进行 rank，与 ts_sum(vol, 10) 进行 ts_corr，再 rank
    rank_amount = rank(data['amount'])
    ts_sum_vol_10 = ts_sum(data['vol'], d=10)
    term3_corr = ts_corr(rank_amount, ts_sum_vol_10, d=8)
    term3_rank = rank(term3_corr)

    # 4. 日内振幅幂次和的线性衰减 (参考 factor_0046 中 high - close, 结合 signed_power, ts_sum, ts_decay_linear)
    # 计算 (high - low)^0.5，求和后进行线性衰减
    high_minus_low = data['high'] - data['low']
    signed_power_amplitude = signed_power(high_minus_low, 0.5)
    ts_sum_signed_power_amplitude = ts_sum(signed_power_amplitude, d=5)
    term4_decay = ts_decay_linear(ts_sum_signed_power_amplitude, d=7)

    # 最终整合
    # (Term1 + Term2) - (Term3 * Term4)
    factor = subtract(add(term1_rank, term2_ts_rank), multiply(term3_rank, term4_decay))
    
    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
