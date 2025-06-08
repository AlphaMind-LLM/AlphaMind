import inspect
import os
import sys
import numpy as np
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_rank, ts_decay_linear, ts_corr, indneutralize, multiply, add, divide, ts_sum, adv, ts_delta, ts_std_dev, rank, ts_arg_max

def factor_0292(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_decay_linear(ts_corr(indneutralize(daily_hlc_avg_weighted, IndClass.sector), ts_sum(adv_scaled_by_volatility, 10), 10), 15), 7)) * ((ts_delta(close, 3) + ts_std_dev(returns, 5)) / (rank(ts_arg_max(close, 30)) + 1))
    描述: AlphaTrendVolatilityQuantile因子旨在通过融合价格趋势、成交量活跃度、波动性和极值位置等多个维度，捕捉市场中潜在的短期反转机会。该因子由两部分相乘构成，通过引入分位数排名、行业中性化和动态成交额加权等创新点，以期提升因子的预测能力和稳定性。

    **因子构成及逻辑：**

    **第一部分 (趋势与活跃度关联):**
    借鉴并改进了 factor_0155 的思想。首先，计算每日最高价、最低价和收盘价的加权平均值作为日内价格中心，并进行行业中性化处理，突出个股在行业中的相对表现。**创新点在于：**在计算与价格中心相关性时，不再直接使用原始的成交额滚动和 (ts_sum(adv60, 10))，而是引入了 `adv_scaled_by_volatility`，即用 `adv60` 除以过去20天的收益率标准差 (ts_std_dev(returns, 20))。这一改动旨在将成交额与股票的波动性进行关联，使得在波动率较低时相同成交额的影响被放大，在波动率较高时则相对减弱，更精准地捕捉资金在相对稳定或不稳定环境中的流向。接着，计算行业中性化价格中心与此修正后成交额在10天窗口下的相关性。该相关性经过15天线性衰减处理，赋予近期数据更高权重，反映市场情绪的最新变化。最后，对衰减后的相关性序列在过去7天内进行排名并取负值。这一部分因子值越低，表示股票的行业中性化价格趋势与修正后成交活跃度之间的关联性越弱或负相关性越强，并且这种弱关联性是近期形成的，可能预示着趋势的动量反转。

    **第二部分 (短期波动与极值)：**
    借鉴并融合了 factor_0023 和 factor_0056 的部分逻辑，并进行创新。该部分表达式为 `((ts_delta(close, 3) + ts_std_dev(returns, 5)) / (rank(ts_arg_max(close, 30)) + 1))`。
    *   `ts_delta(close, 3)` 衡量了短期（3天）价格变化，捕捉近期价格动量。
    *   `ts_std_dev(returns, 5)` 衡量短期（5天）收益率波动幅度，代表短期风险或不稳定程度。
    *   `rank(ts_arg_max(close, 30))` 创新性地使用了 `ts_arg_max(close, 30)` 的排名。`ts_arg_max(close, 30)` 给出过去30天内收盘价最高点出现的时间位置。对其进行排名，可以捕捉最高点位置的相对情况。如果排名靠前，说明最高点出现地比较早，可能意味着价格从高位回调；如果排名靠后，说明最高点是最近形成的。分母 `(rank(ts_arg_max(close, 30)) + 1)` 使得当最高点位置排名越靠后（越接近近期），分母值越大，从而减小整个第二部分的值，反之亦然。这样设计旨在，当价格高点是近期形成的（可能处于高位），短期价格变化和波动率的影响被适当放大；当价格高点较远（可能处于超跌），短期价格变化和波动率的影响则相对减弱。这部分旨在寻找短期内价格有所波动但其高点非近期出现的股票。

    **因子作用：**
    该因子综合考量了价格行为与成交活跃度的深度关联、市场情绪的衰减效应以及短期价格波动与历史极值位置的关系。第一部分用于识别那些可能脱离行业平均、量价关系异常、预示潜在反转的股票；第二部分则在短期价格变动和波动性的基础上，加入历史高点位置的考量，旨在对短期趋势或反转的信号进行定性。两者相乘，旨在放大那些同时满足特定量价异常和短期波动特征的股票信号。

    **应用场景：**
    1.  **短期反转策略：** 识别价格趋势与成交量关联度较低，且短期内具有特定波动形态的股票，预期其未来可能出现反转或价格回归。
    2.  **量价背离信号增强：** 结合价格形态和资金流向，筛选出具有独立上涨潜力或被市场低估的股票。
    3.  **多因子模型组合：** 作为识别市场异动和挖掘超额收益的补充因子，与其他因子结合使用，提高组合多样性和鲁棒性。

    **参数介绍：**
    *   `daily_hlc_avg_weighted`：每日最高价、最低价、收盘价的加权平均值。(在代码中简化为等权重平均)
    *   `IndClass.sector`：用于行业中性化处理的行业分类。
    *   `adv60`：60日平均成交额。
    *   `ts_sum(..., 10)`：10日滚动求和。
    *   `ts_corr(..., 10)`：10日时间窗口下的相关性。
    *   `ts_decay_linear(..., 15)`：15日线性衰减。
    *   `ts_rank(..., 7)`：7日时间序列排名。
    *   `ts_delta(close, 3)`：3日前收盘价差。
    *   `ts_std_dev(returns, 5)`：5日收益率标准差。
    *   `ts_std_dev(returns, 20)`：20日收益率标准差（用于adv_scaled_by_volatility）。
    *   `ts_arg_max(close, 30)`：过去30天收盘价最高值出现的位置。
    *   `rank(...)`：分位数排名。
    """

    # --- 第一部分: 趋势与活跃度关联 --- #

    # 1. 计算 daily_hlc_avg_weighted: (high + low + close) / 3
    daily_hlc_avg = divide(add(add(data['high'], data['low']), data['close']), 3.0)

    # 2. 计算 indneutralize(daily_hlc_avg, IndClass.sector)
    # 假设 data['industry'] 包含了行业分类信息，对应 IndClass.sector
    data_indneutralize_hlc_avg_sector = indneutralize(daily_hlc_avg, data['industry'])

    # 3. 计算 adv60 (60日平均成交额)
    adv60_daily = adv(data['vol'], d=60) # 假设vol代表成交额数据，如果需要amount，请替换
    
    # 4. 创新点：计算 adv_scaled_by_volatility = adv60 / ts_std_dev(returns, 20)
    std_dev_returns_20 = ts_std_dev(data['returns'], d=20)
    # 避免除以零或非常小的数，可加一个epsilon
    adv_scaled_by_volatility = divide(adv60_daily, add(std_dev_returns_20, 1e-6))

    # 5. 计算 ts_sum(adv_scaled_by_volatility, 10.0)
    ts_sum_adv_scaled = ts_sum(adv_scaled_by_volatility, d=10.0)

    # 6. 计算 ts_corr(indneutralize_hlc_avg, ts_sum_adv_scaled, 10.0)
    data_ts_corr_part1 = ts_corr(data_indneutralize_hlc_avg_sector, ts_sum_adv_scaled, d=10.0)

    # 7. 计算 ts_decay_linear(ts_corr_part1, 15.0)
    data_ts_decay_linear_part1 = ts_decay_linear(data_ts_corr_part1, d=15.0)

    # 8. 计算 ts_rank(ts_decay_linear_part1, 7.0) 并取负值
    part1_factor = multiply(-1, ts_rank(data_ts_decay_linear_part1, d=7.0))

    # --- 第二部分: 短期波动与极值 --- #

    # 1. 计算 ts_delta(close, 3)
    delta_close_3 = ts_delta(data['close'], d=3)

    # 2. 计算 ts_std_dev(returns, 5)
    std_dev_returns_5 = ts_std_dev(data['returns'], d=5)

    # 3. 计算分子: (ts_delta(close, 3) + ts_std_dev(returns, 5))
    numerator_part2 = add(delta_close_3, std_dev_returns_5)

    # 4. 计算 ts_arg_max(close, 30)
    ts_arg_max_close_30 = ts_arg_max(data['close'], d=30)

    # 5. 计算 rank(ts_arg_max(close, 30))
    rank_ts_arg_max_close_30 = rank(ts_arg_max_close_30)
    
    # 6. 计算分母: (rank(ts_arg_max(close, 30)) + 1)
    denominator_part2 = add(rank_ts_arg_max_close_30, 1.0)

    # 7. 计算第二部分因子值
    # 避免除以零或非常小的数，可加一个epsilon
    part2_factor = divide(numerator_part2, add(denominator_part2, 1e-6))

    # --- 最终因子: 两部分相乘 --- #
    factor = multiply(part1_factor, part2_factor)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
