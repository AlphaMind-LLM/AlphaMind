import inspect
import numpy as np
from Deepseekv3.operators import ts_decay_linear, ts_delta, ts_std_dev, rank, subtract, sign, ts_corr, ts_max, ts_rank, indneutralize, adv


def factor_0220(data, **kwargs):
    """
    数学表达式: rank(subtract(ts_decay_linear(ts_delta(close, 2.7), 12.0), ts_std_dev(rank(vol), 18.0))) * sign(ts_corr(open, vwap, 8.0)) + (ts_max(rank(ts_decay_linear(ts_delta(high, 1.8), 9.5)), ts_rank(ts_decay_linear(ts_corr(indneutralize(low, industry), adv(amount, 65), 7.0), 13.5), 11.0)) * -1) / ts_rank(ts_decay_linear(ts_corr(indneutralize(vwap, industry), adv(vol, 45), 11.0), 16.5), 6.0)
    中文描述: 本创新因子『自适应动量成交量离散度因子』(AdaptiveMomentumVolumeDispersionFactor)旨在融合并优化原有因子的优点，重点关注价格趋势的自适应性衰减、成交量波动性的衡量、以及价格与流动性的多维度关系，以应对市场复杂性。该因子主体由两部分构成：第一部分优化了短期价格动量和成交量波动的结合，通过对收盘价变化进行2.7天差分和12天线性衰减，更精细地捕捉短期趋势，并结合成交量排名18天标准差的差异进行全市场排序。此外，将开盘价与VWAP在8天内的相关性符号作为方向修正，这部分旨在识别短期价格趋势与市场活跃度之间的动态平衡。第二部分则借鉴了行业中性化价格与流动性的关联，并进行了参数优化和组合方式调整，以提高其稳定性和预测性。具体地，它计算了最高价1.8天差分并9.5天线性衰减后的排名最大值，以及行业中性化最低价与65天平均成交额的7天相关性，再经过13.5天线性衰减和11天排名的处理。这两者结合后取反，形成分子部分，意在捕捉行业调整后的价格动量与其反向关系。分母部分则利用了行业中性化VWAP与45天平均成交量的11天相关性，经过16.5天线性衰减后进行6天排名，用于对第二部分的量价协同效应进行归一化。最终，将第一部分和第二部分的标准化结果叠加，旨在提供一个更全面的市场信号。正值可能表示短期价格趋势积极，成交量波动相对平稳，且行业调整后的价格与流动性关系呈现正面积极的复杂模式；负值则表示相反情况。该因子适用于市场动量与量能特征并存的策略，可作为增强型模型中的重要输入，尤其适用于识别在多重市场力量下表现出特定驱动模式的股票，例如在趋势中期捕捉持续性动能或反转机会，也可辅助构建风险控制和组合优化策略。
    应用场景：
    1. 捕捉价格波动和市场广度：识别在短期内，价格趋势与成交量波动性之间存在特定关系的股票。
    2. 辅助多因子模型：作为组合管理的一部分，结合其他因子进行股票筛选和投资组合优化。
    3. 市场情绪和流动性分析：通过衡量量价变化的复杂动态，辅助判断市场情绪和资金流向。
    """

    # 第一部分：优化自适应短期趋势与成交量离散度
    # 1. 计算 ts_delta(close, 2.7)
    data_ts_delta_close = ts_delta(data['close'], 2.7)
    
    # 2. 计算 ts_decay_linear(ts_delta(close, 2.7), 12.0)
    data_decay_linear_close_delta = ts_decay_linear(data_ts_delta_close, 12.0)
    
    # 3. 计算 rank(vol)
    data_rank_volume = rank(data['vol'])
    
    # 4. 计算 ts_std_dev(rank(vol), 18.0)
    data_std_dev_rank_volume = ts_std_dev(data_rank_volume, 18.0)
    
    # 5. 计算 subtract(ts_decay_linear(...), ts_std_dev(...))
    data_diff_part1 = subtract(data_decay_linear_close_delta, data_std_dev_rank_volume)
    
    # 6. 计算 rank(subtract(...))
    data_rank_diff_part1 = rank(data_diff_part1)
    
    # 7. 计算 ts_corr(open, vwap, 8.0)
    data_ts_corr_open_vwap = ts_corr(data['open'], data['vwap'], 8.0)
    
    # 8. 计算 sign(ts_corr(...))
    data_sign_corr_part1 = sign(data_ts_corr_open_vwap)
    
    # 9. 组合第一部分
    factor_part1 = data_rank_diff_part1 * data_sign_corr_part1

    # 第二部分：优化行业中性化价格与流动性的关联
    # 分子部分
    # 计算 ts_delta(high, 1.8)
    data_ts_delta_high = ts_delta(data['high'], 1.8)
    # 计算 ts_decay_linear(ts_delta(high, 1.8), 9.5)
    data_ts_decay_linear_delta_high = ts_decay_linear(data_ts_delta_high, 9.5)
    # 计算 rank(ts_decay_linear(...))
    data_rank_decay_high = rank(data_ts_decay_linear_delta_high, 2)
    # 计算 ts_max(rank(...), ...)
    data_ts_max_rank_decay = ts_max(data_rank_decay_high, 10)
    
    # 计算 indneutralize(low, industry)
    data_indneutralize_low = indneutralize(data['low'], data['industry'])
    # 计算 adv(amount, 65)
    data_adv_amount = adv(data['amount'], 65)
    # 计算 ts_corr(indneutralize(low, industry), adv(amount, 65), 7.0)
    data_ts_corr_low_adv = ts_corr(data_indneutralize_low, data_adv_amount, 7.0)
    # 计算 ts_decay_linear(ts_corr(...), 13.5)
    data_ts_decay_linear_corr_low_adv = ts_decay_linear(data_ts_corr_low_adv, 13.5)
    # 计算 ts_rank(ts_decay_linear(...), 11.0)
    data_ts_rank_decay_corr_low_adv = ts_rank(data_ts_decay_linear_corr_low_adv, 11.0)
    
    # 组合分子部分
    numerator = (data_ts_max_rank_decay + data_ts_rank_decay_corr_low_adv) * -1

    # 分母部分
    # 计算 indneutralize(vwap, industry)
    data_indneutralize_vwap = indneutralize(data['vwap'], data['industry'])
    # 计算 adv(vol, 45)
    data_adv_vol = adv(data['vol'], 45)
    # 计算 ts_corr(indneutralize(vwap, industry), adv(vol, 45), 11.0)
    data_ts_corr_vwap_adv_vol = ts_corr(data_indneutralize_vwap, data_adv_vol, 11.0)
    # 计算 ts_decay_linear(ts_corr(...), 16.5)
    data_ts_decay_linear_corr_vwap_adv_vol = ts_decay_linear(data_ts_corr_vwap_adv_vol, 16.5)
    # 计算 ts_rank(ts_decay_linear(...), 6.0)
    denominator = ts_rank(data_ts_decay_linear_corr_vwap_adv_vol, 6.0)
    
    # 组合第二部分
    # 避免除以零
    denominator = np.where(denominator == 0, np.nan, denominator)
    factor_part2 = numerator / denominator
    
    # 最终因子表达式：两部分相加
    factor = factor_part1 + factor_part2

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
