import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_decay_linear, ts_delta, ts_corr, ts_sum, indneutralize, adv, ts_std_dev, divide, subtract, add, multiply
import pandas as pd
import numpy as np

def factor_0252(data, **kwargs):
    """
    数学表达式: subtract(divide(rank(ts_decay_linear(ts_delta(indneutralize(close, IndClass.industry), 2.25164), 8.22237)), rank(ts_std_dev(close, 20))), divide(rank(ts_corr(((vwap * 0.318108) + (open * (1 - 0.318108))), ts_sum(adv180, 37.2467), 13.557)), rank(ts_decay_linear(turnover_ratio, 10))))
    中文描述: 本因子旨在捕捉经过行业中性化处理的短期价格动量/反转趋势与量价关系稳定性的动态平衡。它结合了价格波动性和流动性衰减的考量，以识别更具稳定性和确定性的股价变动。具体而言，该因子由两部分之差构成。第一部分（分子）通过对行业中性化后的收盘价进行差分和线性衰减后排序，并与收盘价的历史标准差排名进行比值，旨在衡量价格趋势的强度及其波动率的相对高低。第二部分（分母）通过对加权日内价与长期平均成交额的相关性进行排序，并与换手率的线性衰减排名进行比值，以反映量价关系的稳定性以及近期流动性的变化。通过这种组合，因子试图识别那些在价格趋势方面表现出较强动量或反转信号，同时具有相对较低波动风险和健康流动性特征的股票。这个因子的创新点在于，它不仅考虑了价格趋势和量价关系，还引入了"排名比值"这种结构创新的方式，将趋势强度与风险（波动率、流动性衰减）进行更精细的权衡。同时，将因子0062和0109中的行业中性化、价格差分、VWAP加权价格以及0078、0061中的量价相关性、排名以及衰减操作进行综合运用，形成一个更全面的评估体系。

    应用场景：
    1. 动量/反转策略：因子值较高可能表明股票在行业调整后展现出强劲的短期动量或反转潜力，且这种趋势相对稳健。
    2. 风险控制：通过引入价格标准差和换手率衰减，可以辅助筛选出波动性相对可控、流动性不至于过快衰竭的标的。
    3. 多因子模型集成：可作为衡量“趋势质量”和“量价稳定性”的独立因子，与其他估值、成长等因子结合，构建更稳健的投资组合。
    4. 捕捉市场微观结构变化：分母中对换手率线性衰减的引入，可能对短期流动性的边际变化更为敏感，有助于识别交易活跃度的短期趋势。

    参数：
    无特定调节参数，所有周期和权重均已预设。
    """

    # 第一部分：行业中性化价格趋势与波动率比值
    # 1. indneutralize(close, IndClass.industry)
    industry_neutralized_close = indneutralize(data['close'], data['industry'])

    # 2. ts_delta(indneutralize(close, IndClass.industry), 2.25164)
    delta_neutralized_close = ts_delta(industry_neutralized_close, 2.25164)

    # 3. ts_decay_linear(ts_delta(indneutralize(close, IndClass.industry), 2.25164), 8.22237)
    decayed_delta_neutralized_close = ts_decay_linear(delta_neutralized_close, 8.22237)

    # 4. rank(ts_decay_linear(...))
    rank_trend = rank(decayed_delta_neutralized_close, rate=2)

    # 5. ts_std_dev(close, 20)
    close_std_dev = ts_std_dev(data['close'], 20)

    # 6. rank(ts_std_dev(close, 20))
    rank_close_std_dev = rank(close_std_dev, rate=2)

    # 7. divide(rank_trend, rank_close_std_dev) - 确保rank_close_std_dev不为0
    part1 = pd.Series(np.nan, index=data.index)
    valid_indices_part1 = rank_close_std_dev[rank_close_std_dev != 0].index
    part1.loc[valid_indices_part1] = divide(rank_trend.loc[valid_indices_part1], rank_close_std_dev.loc[valid_indices_part1])

    # 第二部分：量价关系稳定性与流动性衰减比值
    # 8. (vwap * 0.318108) + (open * (1 - 0.318108))
    weighted_price = add(multiply(data['vwap'], 0.318108), multiply(data['open'], (1 - 0.318108)))

    # 9. adv180
    adv180_data = adv(data['vol'], 180)

    # 10. ts_sum(adv180, 37.2467)
    sum_adv180 = ts_sum(adv180_data, 37.2467)

    # 11. ts_corr(weighted_price, sum_adv180, 13.557)
    corr_price_adv = ts_corr(weighted_price, sum_adv180, 13.557)

    # 12. rank(ts_corr(...))
    rank_corr_price_adv = rank(corr_price_adv, rate=2)

    # 13. ts_decay_linear(turnover_ratio, 10)
    decayed_turnover_ratio = ts_decay_linear(data['turnover_ratio'], 10)

    # 14. rank(ts_decay_linear(turnover_ratio, 10))
    rank_decayed_turnover = rank(decayed_turnover_ratio, rate=2)

    # 15. divide(rank_corr_price_adv, rank_decayed_turnover) - 确保rank_decayed_turnover不为0
    part2 = pd.Series(np.nan, index=data.index)
    valid_indices_part2 = rank_decayed_turnover[rank_decayed_turnover != 0].index
    part2.loc[valid_indices_part2] = divide(rank_corr_price_adv.loc[valid_indices_part2], rank_decayed_turnover.loc[valid_indices_part2])

    # 最终因子：两部分的差
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
