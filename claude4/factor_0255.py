import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_decay_linear, ts_corr, ts_sum, adv, ts_std_dev, divide, subtract, add, multiply, ts_rank
import pandas as pd
import numpy as np

def factor_0255(data, **kwargs):
    """
    数学表达式: subtract(divide(rank(ts_decay_linear(ts_corr(rank(vol), ts_rank(close, 5), 10), 15)), rank(ts_std_dev(vwap, 20))), divide(rank(ts_corr(((high + low) / 2), ts_sum(adv60, 20), 10)), rank(ts_decay_linear(turnover_ratio, 12))))
    中文描述: 该因子旨在捕捉股票价格动量与成交量稳定性之间的动态平衡。它结合了多个参考因子的核心思想，通过比值结构来衡量趋势的强度与风险。具体而言，因子由两部分之差构成。第一部分（减数）通过对成交量的排名与收盘价排名相关性进行线性衰减后排序，并与VWAP的历史标准差排名进行比值，旨在衡量量价关系的短期联动强度及其波动率相对高低。第二部分（被减数）通过对日内均价与长期平均成交额总和的相关性进行排序，并与换手率的线性衰减排名进行比值，以反映量价关系的稳定性和近期流动性的变化。通过这种组合，因子试图识别那些在量价关系上表现出相对趋势一致或反转信号，同时具有相对较低波动风险和健康流动性特征的股票。创新点在于：1. 结合了rank、ts_corr、ts_decay_linear、ts_rank、ts_std_dev等多种操作，构成复杂的比值结构，能够从多维度评估股票特征。2. 将量价动量与价格波动率进行比值，关注趋势强度而非绝对值。3. 引入了长期平均成交额和换手率的衰减，评估流动性的长期稳定性和短期变化。应用场景：1. 短线/中线动量反转策略：因子值较高可能表明股票在量价关系上存在较强的短期动量或反转潜力，且这种趋势具有一定的稳定性。2. 风险控制辅助：通过比值中的分母（波动率和流动性衰减），有助于筛选出波动性相对可控、流动性健康且不至于快速衰竭的标的。3. 多因子模型集成：可作为衡量“量价趋势质量”和“流动性稳定性”的独立因子，与其他估值、成长等因子结合，构建更稳健的投资组合。参数：包括相关性周期、衰减周期、标准差周期等，这些周期长度均在数学表达式中预设。
    """

    # 第一部分：量价动量与VWAP波动率比值
    # 1. rank(vol)
    rank_vol = rank(data['vol'])

    # 2. ts_rank(close, 5)
    ts_rank_close = ts_rank(data['close'], d=5)

    # 3. ts_corr(rank(vol), ts_rank(close, 5), 10)
    corr_vol_close_rank = ts_corr(rank_vol, ts_rank_close, d=10)

    # 4. ts_decay_linear(ts_corr(...), 15)
    decayed_corr_vol_close_rank = ts_decay_linear(corr_vol_close_rank, d=15)

    # 5. rank(ts_decay_linear(...))
    rank_decayed_corr_vol_close_rank = rank(decayed_corr_vol_close_rank, rate=2)

    # 6. ts_std_dev(vwap, 20)
    vwap_std_dev = ts_std_dev(data['vwap'], d=20)

    # 7. rank(ts_std_dev(vwap, 20))
    rank_vwap_std_dev = rank(vwap_std_dev, rate=2)

    # 8. divide(rank_decayed_corr_vol_close_rank, rank_vwap_std_dev) - 确保rank_vwap_std_dev不为0
    part1 = pd.Series(np.nan, index=data.index)
    valid_indices_part1 = rank_vwap_std_dev[rank_vwap_std_dev != 0].index
    part1.loc[valid_indices_part1] = divide(rank_decayed_corr_vol_close_rank.loc[valid_indices_part1], rank_vwap_std_dev.loc[valid_indices_part1])

    # 第二部分：日内均价与长期成交额相关性比值
    # 9. (high + low) / 2
    hl_avg = divide(add(data['high'], data['low']), 2)

    # 10. adv60
    adv60_data = adv(data['vol'], d=60)

    # 11. ts_sum(adv60, 20)
    sum_adv60 = ts_sum(adv60_data, d=20)

    # 12. ts_corr(hl_avg, sum_adv60, 10)
    corr_hl_adv = ts_corr(hl_avg, sum_adv60, d=10)

    # 13. rank(ts_corr(...))
    rank_corr_hl_adv = rank(corr_hl_adv, rate=2)

    # 14. ts_decay_linear(turnover_ratio, 12)
    decayed_turnover_ratio = ts_decay_linear(data['turnover_ratio'], d=12)

    # 15. rank(ts_decay_linear(turnover_ratio, 12))
    rank_decayed_turnover = rank(decayed_turnover_ratio, rate=2)

    # 16. divide(rank_corr_hl_adv, rank_decayed_turnover) - 确保rank_decayed_turnover不为0
    part2 = pd.Series(np.nan, index=data.index)
    valid_indices_part2 = rank_decayed_turnover[rank_decayed_turnover != 0].index
    part2.loc[valid_indices_part2] = divide(rank_corr_hl_adv.loc[valid_indices_part2], rank_decayed_turnover.loc[valid_indices_part2])

    # 最终因子：两部分的差
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
