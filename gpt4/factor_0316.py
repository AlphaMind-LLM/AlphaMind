import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_decay_linear, ts_delta, add, divide, ts_delay, indneutralize, adv, ts_std_dev, ts_rank, ts_sum, multiply, subtract
import numpy as np

def factor_0316(data, **kwargs):
    """
    数学表达式: multiply(ts_decay_linear(rank(ts_corr(indneutralize(add(close, divide(ts_delta(high, 3), ts_delay(low, 3))), IndClass.industry), adv30, 7.5)), 10.0), subtract(rank(ts_std_dev(returns, 15)), rank(ts_decay_linear(ts_corr(ts_rank(vwap, 8), ts_sum(vol, 20), 12.0), 18))))
    中文描述: 本创新因子旨在捕捉在价格波动、成交量变化和行业中性化处理下的股票动量和相对强度。它结合了三个核心概念：

    第一部分 (动量)：
    ts_decay_linear(rank(ts_corr(indneutralize(add(close, divide(ts_delta(high, 3), ts_delay(low, 3))), IndClass.industry), adv30, 7.5)), 10.0)

    1.  价格修正项：add(close, divide(ts_delta(high, 3), ts_delay(low, 3)))：在收盘价的基础上考虑了高价在短期内的变化，并根据前期低价进行比例调整。这尝试捕捉价格上涨的强度和持续性，即高价相对于前期低价的变化越大，其动量越强。这部分是对factor_0104中收益率和成交量变化率结合的延展，将成交量变化替换为价格结构（高价与低价）的变化。
    2.  行业中性化：indneutralize(...)：对修正后的价格进行行业中性化处理，旨在消除行业共性对因子表现的影响，使因子更能反映个股自身的特性，借鉴了factor_0058和factor_0062的行业中性化思想。
    3.  与平均成交额相关性：ts_corr(..., adv30, 7.5)：计算行业中性化后的修正价格与30日平均成交额（adv30）在7.5天内的相关性。这借鉴了factor_0084和factor_0062中与平均成交额（或成交额之和）相关性的概念，试图捕捉价格上涨是否伴随着资金的活跃流入。
    4.  排名与线性衰减：rank(...)和ts_decay_linear(..., 10.0)：对相关性进行全市场排名，并进行10天的线性衰减加权，以突出近期表现较好的相关性模式。

    第二部分 (相对强度与稳定性)：
    subtract(rank(ts_std_dev(returns, 15)), rank(ts_decay_linear(ts_corr(ts_rank(vwap, 8), ts_sum(vol, 20), 12.0), 18)))

    1.  收益率波动率排名：rank(ts_std_dev(returns, 15))：计算过去15天收益率的标准差，并对其进行排名。标准差衡量了收益率的波动性，排名靠前的股票可能波动性较大，可能预示着更高的风险或潜在收益，借鉴了factor_0104中对波动率的考量。
    2.  VWAP排名与成交量总和相关性线性衰减排名：rank(ts_decay_linear(ts_corr(ts_rank(vwap, 8), ts_sum(vol, 20), 12.0), 18))：
        *   ts_rank(vwap, 8)：计算8日VWAP的排名，体现价格强度。
        *   ts_sum(vol, 20)：计算20日成交量总和，衡量活跃度。
        *   ts_corr(..., 12.0)：计算VWAP排名与成交量总和在12天内的相关性，捕捉价量关系的稳定性。这与factor_0058和factor_0062中对成交量和价格相关性的使用方式有所区别，我们更关注VWAP和较长期成交量的关系。
        *   ts_decay_linear(..., 18)：对相关性进行18天的线性衰减加权。
        *   rank(...)：对线性衰减后的相关性进行排名。
    3.  两者之差：将收益率波动率的排名减去VWAP与成交量相关性衰减后的排名。这个差值旨在找出那些收益率波动性相对较高，但同时VWAP和成交量相关性（衡量价格强度与资金活跃度匹配度）却相对较低的股票。这可能暗示着一种不对称的风险收益特征，或者在较高波动下，其价量关系的健康程度是值得关注的。负值可能寻找在较高波动下，价量关系协调的股票。

    组合效应：
    本因子通过将两部分相乘，旨在寻找那些在行业中性化后，修正价格与成交额相关性较高（动量强），同时收益率波动率与VWAP-成交量相关性之间存在特定关系（相对强度与稳定性）的股票。例如，当第一部分为正且值较大（动量强劲），而第二部分为负值较大（意味着高波动但价量关系健康，或低波动但价量关系不健康，取决于子项排名的大小），因子值可能表现出特定的信号。

    应用场景：
    1.  高动量与风险调整策略：识别价格增长强劲且成交量配合良好，同时能够平衡波动率与市场强度之间关系的股票。
    2.  多因子组合构建：作为一个复杂的复合因子，可以为现有多因子模型提供新的信息维度，特别是结合了行业中性化、价格细微波动和价量关系的全面考察。
    3.  市场情绪与资金流向分析：通过考察价格修正项与adv30的相关性，可以间接反映市场对该股票的关注度和资金流入情况，尤其是在剔除行业效应后。

    参数介绍：
    -   ts_delta(high, 3) 中的3：计算高价变化量的时间窗口。
    -   ts_delay(low, 3) 中的3：取低价的滞后周期。
    -   adv30：30日平均成交额，衡量市场活跃度。
    -   ts_corr(..., adv30, 7.5) 中的7.5：计算修正价格与平均成交额相关性的时间窗口。
    -   ts_decay_linear(..., 10.0) 中的10.0：第一部分线性衰减的周期。
    -   ts_std_dev(returns, 15) 中的15：计算收益率标准差的时间窗口。
    -   ts_rank(vwap, 8) 中的8：计算VWAP排名的周期。
    -   ts_sum(vol, 20) 中的20：计算成交量总和的周期。
    -   ts_corr(..., 12.0) 中的12.0：计算VWAP排名与成交量总和相关性的时间窗口。
    -   ts_decay_linear(..., 18) 中的18：第二部分线性衰减的周期。
    """

    # 第一部分：动量部分
    # 价格修正项：add(close, divide(ts_delta(high, 3), ts_delay(low, 3)))
    delta_high_3 = ts_delta(data['high'], 3)
    delay_low_3 = ts_delay(data['low'], 3)
    # 防止除以0或NaN
    with np.errstate(divide='ignore', invalid='ignore'):
        price_correction_term = divide(delta_high_3, delay_low_3)
    price_correction_term = price_correction_term.replace([np.inf, -np.inf], np.nan)
    
    adjusted_price = add(data['close'], price_correction_term)

    # 行业中性化
    industry_neutralized_price = indneutralize(adjusted_price, data['industry'])

    # adv30
    adv_30 = adv(data['vol'], d=30)

    # 与平均成交额相关性
    corr_price_adv = ts_corr(industry_neutralized_price, adv_30, d=7.5)

    # 排名与线性衰减
    ranked_corr_price_adv = rank(corr_price_adv, rate=2)
    decayed_ranked_corr_price_adv = ts_decay_linear(ranked_corr_price_adv, d=10.0)

    # 第二部分：相对强度与稳定性
    # 收益率波动率排名
    std_dev_returns_15 = ts_std_dev(data['returns'], d=15)
    ranked_std_dev_returns = rank(std_dev_returns_15, rate=2)

    # VWAP排名与成交量总和相关性线性衰减排名
    ts_rank_vwap_8 = ts_rank(data['vwap'], d=8)
    ts_sum_vol_20 = ts_sum(data['vol'], d=20)
    corr_vwap_vol = ts_corr(ts_rank_vwap_8, ts_sum_vol_20, d=12.0)
    decayed_corr_vwap_vol = ts_decay_linear(corr_vwap_vol, d=18)
    ranked_decayed_corr_vwap_vol = rank(decayed_corr_vwap_vol, rate=2)

    # 两者之差
    strength_stability_diff = subtract(ranked_std_dev_returns, ranked_decayed_corr_vwap_vol)

    # 最终因子值：两部分相乘
    factor = multiply(decayed_ranked_corr_price_adv, strength_stability_diff)
    
    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data