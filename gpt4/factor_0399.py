import inspect
import os
import sys
import numpy as np

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import *

def factor_0399(data, **kwargs):
    """
    数学表达式: subtract(multiply(ts_corr(rank(ts_decay_linear(signed_power(returns, 3), 10)), ts_delta(adv(vol, 30), 7), 20), subtract(0, ts_rank(ts_std_dev(returns, 60), 15))), divide(add(close, vwap), ts_decay_linear(rank(ts_arg_min(vol, 40)), 5)))
    中文描述: 本因子名为“动量反转协同波动因子”，旨在捕捉市场中的短期收益率动量反转信号与长期成交量活跃度、波动率之间的协同关系。它整合了衰减后的收益率动量、成交量变化的趋势、波动率排名以及成交量底部位置，以识别潜在的多空机会。

    计算逻辑：
    该因子由两个主要部分构成，并通过减法操作进行组合：

    1.  “动量-成交协同反转”部分：
        *   首先，计算收益率的三次方（`signed_power(returns, 3)`），这能放大短期收益率的趋势，并保持其方向。对这个结果进行10个周期的线性衰减（`ts_decay_linear`），以平滑短期噪声并强调近期动量。
        *   对衰减后的收益率动量进行截面排名（`rank`）。
        *   同时，计算过去30日平均成交量（`adv(vol, 30)`）在7个周期前的差值（`ts_delta`），这反映了成交活跃度的中期变化。
        *   最后，计算衰减后的收益率动量排名与30日平均成交量差值之间的20日时间序列相关性（`ts_corr`）。这一相关性旨在衡量短期动量反转与中期成交量变化之间的协同作用。
        *   然后，计算过去60日收益率的标准差（`ts_std_dev(returns, 60)`），反映股票的长期波动性，并对其进行15日时间序列排名（`ts_rank`），然后取负号（`subtract(0, ...)`）。
        *   将上述相关性部分与取负的波动率排名相乘。此部分旨在识别那些短期动量与成交量趋势协同反转，且长期波动性相对较高的股票（因为波动率排名取了负号，负的排名越高，实际波动率越低）。

    2.  “价格-成交量底背离”部分：
        *   计算收盘价与成交量加权平均价之和（`add(close, vwap)`），这代表了综合性的价格水平。
        *   计算过去40日成交量最小值出现的相对索引位置（`ts_arg_min(vol, 40)`），然后对此索引进行截面排名（`rank`）。
        *   对排名后的成交量最小值索引进行5个周期的线性衰减（`ts_decay_linear`）。
        *   将综合价格水平除以衰减后的成交量最小值位置排名。此部分旨在识别价格处于相对高位，但成交量却处于周期性低点之后的股票，这可能预示着潜在的顶部或动能衰竭。

    最终因子值：
    因子最终值是“动量-成交协同反转”部分减去“价格-成交量底背离”部分。较高的因子值可能表明，股票在近期表现出积极的收益率动量反转（结合成交量协同），同时伴随相对较低的长期波动性，以及价格并未远离成交量低点，预示着潜在的买入机会。较低的因子值则可能指向相反的市场信号。

    应用场景：
    *   **反转策略**：结合短期动量反转与长期成交量和波动率特征，寻找合适的反转点。
    *   **量价关系分析**：深入分析价格动量、成交量变化和波动率之间的复杂相互作用，识别市场异常。
    *   **风险与机会识别**：因子值的高低可以作为识别潜在超买/超卖区域，或者判断动能持续性的信号。
    """

    # 1. 动量-成交协同反转部分
    # 收益率的三次方并线性衰减
    decayed_returns_power = ts_decay_linear(signed_power(data['returns'], 3), d=10)
    # 衰减后收益率动量排名
    ranked_decayed_returns = rank(decayed_returns_power)

    # 30日平均成交量的7日差值
    delta_adv30 = ts_delta(adv(data['vol'], d=30), d=7)

    # 衰减收益率动量排名与delta_adv30的20日相关性
    momentum_vol_synergy = ts_corr(ranked_decayed_returns, delta_adv30, d=20)

    # 60日收益率标准差的15日时间序列排名，并取负
    neg_ts_rank_std_dev_returns = subtract(0, ts_rank(ts_std_dev(data['returns'], d=60), d=15))

    # 动量-成交协同反转部分的乘积
    part1 = multiply(momentum_vol_synergy, neg_ts_rank_std_dev_returns)

    # 2. 价格-成交量底背离部分
    # 收盘价与VWAP之和
    close_plus_vwap = add(data['close'], data['vwap'])

    # 40日成交量最小值位置的排名
    ranked_ts_arg_min_vol = rank(ts_arg_min(data['vol'], d=40))

    # 排名后成交量最小值位置的线性衰减
    decayed_ranked_ts_arg_min_vol = ts_decay_linear(ranked_ts_arg_min_vol, d=5)

    # 价格与成交量底背离比率
    part2 = divide(close_plus_vwap, decayed_ranked_ts_arg_min_vol)

    # 最终因子计算：Part1 减去 Part2
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
