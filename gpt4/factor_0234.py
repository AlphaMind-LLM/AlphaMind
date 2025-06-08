import inspect
import numpy as np
from operators import rank, ts_delay, ts_rank, abs, ts_delta, ts_sum, adv, add, divide, multiply, subtract

def factor_0234(data, **kwargs):
    """
    数学表达式: ((rank((close - ts_delay(close, 1))) + rank((close - ts_delay(close, 2))) + rank((close - ts_delay(close, 3)))) / (1.0 + ts_rank(abs(ts_delta(vwap, 5)), 60))) * (ts_sum(vol, 5) / (adv(vol, 20) + 1e-6))
    中文描述: 本因子旨在捕捉市场中的短期趋势动量，并结合成交量加权来判断趋势的可靠性。它结合了对价格短期趋势、VWAP波动性和成交量的综合考量，以识别具有持续上涨或下跌潜力的股票。

    核心思想：
    1.  趋势动量强化（受factor_0029和factor_0006启发）：
        -   借鉴'factor_0029'中对短期价格趋势的判断，通过计算过去三天收盘价相对于前一天的变化差值，并对其进行排序，以量化趋势的强度和一致性。相比于简单的`sign`函数，`rank`函数能更细致地反映涨跌幅度的相对大小，从而捕捉更精细的趋势动量。
        -   借鉴'factor_0006'中对价格变化绝对值排名的思想，使用成交量加权平均价（VWAP）的短期波动率（通过`ts_delta`和`ts_rank`衡量）来过滤趋势信号。引入一个小的常数1.0避免除以0。当VWAP波动性排名越高，表明波动性越大，对趋势判断的信心可能越低，因此作为分母来削弱因子值。这意味着在波动率较低（排名靠后）时，相同趋势动量会产生更大的因子值。
    2.  量能验证（受factor_0006和factor_0029启发）：
        -   结合两个因子对成交量的敏感性，使用短期成交量（5日总和）与长期平均成交量（20日平均）的比值，来衡量当前趋势的资金参与度。短期成交量放大且高于长期均值，可能意味着趋势的可靠性更高。在分母`adv(vol, 20)`中加入`1e-6`是为了防止分母为零。

    具体计算逻辑：
    -   短期趋势动量：计算过去三天收盘价相对于各自前一日的差值，并分别进行排序。然后将这三个排序结果相加：`rank((close - ts_delay(close, 1))) + rank((close - ts_delay(close, 2))) + rank((close - ts_delay(close, 3)))`。这个和值可以反映过去三天叠加的相对涨跌强度和方向。
    -   波动性调整：计算VWAP过去60天内5日变化的绝对值的排名：`ts_rank(abs(ts_delta(vwap, 5)), 60)`。这个排名反映了VWAP短期波动性的相对水平。将这个排名结果加1.0作为分母，用于对趋势动量进行调整，目的是当波动性较小时，趋势信号的影响力更大。
    -   量能验证：计算过去5天成交量总和与过去20天平均成交量的比值：`ts_sum(vol, 5) / (adv(vol, 20) + 1e-6)`。这个比值衡量了近期成交量相对于长期的活跃程度，比值越高意味着近期交易越活跃。
    -   因子合成：将短期趋势动量除以波动性调整项，再乘以量能验证项，得到最终的因子值。这意味着只有在趋势动量明确、波动性相对较低且量能配合（成交量活跃）的情况下，因子值才会显著。

    应用场景：
    1.  趋势跟踪与动量策略：当因子值为正且较大时，可能表示股票处于较强的上涨趋势中，并伴随着健康的成交量，可作为买入信号。反之，当因子值为负且绝对值较大时，可能预示着下跌趋势的延续，可作为卖出或规避风险的信号。
    2.  量价协同筛选：该因子能够帮助识别量价共振的股票。例如，在高因子值的情况下，表示价格上涨伴随着相对较低的波动率和活跃的成交量，是健康的上涨形态。
    3.  市场情绪及活跃度判断：因子值的高低在一定程度上反映了市场对短期趋势的认可度和参与度，结合市场整体情绪判断，可以辅助决策。

    参数介绍：
    -   `ts_delay` 的周期：1, 2, 3，用于判断短期趋势方向。
    -   `ts_delta` 的周期：5，用于计算VWAP短期的变化。
    -   `ts_rank` 的周期：60，用于衡量VWAP波动性在较长时间内的相对排名。
    -   `ts_sum` 的周期：5，用于计算短期成交量总和。
    -   `adv` 的周期：20，用于计算长期平均成交额。
    -   `1e-6`：用于防止除零的微小常数。
    """

    # 计算过去三天收盘价相对于前一日的差值并进行排序
    close_diff_1 = subtract(data['close'], ts_delay(data['close'], 1))
    rank_close_diff_1 = rank(close_diff_1)

    close_diff_2 = subtract(data['close'], ts_delay(data['close'], 2))
    rank_close_diff_2 = rank(close_diff_2)

    close_diff_3 = subtract(data['close'], ts_delay(data['close'], 3))
    rank_close_diff_3 = rank(close_diff_3)

    # 短期趋势动量
    trend_momentum = add(add(rank_close_diff_1, rank_close_diff_2), rank_close_diff_3)

    # 计算VWAP的短期变化绝对值
    vwap_delta_abs = abs(ts_delta(data['vwap'], 5))

    # 计算VWAP波动性在过去60天内的排名，并加1.0作为分母
    vwap_volatility_rank = add(1.0, ts_rank(vwap_delta_abs, 60))

    # 计算短期成交量总和
    short_term_volume_sum = ts_sum(data['vol'], 5)

    # 计算长期平均成交量，防止除零
    long_term_volume_adv = add(adv(data['vol'], 20), 1e-6)

    # 量能验证
    volume_ratio = divide(short_term_volume_sum, long_term_volume_adv)

    # 因子上部除以波动性分母
    numerator_term = divide(trend_momentum, vwap_volatility_rank)

    # 最终因子值
    factor = multiply(numerator_term, volume_ratio)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
