import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_rank, ts_arg_max, ts_sum, adv, multiply, divide, add, subtract, max

def factor_0210(data, **kwargs):
    """
    数学表达式: (ts_rank(ts_corr(rank(close), ts_decay_linear(adv(vol, 10), 7), 15), 10) - (ts_decay_linear(rank(amount), 9) * ts_rank(ts_arg_max(ts_corr(open, vwap, 20), 8), 5)))
    中文描述: VolConcentrationSentiment因子是一个结合了成交量集中度、价格情绪以及交易行为模式的创新型量价因子。该因子由两部分构成，并取其差值。第一部分衡量收盘价排名与短期平均成交量线性衰减后的相关性及其时间序列排名：首先计算过去10天平均成交量的7日线性衰减值，然后计算收盘价排名与该衰减值在过去15天内的时间序列相关性，最后获取该相关性在过去10天内的时间序列排名。这部分旨在捕捉市场短期价格变动与资金集中度之间的关系，高相关性排名可能意味着价格上涨伴随着有效资金流入，形成健康的趋势。第二部分则结合了长期成交额的线性衰减排名与开盘价/成交量加权平均价相关性最大值位置的时间序列排名：计算过去20天开盘价与成交量加权平均价相关性的最大值出现位置，对其进行5日时间序列排名，并与过去60天成交额的9日线性衰减排名相乘。这部分旨在识别市场情绪的潜在偏离或主要资金的意图，如果开盘价与VWAP相关性出现极端值，结合长期成交额的动态变化，可能预示着非理性行为或资金流向的重大变化。最终因子值是第一部分减去第二部分。较高的因子值意味着短期价格与集中成交量呈较好的正向关联，同时长期成交额的动态变化与开盘价/VWAP相关性的极端点共同作用的负面影响较小，可能预示着股票具有持续的上升动能且市场情绪较为健康。较低的因子值可能暗示价格上涨缺乏成交量支持或市场情绪出现异常，存在潜在的市场反转风险或资金流出迹象。应用场景包括：1. 趋势跟踪与反转识别：高因子值可用于捕捉健康上涨趋势，低因子值则可能预警潜在反转。2. 资金行为洞察：通过结合不同时间维度的成交量和成交额数据，辅助判断主力资金的介入或撤离。3. 市场情绪量化：利用开盘价与VWAP的相关性，尝试捕捉市场的交易情绪与资金行为的异常。
    """

    # 第一部分：短期价格与成交量集中度
    # 1. 计算adv(vol, 10)的7日线性衰减
    adv_vol_10 = adv(data['vol'], d=10)
    decay_adv_vol = ts_decay_linear(adv_vol_10, d=7)

    # 2. 计算rank(close)
    rank_close = rank(data['close'])

    # 3. 计算rank_close与decay_adv_vol在15天内的相关性
    corr_close_vol = ts_corr(rank_close, decay_adv_vol, d=15)

    # 4. 计算相关性在10天内的序列排名
    first_part = ts_rank(corr_close_vol, d=10)

    # 第二部分：长期成交额衰减与开盘价/VWAP情绪信号
    # 1. 计算rank(amount)的9日线性衰减 (这里参考factor_0178的amount和decay用法，但使用rank)
    # 考虑到max(high, low)/adv(vol, 60)的思路，这里用rank(amount)来代表资金活跃度
    decay_rank_amount = ts_decay_linear(rank(data['amount']), d=9)

    # 2. 计算ts_corr(open, vwap, 20)
    corr_open_vwap = ts_corr(data['open'], data['vwap'], d=20)

    # 3. 计算ts_arg_max(corr_open_vwap, 8)
    arg_max_corr_open_vwap = ts_arg_max(corr_open_vwap, d=8)

    # 4. 计算ts_rank(arg_max_corr_open_vwap, 5)
    ts_rank_arg_max = ts_rank(arg_max_corr_open_vwap, d=5)

    # 5. 将第二部分的两个子成分相乘
    second_part = multiply(decay_rank_amount, ts_rank_arg_max)

    # 最终因子值：第一部分减去第二部分
    factor = subtract(first_part, second_part)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
