import inspect
from Deepseekv3.operators import rank, ts_delta, ts_corr, ts_rank, ts_std_dev, ts_decay_linear, adv, abs, add, divide, multiply

def factor_0405(data, **kwargs):
    """
    数学表达式: (-1 * rank(abs(ts_delta(close, 2)))) * ((ts_corr(ts_rank(vwap, 5), ts_std_dev(turnover_ratio, 10), 15) + rank(ts_decay_linear(ts_corr(ts_rank(close, 3), adv(vol, 60), 10), 5))) / 2)
    中文描述: 该创新因子旨在捕捉短期价格动态稳定性、量价关系与长期资金流向的非线性协同信号，并特别关注这些信号在不同时间尺度上的影响。它首先通过对收盘价短期变化的绝对值进行逆序排名（-1 * rank(abs(ts_delta(close, 2))))，以识别那些近期价格波动幅度较小、相对平稳的股票，我们称之为“动态低波动性”信号。这一部分旨在寻找短期内表现出韧性的标的。接着，该“动态低波动性”信号与一个经过平均处理的复合量价关联指标相乘。这个复合指标包含两部分：第一部分沿用了成交量加权平均价(vwap)短期排名与换手率标准差在较长窗口内（15天）的相关性，旨在捕捉价格波动性与交易活跃度之间的健康关系，而非简单的同向共振（ts_corr(ts_rank(vwap, 5), ts_std_dev(turnover_ratio, 10), 15)）。第二部分是收盘价短期排名与60日平均成交量（adv(vol, 60)）在较短窗口内（10天）相关性，经过线性衰减（5天）后进行排名的结果（rank(ts_decay_linear(ts_corr(ts_rank(close, 3), adv(vol, 60), 10), 5))）。这一部分的创新在于，它不仅衡量了短期价格与长期资金流动的相关性，还通过线性衰减赋予了近期相关性更高的权重，并再次排名，从而更敏感地反映长期资金趋势的最新变化。通过这些复杂元素的组合和平均，本因子试图识别那些短期价格波动较小，同时具备健康量价关系且长期资金趋势方向经过近期校准后明确的股票，尤其适用于捕捉相对稳健且具备潜在动能的交易机会。应用场景：1. **稳健增长识别**：当因子值较高时，可能预示股票波动性较低，同时伴随健康的市场活跃度和明确的资金流入，可能预示着稳健的上涨趋势。2. **风险管理辅助**：结合动态低波动性信号，在市场波动性大的环境中选择相对稳定的标的。3. **复合信号选股**：作为多因子模型中的复合型量价因子，与其他互补因子结合使用，提高选股的准确性和鲁棒性。参数：vwap - 成交量加权平均价, close - 收盘价, vol - 成交量, turnover_ratio - 换手率。
    """

    # 第一部分：动态低波动性信号
    # 计算 ts_delta(close, 2) 的绝对值
    abs_ts_delta_close = abs(ts_delta(data['close'], d=2))
    # 对绝对值进行逆序排名
    dynamic_low_volatility = -1 * rank(abs_ts_delta_close)

    # 第二部分：复合量价关联指标
    # 子项1：vwap排名与换手率标准差的相关性
    ts_rank_vwap_5 = ts_rank(data['vwap'], d=5)
    ts_std_dev_turnover_10 = ts_std_dev(data['turnover_ratio'], d=10)
    corr_vwap_turnover = ts_corr(ts_rank_vwap_5, ts_std_dev_turnover_10, d=15)

    # 子项2：收盘价排名与长期平均成交量相关性，经过线性衰减并排名
    ts_rank_close_3 = ts_rank(data['close'], d=3)
    adv_vol_60 = adv(data['vol'], d=60)
    corr_close_adv_vol = ts_corr(ts_rank_close_3, adv_vol_60, d=10)
    decayed_corr_ranked = rank(ts_decay_linear(corr_close_adv_vol, d=5))

    # 复合指标的平均
    composite_metric = divide(add(corr_vwap_turnover, decayed_corr_ranked), 2)

    # 最终因子计算
    factor = multiply(dynamic_low_volatility, composite_metric)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()