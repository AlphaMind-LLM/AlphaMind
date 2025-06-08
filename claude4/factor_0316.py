import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_covariance, multiply, ts_delta, sign, ts_corr, ts_decay_linear, add, ts_scale

def factor_0316(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_covariance(rank(returns), rank(ts_delta(total_mv, 5)), 10))) + sign(ts_corr(ts_decay_linear(vol, 15), ts_delta(vwap, 10), 10))
    中文描述: AlphaTrendReversal因子旨在捕捉股票在短期内价格反转的潜力，同时结合成交量和市值变化来验证这些反转的强度和可持续性。该因子分为两个主要部分并求和：

    1. 趋势反转信号 (Left Term):
       - 首先计算每日收益率 (returns) 的排名和过去5天总市值 (total_mv) 日变化量的排名。
       - 然后计算这两个排名在过去10天内的协方差。协方差可以衡量收益率排名和市值变化排名同步变动的程度。如果收益率排名下降而市值排名上升（或反之），则协方差为负。
       - 对这个协方差结果进行全局排名，并取负值。这意味着，如果一只股票的收益率与其市值变化呈负相关关系（例如，价格下跌但市值稳健或增加），且这种负相关在所有股票中排名靠前（即负协方差绝对值较大），则该项分值越高。这可能预示着超跌反弹或某种程度上的价值回归。

    2. 量价趋势验证信号 (Right Term):
       - 计算过去15天内成交量 (vol) 的线性衰减值。线性衰减赋予近期成交量更大的权重，以捕捉最新的交易活跃度。
       - 计算过去10天内成交量加权平均价 (vwap) 的变化量。
       - 计算这两个值在过去10天内的相关性（ts_corr）。相关性用于衡量衰减成交量和VWAP变化量之间的同步关系。
       - 对相关性结果进行时间序列标准化 (ts_scale)，然后取其符号 (sign)。这部分旨在验证价格趋势（通过VWAP变化）是否伴随着成交量的配合。例如，如果价格下跌且成交量放大，这通常是看跌信号；如果价格下跌但成交量萎缩，可能预示着下跌动能减弱，反转可期。

    应用场景：
    1. 可以作为短期或中期反转策略的一部分，寻找那些已经经历了一定程度下跌但可能即将反弹的股票（通过负的收益/市值协方差）。
    2. 结合量价信息，过滤虚假反转信号，即当价格反转的征兆出现时，通过成交量的配合情况来验证其可靠性。
    3. 可用于多因子模型中，提供一个结合了动量、量价关系和市值效应的复合因子，增强模型的预测能力。
    4. 因子值越高，可能表示股票越具备反转上涨的潜力。
    """

    # ---- Left Term: 趋势反转信号 -----
    # 1. 计算 rank(returns)
    rank_returns = rank(data['returns'])

    # 2. 计算 ts_delta(total_mv, 5)  (参考factor_0030中使用了ts_delta(close, 10)和ts_delta(close, 3)来反映价格变化)
    # 这里我们使用total_mv的变化来衡量市值波动，结合factor_0055对市值cap的使用
    ts_delta_total_mv_5 = ts_delta(data['total_mv'], 5)

    # 3. 计算 rank(ts_delta(total_mv, 5))
    rank_ts_delta_total_mv_5 = rank(ts_delta_total_mv_5)

    # 4. 计算 ts_covariance(rank(returns), rank(ts_delta(total_mv, 5)), 10) (参考factor_0015)
    ts_covariance_rank_returns_rank_delta_mv = ts_covariance(rank_returns, rank_ts_delta_total_mv_5, 10)

    # 5. 计算 rank(ts_covariance(...))
    rank_ts_covariance = rank(ts_covariance_rank_returns_rank_delta_mv)

    # 6. 计算 -1 * rank(ts_covariance(...))
    left_term = multiply(-1, rank_ts_covariance)

    # ---- Right Term: 量价趋势验证信号 -----
    # 1. 计算 ts_decay_linear(vol, 15) (参考factor_0030)
    ts_decay_linear_vol_15 = ts_decay_linear(data['vol'], 15)

    # 2. 计算 ts_delta(vwap, 10) (参考factor_0030对ts_delta的使用)
    ts_delta_vwap_10 = ts_delta(data['vwap'], 10)

    # 3. 计算 ts_corr(ts_decay_linear(vol, 15), ts_delta(vwap, 10), 10) (参考factor_0067和factor_0030对ts_corr的使用)
    ts_corr_vol_vwap = ts_corr(ts_decay_linear_vol_15, ts_delta_vwap_10, 10)

    # 4. 计算 ts_scale(ts_corr(...)) (参考factor_0030)
    ts_scale_ts_corr = ts_scale(ts_corr_vol_vwap)

    # 5. 计算 sign(ts_scale(...)) (参考factor_0030)
    right_term = sign(ts_scale_ts_corr)

    # ---- 因子最终计算 ----
    factor = add(left_term, right_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
