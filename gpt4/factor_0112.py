import inspect
import numpy as np
from operators import rank, ts_corr, ts_max, ts_decay_linear, ts_rank, subtract

def factor_0112(data, **kwargs):
    """
    数学表达式: subtract(rank(ts_decay_linear(ts_max(rank(ts_corr(volume, vwap, 5)), 5), 8)), ts_rank(ts_corr(rank(close), rank(returns), 10), 10))
    中文描述: 该因子旨在捕捉价格和成交量关系的短期反转以及价格动量的衰减。首先，它计算过去5天成交量和成交均价相关性的排名，并取过去5天该排名的最大值，然后对该最大值进行8天线性衰减并进行全局排名。这部分反映了量价相关性趋势的强弱及衰减程度。其次，它计算过去10天收盘价排名和日收益率排名的相关性，并对该相关性进行10天时间序列排名。最后，将第一部分的结果减去第二部分的结果。较高的因子值可能预示着量价协同的趋势即将反转，而价格本身的动量则相对较弱或趋于背离，这可能预示着短期内交易活跃度与价格走势之间存在潜在的反转信号。
    应用场景：
    1. 短期反转策略：当因子值较高时，可能预示着股票量价关系异常，原有趋势可能面临反转。
    2. 辅助趋势判断：结合其他量价因子，识别价格动能衰竭或潜在的趋势逆转点。
    3. 异常波动识别：因子值剧烈变化可能提示市场情绪或资金流向发生重大转变。
    """
    # 参考factor_0049的变体，捕捉量价相关性的趋势性与衰减
    # 1. 计算 volume 与 vwap 的相关性, 窗口为5天
    corr_vol_vwap = ts_corr(data['vol'], data['vwap'], 5)
    # 2. 对相关性进行排名
    rank_corr_vol_vwap = rank(corr_vol_vwap)
    # 3. 取过去5天排名的最大值 (与factor_0049类似)
    max_rank_corr = ts_max(rank_corr_vol_vwap, 5)
    # 4. 对最大排名进行8天线性衰减 (创新点：引入衰减)
    decayed_max_rank = ts_decay_linear(max_rank_corr, 8)
    # 5. 对衰减后的值进行全局排名 (创新点：引入全局排名，使其更具可比性)
    rank_decayed_max_rank = rank(decayed_max_rank)

    # 参考factor_0061和factor_0087，捕捉价格自身的动量和惯性
    # 6. 计算 close 的排名
    rank_close = rank(data['close'])
    # 7. 计算 returns 的排名
    rank_returns = rank(data['returns'])
    # 8. 计算 rank(close) 与 rank(returns) 的相关性, 窗口为10天
    corr_rank_close_rank_returns = ts_corr(rank_close, rank_returns, 10)
    # 9. 对上述相关性进行10天时间序列排名 (ts_rank)
    ts_rank_corr = ts_rank(corr_rank_close_rank_returns, 10)

    # 10. 将量价趋势性与价格动量衰竭结合： subtract(rank_decayed_max_rank, ts_rank_corr)
    # 这个组合旨在寻找量价相关性表现出较强趋势（高正面排名），而价格自身动量相关性相对较弱的情况。
    # 这种差异可能预示着市场行为的“偏离”或潜在的反转。
    factor = subtract(rank_decayed_max_rank, ts_rank_corr)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()